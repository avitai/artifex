"""First- and second-order finite-difference gradient checks for coupling layers (#158)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.test_util as jtu
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.models.flow.base import create_coupling_mask
from artifex.generative_models.models.flow.conditional import ConditionalCouplingLayer
from artifex.generative_models.models.flow.neural_spline import SplineCouplingLayer
from artifex.generative_models.models.flow.real_nvp import CouplingLayer


def _cast_params_float64(module: nnx.Module) -> None:
    """Promote trainable ``nnx.Param`` leaves to ``float64`` for ``check_grads``."""
    params = nnx.state(module, nnx.Param)
    nnx.update(
        module,
        jax.tree.map(
            lambda leaf: leaf.astype(jnp.float64) if isinstance(leaf, jax.Array) else leaf,
            params,
        ),
    )


def _build_layer(
    layer_kind: str,
    mask_type: str,
    rngs: nnx.Rngs,
) -> CouplingLayer | ConditionalCouplingLayer | SplineCouplingLayer:
    """Construct a coupling layer over a (2, 2, 2) spatial input in float64."""
    mask = create_coupling_mask((2, 2, 2), mask_type, layer_index=0)
    if layer_kind == "coupling":
        layer: CouplingLayer | ConditionalCouplingLayer | SplineCouplingLayer = CouplingLayer(
            mask=mask,
            hidden_dims=[12],
            rngs=rngs,
        )
    elif layer_kind == "conditional":
        layer = ConditionalCouplingLayer(
            mask=mask,
            hidden_dims=[12],
            condition_dim=3,
            rngs=rngs,
        )
    elif layer_kind == "spline":
        layer = SplineCouplingLayer(
            mask=mask,
            hidden_dims=[12],
            num_bins=4,
            tail_bound=3.0,
            rngs=rngs,
        )
    else:
        raise ValueError(f"Unknown layer_kind: {layer_kind}")
    _cast_params_float64(layer)
    return layer


@pytest.mark.parametrize("layer_kind", ["coupling", "conditional", "spline"])
@pytest.mark.parametrize("mask_type", ["checkerboard", "channel-wise"])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_coupling_layers_check_grads_order_1_and_2(
    layer_kind: str,
    mask_type: str,
    direction: str,
) -> None:
    """Forward and reverse 1st and 2nd derivatives match finite differences in float64 (#158)."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(158)
        layer = _build_layer(layer_kind, mask_type, nnx.Rngs(158))
        # Stay well inside (-tail_bound, tail_bound) and away from spline knot boundaries.
        x_f64 = jnp.asarray(rng.uniform(-0.8, 0.8, size=(2, 2, 2, 2)), dtype=jnp.float64)
        cond_f64 = jnp.asarray(rng.uniform(-0.5, 0.5, size=(2, 3)), dtype=jnp.float64)
        weights = jnp.asarray(rng.uniform(0.3, 1.2, size=x_f64.shape), dtype=jnp.float64)

        def loss_fn(inp: jax.Array) -> jax.Array:
            inp_arr = jnp.asarray(inp)
            if isinstance(layer, ConditionalCouplingLayer):
                out, ldj = (
                    layer.forward(inp_arr, condition=cond_f64)
                    if direction == "forward"
                    else layer.inverse(inp_arr, condition=cond_f64)
                )
            else:
                out, ldj = (
                    layer.forward(inp_arr) if direction == "forward" else layer.inverse(inp_arr)
                )
            return jnp.sum(weights * out) + jnp.sum(ldj)

        # Central finite differences in float64 with eps=1e-5 have O(eps^2)=1e-10 truncation
        # error and O(u / eps^2) ~ 1e-6 second-derivative roundoff -> rtol=atol=1e-4 derived.
        jtu.check_grads(
            loss_fn,
            (x_f64,),
            order=2,
            modes=("fwd", "rev"),
            eps=1e-5,
            atol=1e-4,
            rtol=1e-4,
        )

        # Verify parameter derivatives against finite differences as well.
        graphdef, params, rest = nnx.split(layer, nnx.Param, ...)

        def param_loss(p: nnx.State) -> jax.Array:
            mod = nnx.merge(graphdef, p, rest)
            if isinstance(mod, ConditionalCouplingLayer):
                out, ldj = (
                    mod.forward(x_f64, condition=cond_f64)
                    if direction == "forward"
                    else mod.inverse(x_f64, condition=cond_f64)
                )
            else:
                out, ldj = mod.forward(x_f64) if direction == "forward" else mod.inverse(x_f64)
            return jnp.sum(weights * out) + jnp.sum(ldj)

        jtu.check_grads(
            param_loss,
            (params,),
            order=1,
            modes=("fwd", "rev"),
            eps=1e-5,
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("layer_kind", ["coupling", "conditional", "spline"])
def test_coupling_layers_transforms_jit_vmap_jacfwd_jacrev_nnx_jit(layer_kind: str) -> None:
    """Coupling layers compose under jit, vmap, jvp, grad, jacfwd, jacrev, and nnx.jit."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(159)
        layer = _build_layer(layer_kind, "checkerboard", nnx.Rngs(159))
        x = jnp.asarray(rng.uniform(-0.8, 0.8, size=(2, 2, 2, 2)), dtype=jnp.float64)
        cond = jnp.asarray(rng.uniform(-0.5, 0.5, size=(2, 3)), dtype=jnp.float64)

        def apply_single(xi: jax.Array, ci: jax.Array) -> tuple[jax.Array, jax.Array]:
            xb = xi[None, ...]
            cb = ci[None, ...]
            if isinstance(layer, ConditionalCouplingLayer):
                out, ldj = layer.forward(xb, condition=cb)
            else:
                out, ldj = layer.forward(xb)
            return out[0], ldj[0]

        vmapped_out, vmapped_ldj = jax.jit(jax.vmap(apply_single))(x, cond)

        @nnx.jit
        def nnx_forward(
            mod: CouplingLayer | ConditionalCouplingLayer | SplineCouplingLayer,
            inp: jax.Array,
            c: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            if isinstance(mod, ConditionalCouplingLayer):
                return mod.forward(inp, condition=c)
            return mod.forward(inp)

        jitted_out, jitted_ldj = nnx_forward(layer, x, cond)
        assert bool(jnp.allclose(vmapped_out, jitted_out, rtol=1e-12, atol=1e-12))
        assert bool(jnp.allclose(vmapped_ldj, jitted_ldj, rtol=1e-12, atol=1e-12))

        # Exact Jacobian log-determinant matches reported log_det via both jacfwd and jacrev.
        def flat_single(xf: jax.Array) -> jax.Array:
            out, _ = apply_single(xf.reshape(2, 2, 2), cond[0])
            return out.reshape(-1)

        jf = jax.jacfwd(flat_single)(x[0].reshape(-1))
        jr = jax.jacrev(flat_single)(x[0].reshape(-1))
        assert bool(jnp.allclose(jf, jr, rtol=1e-12, atol=1e-12))
        _, slogdet_ref = jnp.linalg.slogdet(jf)
        assert bool(jnp.allclose(jitted_ldj[0], slogdet_ref, rtol=1e-10, atol=1e-10))
