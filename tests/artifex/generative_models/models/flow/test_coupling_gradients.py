"""First- and second-order finite-difference gradient checks for coupling layers (#158)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.test_util as jtu
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import (
    assert_forward_error,
    mixed_condition_number,
    unit_roundoff,
)

from artifex.generative_models.models.flow.base import create_coupling_mask
from artifex.generative_models.models.flow.conditional import ConditionalCouplingLayer
from artifex.generative_models.models.flow.neural_spline import SplineCouplingLayer
from artifex.generative_models.models.flow.real_nvp import CouplingLayer


def _derive_check_grads_tol(
    fn: object,
    arg: object,
    *,
    eps: float,
    order: int,
    seed: int,
    num_probes: int = 8,
) -> float:
    """Derive the central-difference error bound for ``jax.test_util.check_grads`` via AD.

    ``check_grads`` checks each derivative level against a first-order central difference of
    the AD derivative along random standard-normal directions ``v``
    (``jax/_src/public_test_util.py:368-388``). For a scalar function ``g``, the central
    difference ``(g(x + eps v) - g(x - eps v)) / (2 eps)`` has truncation plus cancellation
    error ``(eps^2 / 6) * |D^3 g[v, v, v]| + (u / eps) * |g(x)|``. Evaluating ``|g|`` and
    nested ``jax.jvp`` directional derivatives directly at ``arg`` over ``num_probes``
    standard-normal directions gives a problem-derived bound; a factor of ``4.0`` covers the
    tail ratio between ``check_grads``'s internal normal draw and ``num_probes`` probes.
    """
    u64 = unit_roundoff(jnp.float64)
    rng = np.random.default_rng(seed)

    def _rand_like(tree: object) -> object:
        return jax.tree.map(
            lambda leaf: jnp.asarray(rng.standard_normal(leaf.shape), dtype=jnp.float64),
            tree,
        )

    def _directional_deriv(func: object, v: object) -> object:
        return lambda x: jax.jvp(func, (x,), (v,))[1]  # type: ignore[arg-type]

    g0_abs = float(jnp.abs(fn(arg)))  # type: ignore[operator]
    max_bound = 0.0
    for _ in range(num_probes):
        v1 = _rand_like(arg)
        # Order 1: central diff of f along v1 -> needs |f| and |D^3 f[v1, v1, v1]|.
        d1 = _directional_deriv(fn, v1)
        d2 = _directional_deriv(d1, v1)
        d3 = _directional_deriv(d2, v1)
        d3_val = float(jnp.abs(d3(arg)))  # type: ignore[operator]
        max_bound = max(max_bound, (eps**2 / 6.0) * d3_val + (u64 / eps) * g0_abs)

        if order >= 2:
            # Order 2: central diff of g1(x) = D f(x)[v1] along v2 -> needs |g1| and
            # |D^3 g1[v2, v2, v2]| = |D^4 f[v1, v2, v2, v2]|.
            v2 = _rand_like(arg)
            g1_abs = float(jnp.abs(d1(arg)))  # type: ignore[operator]
            g1_d1 = _directional_deriv(d1, v2)
            g1_d2 = _directional_deriv(g1_d1, v2)
            g1_d3 = _directional_deriv(g1_d2, v2)
            g1_d3_val = float(jnp.abs(g1_d3(arg)))  # type: ignore[operator]
            max_bound = max(max_bound, (eps**2 / 6.0) * g1_d3_val + (u64 / eps) * g1_abs)

    # Factor 4.0 accounts for the tail ratio between check_grads's random normal draw and
    # num_probes = 8 probe draws in dimension n.
    return 4.0 * max_bound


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

        eps = 1e-6
        fd_tol = _derive_check_grads_tol(loss_fn, x_f64, eps=eps, order=2, seed=1580)
        jtu.check_grads(
            loss_fn,
            (x_f64,),
            order=2,
            modes=("fwd", "rev"),
            eps=eps,
            atol=fd_tol,
            rtol=fd_tol,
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

        param_fd_tol = _derive_check_grads_tol(param_loss, params, eps=eps, order=1, seed=1581)
        jtu.check_grads(
            param_loss,
            (params,),
            order=1,
            modes=("fwd", "rev"),
            eps=eps,
            atol=param_fd_tol,
            rtol=param_fd_tol,
        )


def test_coupling_check_grads_rejects_second_derivative_defect() -> None:
    """Positive control: a 1e-6 relative second-derivative defect fails at the derived bound."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(158)
        layer = _build_layer("coupling", "checkerboard", nnx.Rngs(158))
        x_f64 = jnp.asarray(rng.uniform(-0.8, 0.8, size=(2, 2, 2, 2)), dtype=jnp.float64)
        weights = jnp.asarray(rng.uniform(0.3, 1.2, size=x_f64.shape), dtype=jnp.float64)

        def clean_loss(inp: jax.Array) -> jax.Array:
            out, ldj = layer.forward(jnp.asarray(inp))
            return jnp.sum(weights * out) + jnp.sum(ldj)

        @jax.custom_jvp
        def perturbed_grad_term(inp: jax.Array) -> jax.Array:
            return clean_loss(inp)

        @perturbed_grad_term.defjvp
        def _jvp(
            primals: tuple[jax.Array], tangents: tuple[jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            (inp,) = primals
            (t_inp,) = tangents
            inp_arr = jnp.asarray(inp)
            t_arr = jnp.asarray(t_inp)
            primal, tangent = jax.jvp(clean_loss, (inp_arr,), (t_arr,))
            # Exact primal and first derivative at x_f64, with a 1e-6 relative error in d^2f/dx^2.
            defect = 1e-6 * jnp.sum((inp_arr - jax.lax.stop_gradient(inp_arr)) * t_arr)
            return primal, tangent + defect

        eps = 1e-6
        fd_tol = _derive_check_grads_tol(clean_loss, x_f64, eps=eps, order=2, seed=1582)
        # Passes at the old loose 1e-4 bound, fails at the derived first-difference bound.
        jtu.check_grads(
            perturbed_grad_term,
            (x_f64,),
            order=2,
            modes=("fwd", "rev"),
            eps=eps,
            atol=1e-4,
            rtol=1e-4,
        )
        with pytest.raises(AssertionError):
            jtu.check_grads(
                perturbed_grad_term,
                (x_f64,),
                order=2,
                modes=("fwd", "rev"),
                eps=eps,
                atol=fd_tol,
                rtol=fd_tol,
            )


@pytest.mark.parametrize("layer_kind", ["coupling", "conditional", "spline"])
@pytest.mark.parametrize("mask_type", ["checkerboard", "channel-wise"])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_coupling_layers_transforms_jit_vmap_jacfwd_jacrev_nnx_jit(
    layer_kind: str,
    mask_type: str,
    direction: str,
) -> None:
    """Coupling layers compose under jit, vmap, jacfwd, jacrev, and nnx.jit across all modes."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(159)
        layer = _build_layer(layer_kind, mask_type, nnx.Rngs(159))
        x = jnp.asarray(rng.uniform(-0.8, 0.8, size=(2, 2, 2, 2)), dtype=jnp.float64)
        cond = jnp.asarray(rng.uniform(-0.5, 0.5, size=(2, 3)), dtype=jnp.float64)

        def apply_single(xi: jax.Array, ci: jax.Array) -> tuple[jax.Array, jax.Array]:
            xb = xi[None, ...]
            cb = ci[None, ...]
            if isinstance(layer, ConditionalCouplingLayer):
                out, ldj = (
                    layer.forward(xb, condition=cb)
                    if direction == "forward"
                    else layer.inverse(xb, condition=cb)
                )
            else:
                out, ldj = layer.forward(xb) if direction == "forward" else layer.inverse(xb)
            return out[0], ldj[0]

        vmapped_out, vmapped_ldj = jax.jit(jax.vmap(apply_single))(x, cond)

        @nnx.jit
        def nnx_apply(
            mod: CouplingLayer | ConditionalCouplingLayer | SplineCouplingLayer,
            inp: jax.Array,
            c: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            if isinstance(mod, ConditionalCouplingLayer):
                return (
                    mod.forward(inp, condition=c)
                    if direction == "forward"
                    else mod.inverse(inp, condition=c)
                )
            return mod.forward(inp) if direction == "forward" else mod.inverse(inp)

        jitted_out, jitted_ldj = nnx_apply(layer, x, cond)
        assert bool(jnp.allclose(vmapped_out, jitted_out, rtol=1e-12, atol=1e-12))
        assert bool(jnp.allclose(vmapped_ldj, jitted_ldj, rtol=1e-12, atol=1e-12))

        # Exact Jacobian log-determinant matches reported log_det via both jacfwd and jacrev.
        def flat_single(xf: jax.Array) -> jax.Array:
            out, _ = apply_single(xf.reshape(2, 2, 2), cond[0])
            return out.reshape(-1)

        x0_flat = x[0].reshape(-1)
        jf = jax.jacfwd(flat_single)(x0_flat)
        jr = jax.jacrev(flat_single)(x0_flat)
        assert bool(jnp.allclose(jf, jr, rtol=1e-12, atol=1e-12))
        _, slogdet_ref = jnp.linalg.slogdet(jf)
        kappa_ldj = float(
            mixed_condition_number(
                lambda xf: jnp.linalg.slogdet(jax.jacfwd(flat_single)(xf))[1], x0_flat
            )
        )
        assert_forward_error(
            jitted_ldj[0],
            slogdet_ref,
            condition=kappa_ldj,
            what=f"{layer_kind}/{mask_type}/{direction} log_det vs slogdet(jacfwd)",
        )
