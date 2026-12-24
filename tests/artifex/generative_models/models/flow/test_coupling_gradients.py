"""First- and second-order finite-difference gradient checks for coupling layers (#158)."""

from __future__ import annotations

import functools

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


def _rand_like_tree(rng: np.random.RandomState, tree: object) -> object:
    """Reproduce ``jax._src.public_test_util.rand_like`` for real float64 pytrees."""
    return jax.tree.map(
        lambda leaf: jnp.asarray(rng.randn(*np.shape(leaf)), dtype=jnp.float64),
        tree,
    )


def _level_fd_error_bound(g: object, args: tuple[object, ...], *, eps: float) -> float:
    """Return exact first-order central-difference error bound for ``check_jvp`` and ``check_vjp``.

    Matches the exact ``np.random.RandomState(0)`` draws of ``check_jvp`` and ``check_vjp``
    (``jax/_src/public_test_util.py:288-337``): ``tangent`` is drawn on ``args`` and
    ``cotangent`` is drawn next from the same generator on ``g(*args)``. Each leaf's central
    difference ``(fl(g(fl(a + eps t))) - fl(g(fl(a - eps t)))) / (2 eps)`` has three first-order
    error terms:
    - truncation: ``(eps^2 / 6) * |D^3 g(a)[t, t, t]|``;
    - argument-addition rounding (``|fl(a +- eps t) - (a +- eps t)| <= u64 |a|``):
      ``(u64 / eps) * sum_j |dg_i/da_j| * |a_j|``;
    - output evaluation rounding: ``(u64 / eps) * |g_i(a)|``.
    """
    u64 = unit_roundoff(jnp.float64)
    rng = np.random.RandomState(0)
    tangent = _rand_like_tree(rng, args)
    g0 = g(*args)  # type: ignore[operator]
    cotangent = _rand_like_tree(rng, g0)

    def _d1(*x: object) -> object:
        return jax.jvp(g, x, tangent)[1]  # type: ignore[arg-type]

    def _d2(*x: object) -> object:
        return jax.jvp(_d1, x, tangent)[1]

    d3 = jax.jvp(_d2, args, tangent)[1]

    # Exact argument-rounding sensitivity sum_j |dg_i/da_j| * |a_j| for each output element i.
    flat_args, unpack_args = jax.flatten_util.ravel_pytree(args)
    abs_flat_args = jnp.abs(flat_args)

    def _flat_g(v: jax.Array) -> jax.Array:
        return jax.flatten_util.ravel_pytree(g(*unpack_args(v)))[0]  # type: ignore[operator]

    jac_flat = jax.jacrev(_flat_g)(flat_args)
    arg_round_flat = jnp.abs(jac_flat) @ abs_flat_args
    flat_g0, _ = jax.flatten_util.ravel_pytree(g0)
    flat_d3, _ = jax.flatten_util.ravel_pytree(d3)
    flat_cot, _ = jax.flatten_util.ravel_pytree(cotangent)

    leaf_err = (eps**2 / 6.0) * jnp.abs(flat_d3) + (u64 / eps) * (jnp.abs(flat_g0) + arg_round_flat)
    jvp_max = float(jnp.max(leaf_err))

    # For check_vjp, the checked quantity is scalar s(a) = <cotangent, g(a)>.
    _, vjp_fn = jax.vjp(g, *args)  # type: ignore[arg-type]
    cot_grads = vjp_fn(cotangent)
    vjp_arg_round = sum(
        float(jnp.sum(jnp.abs(cg) * jnp.abs(a)))
        for cg, a in zip(jax.tree.leaves(cot_grads), jax.tree.leaves(args), strict=True)
    )
    vjp_trunc = (eps**2 / 6.0) * float(jnp.abs(jnp.dot(flat_cot, flat_d3)))
    vjp_out_round = (u64 / eps) * float(jnp.sum(jnp.abs(flat_cot) * jnp.abs(flat_g0)))
    vjp_bound = vjp_trunc + vjp_out_round + (u64 / eps) * vjp_arg_round
    return max(jvp_max, vjp_bound)


def _derive_check_grads_tol(
    fn: object,
    arg: object,
    *,
    eps: float,
    order: int,
) -> float:
    """Derive ``check_grads`` error bound on the exact functions ``check_grads`` differences.

    Mirrors ``jax._src.public_test_util.check_grads`` (lines 368-383) at orders 1 and 2 in
    ``("fwd", "rev")`` modes with zero arbitrary safety factor:
    - order 1: ``fn`` at ``(arg,)``;
    - order 2 fwd: ``functools.partial(jax.jvp, fn)`` at ``((arg,), (arg,))``;
    - order 2 rev: ``f_vjp(*x) = jax.vjp(fn, *x)[1](jax.vjp(fn, *x)[0])`` at ``(arg,)``.
    """
    levels: list[tuple[object, tuple[object, ...]]] = [(fn, (arg,))]
    if order >= 2:
        levels.append((functools.partial(jax.jvp, fn), ((arg,), (arg,))))

        def _f_vjp(*x: object) -> object:
            out_primal, vjp_fn = jax.vjp(fn, *x)  # type: ignore[arg-type]
            return vjp_fn(out_primal)

        levels.append((_f_vjp, (arg,)))

    return max(_level_fd_error_bound(g, a, eps=eps) for g, a in levels)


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
        fd_tol = _derive_check_grads_tol(loss_fn, x_f64, eps=eps, order=2)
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

        param_fd_tol = _derive_check_grads_tol(param_loss, params, eps=eps, order=1)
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
        fd_tol = _derive_check_grads_tol(clean_loss, x_f64, eps=eps, order=2)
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

        def apply_batch(inp: jax.Array) -> tuple[jax.Array, jax.Array]:
            if isinstance(layer, ConditionalCouplingLayer):
                return (
                    layer.forward(inp, condition=cond)
                    if direction == "forward"
                    else layer.inverse(inp, condition=cond)
                )
            return layer.forward(inp) if direction == "forward" else layer.inverse(inp)

        jitted_out, jitted_ldj = nnx_apply(layer, x, cond)
        kappa_out, kappa_ldj_batch = mixed_condition_number(apply_batch, x)
        assert_forward_error(
            vmapped_out,
            jitted_out,
            condition=float(kappa_out),
            what=f"{layer_kind}/{mask_type}/{direction} vmap vs nnx.jit output",
        )
        assert_forward_error(
            vmapped_ldj,
            jitted_ldj,
            condition=float(kappa_ldj_batch),
            what=f"{layer_kind}/{mask_type}/{direction} vmap vs nnx.jit log_det",
        )

        # Exact Jacobian log-determinant matches reported log_det via both jacfwd and jacrev.
        def flat_single(xf: jax.Array) -> jax.Array:
            out, _ = apply_single(xf.reshape(2, 2, 2), cond[0])
            return out.reshape(-1)

        x0_flat = x[0].reshape(-1)
        jf = jax.jacfwd(flat_single)(x0_flat)
        jr = jax.jacrev(flat_single)(x0_flat)
        kappa_jac = float(mixed_condition_number(jax.jacfwd(flat_single), x0_flat))
        assert_forward_error(
            jr,
            jf,
            condition=kappa_jac,
            what=f"{layer_kind}/{mask_type}/{direction} jacrev vs jacfwd",
        )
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
