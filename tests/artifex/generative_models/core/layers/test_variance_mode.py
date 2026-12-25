"""Regression tests for two-pass vs one-pass variance in normalization layers (#149).

Pins the numerical reason every ``nnx.LayerNorm``, ``nnx.BatchNorm``, and
``nnx.GroupNorm`` in artifex sets ``use_fast_variance=False``: Flax's default
``use_fast_variance=True`` evaluates ``E[x^2] - E[x]^2``, which suffers
catastrophic cancellation on shifted inputs in ``float32`` and ``bfloat16``.

Every tolerance is derived from ``substrax.testing.accuracy.mixed_condition_number``
at the tested input rather than picked empirically.
"""

from __future__ import annotations

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _shifted_input(dtype: jnp.dtype = jnp.float32) -> jax.Array:
    """Shifted 1D vector with mean 1e4 and spread [-1, 1] (~0.334 variance)."""
    return jnp.asarray(1e4, dtype=dtype) + jnp.linspace(-1.0, 1.0, 1024, dtype=dtype)


def _two_pass_variance_f64(x: jax.Array) -> jax.Array:
    """Exact float64 two-pass population variance."""
    mean = jnp.mean(x)
    return jnp.mean((x - mean) ** 2)


def _shifted_one_pass_variance(x: jax.Array) -> jax.Array:
    """Chan, Golub & LeVeque (1983, eq. 1.7) shifted-data one-pass variance with K = x[0]."""
    anchor = lax.stop_gradient(x[0])
    shifted = x - anchor
    mu_s = jnp.mean(shifted)
    mu2_s = jnp.mean(shifted * shifted)
    return jnp.maximum(jnp.asarray(0.0, dtype=x.dtype), mu2_s - mu_s * mu_s)


def _chan_parallel_variance(x: jax.Array) -> jax.Array:
    """Chan, Golub & LeVeque (1979/1983) single-pass parallel (count, mean, M2) reduction."""

    def combine(
        stat_a: tuple[jax.Array, jax.Array, jax.Array],
        stat_b: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        count_a, mean_a, m2_a = stat_a
        count_b, mean_b, m2_b = stat_b
        new_count = count_a + count_b
        safe_count = jnp.where(new_count > 0.0, new_count, 1.0)
        delta = mean_b - mean_a
        new_mean = mean_a + delta * (count_b / safe_count)
        new_m2 = m2_a + m2_b + (delta * delta) * (count_a * count_b / safe_count)
        is_a_empty = count_a == 0.0
        is_b_empty = count_b == 0.0
        out_mean = jnp.where(is_a_empty, mean_b, jnp.where(is_b_empty, mean_a, new_mean))
        out_m2 = jnp.where(is_a_empty, m2_b, jnp.where(is_b_empty, m2_a, new_m2))
        return (new_count, out_mean, out_m2)

    init = (
        jnp.asarray(0.0, dtype=x.dtype),
        jnp.asarray(0.0, dtype=x.dtype),
        jnp.asarray(0.0, dtype=x.dtype),
    )
    count, _, m2 = lax.reduce((jnp.ones_like(x), x, jnp.zeros_like(x)), init, combine, (0,))
    return jnp.maximum(jnp.asarray(0.0, dtype=x.dtype), m2 / jnp.maximum(count, 1.0))


def _batch_norm_variance(x: jax.Array, *, use_fast_variance: bool) -> jax.Array:
    """Measure the exact batch variance computed by ``nnx.BatchNorm`` via ``momentum=0.0``."""
    bn = nnx.BatchNorm(
        1,
        momentum=0.0,
        use_fast_variance=use_fast_variance,
        rngs=nnx.Rngs(0),
    )
    bn(x[:, None], use_running_average=False)
    return bn.var[...][0]


def test_two_pass_variance_avoids_large_mean_cancellation() -> None:
    """Two-pass variance satisfies the derived condition bound; one-pass E[x^2]-E[x]^2 fails."""
    x = _shifted_input(jnp.float32)
    x_f64 = jnp.asarray(np.asarray(x, dtype=np.float64))

    with jax.enable_x64(True):
        ref_var = _two_pass_variance_f64(x_f64)
        condition = float(mixed_condition_number(_two_pass_variance_f64, x_f64))

    assert condition > 1e4

    two_pass_var = _batch_norm_variance(x, use_fast_variance=False)
    one_pass_var = _batch_norm_variance(x, use_fast_variance=True)

    assert_forward_error(
        two_pass_var,
        ref_var,
        condition=condition,
        what="two-pass variance at mean=1e4",
    )

    with pytest.raises(AssertionError, match="one-pass variance at mean=1e4"):
        assert_forward_error(
            one_pass_var,
            ref_var,
            condition=condition,
            what="one-pass variance at mean=1e4",
        )


def test_one_pass_shifted_outlier_vulnerability_vs_chan_parallel() -> None:
    """Shifted-data one-pass fails on a single outlier at x[0]; Chan parallel passes both."""
    shifted = _shifted_input(jnp.float32)
    outlier = jnp.concatenate(
        [jnp.array([1e4], dtype=jnp.float32), jnp.linspace(-1.0, 1.0, 1023, dtype=jnp.float32)]
    )

    with jax.enable_x64(True):
        shifted_f64 = jnp.asarray(np.asarray(shifted, dtype=np.float64))
        shifted_ref = _two_pass_variance_f64(shifted_f64)
        shifted_kappa = float(mixed_condition_number(_two_pass_variance_f64, shifted_f64))

        outlier_f64 = jnp.asarray(np.asarray(outlier, dtype=np.float64))
        outlier_ref = _two_pass_variance_f64(outlier_f64)
        outlier_kappa = float(mixed_condition_number(_two_pass_variance_f64, outlier_f64))

    assert_forward_error(
        jax.jit(_shifted_one_pass_variance)(shifted),
        shifted_ref,
        condition=shifted_kappa,
        what="shifted one-pass variance on uniform shift",
    )
    assert_forward_error(
        jax.jit(_chan_parallel_variance)(shifted),
        shifted_ref,
        condition=shifted_kappa,
        what="Chan parallel variance on uniform shift",
    )

    with pytest.raises(AssertionError, match=r"shifted one-pass variance on x\[0\] outlier"):
        assert_forward_error(
            jax.jit(_shifted_one_pass_variance)(outlier),
            outlier_ref,
            condition=outlier_kappa,
            what="shifted one-pass variance on x[0] outlier",
        )
    assert_forward_error(
        jax.jit(_chan_parallel_variance)(outlier),
        outlier_ref,
        condition=outlier_kappa,
        what="Chan parallel variance on x[0] outlier",
    )


def _reference_norm_f64(x: jax.Array, axes: tuple[int, ...], epsilon: float) -> jax.Array:
    """Reference float64 two-pass standardization along ``axes``."""
    mean = jnp.mean(x, axis=axes, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=axes, keepdims=True)
    return (x - mean) * lax.rsqrt(var + epsilon)


@pytest.mark.parametrize("norm_kind", ["layer", "batch", "group"])
def test_norm_layers_two_pass_transforms_and_accuracy(norm_kind: str) -> None:
    """LayerNorm, BatchNorm, and GroupNorm with use_fast_variance=False match f64 under jit/grad/vmap."""
    eps = 1e-5
    base = _shifted_input(jnp.float32)

    if norm_kind == "layer":
        x = base[None, :]
        axes = (1,)
        two_pass = nnx.LayerNorm(1024, epsilon=eps, use_fast_variance=False, rngs=nnx.Rngs(0))
        one_pass = nnx.LayerNorm(1024, epsilon=eps, use_fast_variance=True, rngs=nnx.Rngs(0))
        call = lambda mod, arr: mod(arr)
    elif norm_kind == "batch":
        x = jnp.stack([base, base + jnp.float32(0.5)], axis=-1)
        axes = (0,)
        two_pass = nnx.BatchNorm(2, epsilon=eps, use_fast_variance=False, rngs=nnx.Rngs(0))
        one_pass = nnx.BatchNorm(2, epsilon=eps, use_fast_variance=True, rngs=nnx.Rngs(0))
        call = lambda mod, arr: mod(arr, use_running_average=False)
    else:
        x = base.reshape(1, 256, 4)
        axes = (1, 2)
        two_pass = nnx.GroupNorm(
            4, num_groups=1, epsilon=eps, use_fast_variance=False, rngs=nnx.Rngs(0)
        )
        one_pass = nnx.GroupNorm(
            4, num_groups=1, epsilon=eps, use_fast_variance=True, rngs=nnx.Rngs(0)
        )
        call = lambda mod, arr: mod(arr)

    x_f64 = jnp.asarray(np.asarray(x, dtype=np.float64))
    with jax.enable_x64(True):
        ref_out = _reference_norm_f64(x_f64, axes, eps)
        norm_kappa = float(
            mixed_condition_number(lambda v: _reference_norm_f64(v, axes, eps), x_f64)
        )

    @nnx.jit
    def jit_apply(mod: nnx.Module, arr: jax.Array) -> jax.Array:
        return call(mod, arr)

    out_two = jit_apply(two_pass, x)
    out_one = jit_apply(one_pass, x)

    assert_forward_error(
        out_two,
        ref_out,
        condition=norm_kappa,
        what=f"{norm_kind} two-pass norm output",
    )
    with pytest.raises(AssertionError, match=f"{norm_kind} one-pass norm output"):
        assert_forward_error(
            out_one,
            ref_out,
            condition=norm_kappa,
            what=f"{norm_kind} one-pass norm output",
        )

    weights = jnp.linspace(0.1, 1.0, x.size, dtype=jnp.float32).reshape(x.shape)

    def loss_fn(mod: nnx.Module, arr: jax.Array) -> jax.Array:
        return jnp.sum(call(mod, arr) * weights)

    @nnx.jit
    def grad_input(mod: nnx.Module, arr: jax.Array) -> jax.Array:
        return nnx.grad(loss_fn, argnums=1)(mod, arr)

    grad_two = grad_input(two_pass, x)
    assert jnp.all(jnp.isfinite(grad_two))

    with jax.enable_x64(True):
        w_f64 = jnp.asarray(np.asarray(weights, dtype=np.float64))
        ref_grad = jax.grad(lambda v: jnp.sum(_reference_norm_f64(v, axes, eps) * w_f64))(x_f64)
        grad_kappa = float(
            mixed_condition_number(
                lambda v: jax.grad(lambda z: jnp.sum(_reference_norm_f64(z, axes, eps) * w_f64))(v),
                x_f64,
            )
        )
    assert_forward_error(
        grad_two,
        ref_grad,
        condition=grad_kappa,
        what=f"{norm_kind} two-pass input gradient",
    )

    # jax.vmap over a leading axis matches individual evaluations for all three norm layers.
    stacked = jnp.stack([x, x + jnp.float32(10.0)], axis=0)
    graphdef, state = nnx.split(two_pass)

    def pure_apply(st: nnx.State, arr: jax.Array) -> jax.Array:
        mod = nnx.merge(graphdef, st)
        return call(mod, arr)

    vmapped = jax.jit(jax.vmap(pure_apply, in_axes=(None, 0)))(state, stacked)
    assert jnp.all(jnp.isfinite(vmapped))
    assert_forward_error(
        vmapped[0],
        ref_out,
        condition=norm_kappa,
        what=f"{norm_kind} vmapped two-pass norm output",
    )


def test_bfloat16_two_pass_layer_norm_avoids_cancellation() -> None:
    """In bfloat16 with float32 stats promotion, two-pass avoids cancellation on shifted inputs."""
    # Mean 256 with spread [-1, 1] is representable in bfloat16 (7 mantissa bits: 256 +/- 2).
    x_bf16 = jnp.asarray(256.0, dtype=jnp.bfloat16) + jnp.linspace(
        -16.0, 16.0, 1024, dtype=jnp.bfloat16
    )
    x_f64 = jnp.asarray(np.asarray(x_bf16.astype(jnp.float32), dtype=np.float64))
    eps = 1e-5
    with jax.enable_x64(True):
        ref_out = _reference_norm_f64(x_f64[None, :], (1,), eps)
        kappa = float(
            mixed_condition_number(lambda v: _reference_norm_f64(v, (1,), eps), x_f64[None, :])
        )

    ln_two = nnx.LayerNorm(
        1024,
        epsilon=eps,
        dtype=jnp.bfloat16,
        use_fast_variance=False,
        rngs=nnx.Rngs(0),
    )
    out_two = nnx.jit(lambda m, v: m(v))(ln_two, x_bf16[None, :])
    assert out_two.dtype == jnp.bfloat16
    assert_forward_error(
        out_two,
        ref_out,
        condition=kappa,
        what="bfloat16 two-pass LayerNorm output",
    )
