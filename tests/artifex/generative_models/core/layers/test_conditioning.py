"""Tests for adaptive conditioning and gated feed-forward backbone layers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.layers import (
    AdaLN,
    AdaLNConfig,
    AdaptiveLayerNormModulation,
    AdaptiveLayerNormModulationConfig,
    call_strict_layer_norm,
    modulate,
    StrictLayerNorm,
    SwiGLU,
    SwiGLUConfig,
)


class TestModulateAndAdaLNModulation:
    """Tests for modulate and AdaptiveLayerNormModulation."""

    def test_modulate_matches_affine_formula(self) -> None:
        """modulate computes x * (1 + scale) + shift."""
        x = jnp.array([[[1.0, -2.0], [3.0, 4.0]]])
        shift = jnp.array([[[0.5, -0.5]]])
        scale = jnp.array([[[0.25, -0.5]]])
        expected = x * (1.0 + scale) + shift
        assert jnp.allclose(modulate(x, shift, scale), expected, atol=1e-7)

    def test_zero_init_produces_zero_chunks_and_finite_grads(self) -> None:
        """Zero-initialized adaLN-Zero emits zero shift/scale/gate chunks initially."""
        mod = AdaptiveLayerNormModulation(
            AdaptiveLayerNormModulationConfig(
                cond_dim=8, feature_dim=6, num_chunks=6, zero_init=True
            ),
            rngs=nnx.Rngs(0),
        )
        c = jax.random.normal(jax.random.key(1), (2, 8))
        chunks = mod(c)
        assert len(chunks) == 6
        for chunk in chunks:
            assert chunk.shape == (2, 6)
            assert jnp.allclose(chunk, jnp.zeros((2, 6)), atol=1e-7)

        def loss_fn(m: AdaptiveLayerNormModulation, cond: jax.Array) -> jax.Array:
            return sum((jnp.sum(ch**2) for ch in m(cond)), jnp.asarray(0.0))

        grads = nnx.grad(loss_fn)(mod, c)
        leaves = jax.tree.leaves(grads)
        assert all(bool(jnp.isfinite(leaf).all()) for leaf in leaves)


class TestAdaLN:
    """Tests for sigmoid-gated AdaLN conditioning layer."""

    def test_matches_explicit_equation_in_float64(self) -> None:
        """AdaLN matches sigmoid(W_s LN(c) + b_s) * LN(x) + W_b LN(c) in float64."""
        with jax.enable_x64(True):
            layer = AdaLN(
                AdaLNConfig(
                    feature_dim=8,
                    cond_dim=6,
                    epsilon=1e-5,
                    dtype=jnp.float64,
                    param_dtype=jnp.float64,
                    precision=jax.lax.Precision.HIGHEST,
                ),
                rngs=nnx.Rngs(0),
            )
            x = jax.random.normal(jax.random.key(2), (2, 5, 8), dtype=jnp.float64)
            c = jax.random.normal(jax.random.key(3), (2, 5, 6), dtype=jnp.float64)
            out = layer(x, c)

            x_norm = layer.norm_x(x)
            c_norm = layer.norm_c(c)
            expected = jax.nn.sigmoid(layer.scale_proj(c_norm)) * x_norm + layer.shift_proj(c_norm)
            assert out.dtype == jnp.float64
            assert jnp.allclose(out, expected, atol=1e-13)

    def test_jit_vmap_and_grad(self) -> None:
        """AdaLN composes cleanly under nnx.jit, jax.vmap, and nnx.grad."""
        layer = AdaLN(AdaLNConfig(feature_dim=8, cond_dim=6), rngs=nnx.Rngs(4))
        x = jax.random.normal(jax.random.key(5), (3, 4, 8))
        c = jax.random.normal(jax.random.key(6), (3, 4, 6))
        y_jit = nnx.jit(lambda m, a, b: m(a, b))(layer, x, c)
        y_vmap = jax.vmap(lambda a, b: layer(a, b))(x, c)
        assert jnp.allclose(y_jit, y_vmap, atol=1e-6)

        grads = nnx.grad(lambda m, a, b: jnp.sum(m(a, b)))(layer, x, c)
        assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(grads))


class TestSwiGLU:
    """Tests for SwiGLU gated feed-forward layer."""

    def test_matches_explicit_formula_and_zero_init_output(self) -> None:
        """SwiGLU computes out(silu(gate(norm(x))) * value(norm(x))) and supports zero init."""
        with jax.enable_x64(True):
            ffn = SwiGLU(
                SwiGLUConfig(
                    in_features=8,
                    hidden_features=16,
                    use_pre_norm=True,
                    use_bias=False,
                    zero_init_output=False,
                    epsilon=1e-5,
                    dtype=jnp.float64,
                    param_dtype=jnp.float64,
                    precision=jax.lax.Precision.HIGHEST,
                ),
                rngs=nnx.Rngs(7),
            )
            x = jax.random.normal(jax.random.key(8), (2, 5, 8), dtype=jnp.float64)
            out = ffn(x)
            assert ffn.norm is not None
            h = ffn.norm(x)
            expected = ffn.proj_out(nnx.silu(ffn.proj_gate(h)) * ffn.proj_value(h))
            assert out.dtype == jnp.float64
            assert jnp.allclose(out, expected, atol=1e-13)

        ffn_zero = SwiGLU(
            SwiGLUConfig(in_features=8, hidden_features=16, zero_init_output=True),
            rngs=nnx.Rngs(9),
        )
        x32 = jax.random.normal(jax.random.key(10), (2, 5, 8))
        assert jnp.allclose(ffn_zero(x32), jnp.zeros_like(x32), atol=1e-7)

    def test_jit_and_grad_without_pre_norm(self) -> None:
        """SwiGLU works without pre-norm and preserves finite gradients."""
        ffn = SwiGLU(
            SwiGLUConfig(in_features=8, hidden_features=12, use_pre_norm=False),
            rngs=nnx.Rngs(11),
        )
        x = jax.random.normal(jax.random.key(12), (2, 4, 8))
        y = nnx.jit(lambda m, a: m(a))(ffn, x)
        assert y.shape == (2, 4, 8)
        grads = nnx.grad(lambda m, a: jnp.sum(m(a) ** 2))(ffn, x)
        assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(grads))


class TestConditioningStrictDtypePromotion:
    """Strict dtype promotion, mixed input/param dtypes, and AD checks."""

    def test_conditioning_layers_under_strict_promotion_and_mixed_dtypes(self) -> None:
        """modulate, AdaptiveLayerNormModulation, AdaLN, and SwiGLU work under strict mode."""
        from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            # 1. modulate: bf16/fp32/fp64 and mixed (bf16, fp32) inputs.
            keys = jax.random.split(jax.random.key(31), 3)
            x64 = jax.random.normal(keys[0], (2, 4, 6), dtype=jnp.float64)
            s64 = jax.random.normal(keys[1], (2, 1, 6), dtype=jnp.float64)
            sc64 = jax.random.normal(keys[2], (2, 1, 6), dtype=jnp.float64)
            ref_mod = x64 * (jnp.asarray(1.0, dtype=jnp.float64) + sc64) + s64
            kappa_mod = mixed_condition_number(
                lambda a, b, c: a * (jnp.asarray(1.0, dtype=jnp.float64) + c) + b,
                x64,
                s64,
                sc64,
            )
            for dt in (jnp.bfloat16, jnp.float32, jnp.float64):
                out_m = modulate(x64.astype(dt), s64.astype(dt), sc64.astype(dt))
                assert out_m.dtype == dt
                assert_forward_error(out_m, ref_mod, condition=kappa_mod, what=f"modulate {dt}")
            x_bf = x64.astype(jnp.bfloat16)
            s_f32 = s64.astype(jnp.float32)
            sc_bf = sc64.astype(jnp.bfloat16)
            mixed_m = modulate(x_bf, s_f32, sc_bf)
            ref_mixed = x_bf.astype(jnp.float64) * (
                jnp.asarray(1.0, dtype=jnp.float64) + sc_bf.astype(jnp.float64)
            ) + s_f32.astype(jnp.float64)
            assert mixed_m.dtype == jnp.float32
            assert_forward_error(
                mixed_m, ref_mixed, condition=kappa_mod, what="modulate mixed bf16/fp32"
            )

            # 2. AdaptiveLayerNormModulation, AdaLN, and SwiGLU with bf16/fp64 inputs & fp32 params.
            for dt in (jnp.bfloat16, jnp.float32, jnp.float64):
                x = jax.random.normal(jax.random.key(32), (2, 4, 8), dtype=dt)
                c = jax.random.normal(jax.random.key(33), (2, 4, 6), dtype=dt)

                mod = AdaptiveLayerNormModulation(
                    AdaptiveLayerNormModulationConfig(
                        cond_dim=6,
                        feature_dim=8,
                        num_chunks=6,
                        zero_init=False,
                        dtype=dt,
                        param_dtype=jnp.float32,
                    ),
                    rngs=nnx.Rngs(1),
                )
                chunks_e = mod(c)
                chunks_j = nnx.jit(lambda m, inp: m(inp))(mod, c)
                assert all(ch.dtype == dt and bool(jnp.all(jnp.isfinite(ch))) for ch in chunks_e)
                assert all(ch.dtype == dt and bool(jnp.all(jnp.isfinite(ch))) for ch in chunks_j)
                g_mod = nnx.grad(
                    lambda m, inp: sum((jnp.sum(ch * ch) for ch in m(inp)), jnp.zeros((), dtype=dt))
                )(mod, c)
                assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_mod))

                adaln = AdaLN(
                    AdaLNConfig(feature_dim=8, cond_dim=6, dtype=dt, param_dtype=jnp.float32),
                    rngs=nnx.Rngs(2),
                )
                y_e = adaln(x, c)
                y_j = nnx.jit(lambda m, a, b: m(a, b))(adaln, x, c)
                assert y_e.dtype == dt and y_j.dtype == dt
                assert bool(jnp.all(jnp.isfinite(y_e))) and bool(jnp.all(jnp.isfinite(y_j)))
                g_ada = nnx.grad(lambda m, a, b: jnp.sum(m(a, b) ** 2))(adaln, x, c)
                assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_ada))

                for use_pre_norm in (True, False):
                    ffn = SwiGLU(
                        SwiGLUConfig(
                            in_features=8,
                            hidden_features=12,
                            use_pre_norm=use_pre_norm,
                            dtype=dt,
                            param_dtype=jnp.float32,
                        ),
                        rngs=nnx.Rngs(3),
                    )
                    z_e = ffn(x)
                    z_j = nnx.jit(lambda m, a: m(a))(ffn, x)
                    assert z_e.dtype == dt and z_j.dtype == dt
                    assert bool(jnp.all(jnp.isfinite(z_e))) and bool(jnp.all(jnp.isfinite(z_j)))
                    g_ffn = nnx.grad(lambda m, a: jnp.sum(m(a) ** 2))(ffn, x)
                    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_ffn))

    def test_strict_layer_norm_pure_strict_matches_two_pass_across_six_dtypes(self) -> None:
        """Pure-strict StrictLayerNorm matches two-pass LayerNorm across all 6 dtypes."""
        from substrax.testing.accuracy import assert_forward_error

        with jax.enable_x64(True):
            real_dtypes = (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)
            complex_dtypes = (jnp.complex64, jnp.complex128)
            base_real = jax.random.normal(jax.random.key(41), (2, 4, 8), dtype=jnp.float64)
            base_imag = jax.random.normal(jax.random.key(42), (2, 4, 8), dtype=jnp.float64)
            mask = jnp.array([True, True, True, True, True, True, False, False])

            for dt in (*real_dtypes, *complex_dtypes):
                ln = nnx.LayerNorm(
                    8,
                    dtype=dt,
                    param_dtype=jnp.float64 if dt in (jnp.float64, jnp.complex128) else jnp.float32,
                    use_fast_variance=False,
                    rngs=nnx.Rngs(5),
                )
                wrapped = StrictLayerNorm(ln)
                x = (
                    (base_real + 1j * base_imag).astype(dt)
                    if dt in complex_dtypes
                    else base_real.astype(dt)
                )
                with jax.numpy_dtype_promotion("standard"):
                    ref_plain = ln(x)
                    ref_masked = ln(x, mask=mask)

                with (
                    jax.numpy_dtype_promotion("strict"),
                    jax.numpy_rank_promotion("raise"),
                    jax.debug_nans(True),
                    jax.debug_infs(True),
                ):
                    got_plain = nnx.jit(lambda m, a: m(a))(wrapped, x)
                    got_masked = call_strict_layer_norm(ln, x, mask=mask)
                    assert got_plain.dtype == dt
                    assert got_masked.dtype == dt
                    if dt in complex_dtypes:
                        assert_forward_error(
                            (jnp.real(got_plain), jnp.imag(got_plain)),
                            (jnp.real(ref_plain), jnp.imag(ref_plain)),
                            condition=5.0,
                            what=f"StrictLayerNorm {dt}",
                        )
                        assert_forward_error(
                            (jnp.real(got_masked), jnp.imag(got_masked)),
                            (jnp.real(ref_masked), jnp.imag(ref_masked)),
                            condition=5.0,
                            what=f"StrictLayerNorm masked {dt}",
                        )
                    else:
                        assert_forward_error(
                            got_plain, ref_plain, condition=5.0, what=f"StrictLayerNorm {dt}"
                        )
                        assert_forward_error(
                            got_masked,
                            ref_masked,
                            condition=5.0,
                            what=f"StrictLayerNorm masked {dt}",
                        )

            # High-mean cancellation control: two-pass stays accurate in float32 even when
            # wrapped nnx.LayerNorm was constructed with default use_fast_variance=True.
            ln_default = nnx.LayerNorm(8, rngs=nnx.Rngs(6))
            shifted = jnp.float32(1e4) + base_real.astype(jnp.float32)
            with (
                jax.numpy_dtype_promotion("strict"),
                jax.debug_nans(True),
                jax.debug_infs(True),
            ):
                out_shifted = StrictLayerNorm(ln_default)(shifted)
                assert jnp.all(jnp.isfinite(out_shifted))
                assert float(jnp.max(jnp.abs(jnp.std(out_shifted, axis=-1) - 1.0))) < 1e-2

    @pytest.mark.xfail(
        strict=True,
        raises=jax.dtypes.TypePromotionError,
        reason="Upstream Flax _compute_stats fails under strict promotion; avitai/artifex#139",
    )
    def test_upstream_flax_layernorm_supports_strict_dtype_promotion(self) -> None:
        """Canary that XPASSes once upstream Flax supports LayerNorm under strict promotion."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            ln = nnx.LayerNorm(4, dtype=jnp.float64, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
            out = ln(jnp.ones((2, 4), dtype=jnp.float64))
            assert out.dtype == jnp.float64
