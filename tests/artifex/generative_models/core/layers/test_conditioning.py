"""Tests for adaptive conditioning and gated feed-forward backbone layers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.layers import (
    AdaLN,
    AdaLNConfig,
    AdaptiveLayerNormModulation,
    AdaptiveLayerNormModulationConfig,
    modulate,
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
