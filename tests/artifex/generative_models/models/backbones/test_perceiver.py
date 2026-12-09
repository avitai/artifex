"""Tests for generic Perceiver cross-attention latent-bottleneck backbone."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.models.backbones.perceiver import (
    Perceiver,
    PerceiverConfig,
    PerceiverCrossAttentionBlock,
    PerceiverCrossAttentionConfig,
    PerceiverResampler,
    PerceiverResamplerConfig,
)


def _jacobian_condition_number(fn: Any, x: jax.Array) -> float:
    """Compute exact 2-norm input sensitivity ||J||_F * ||x||_2 / ||f(x)||_2 in float64."""
    with jax.enable_x64(True):
        x64 = jnp.asarray(x, dtype=jnp.float64)
        y64 = fn(x64)
        jac = jax.jacfwd(lambda inp: fn(inp).ravel())(x64)
        jac_2d = jac.reshape(y64.size, x64.size)
        x_norm = float(jnp.linalg.norm(x64))
        y_norm = max(float(jnp.linalg.norm(y64)), 1e-300)
        return max(float(jnp.linalg.norm(jac_2d)) * x_norm / y_norm, 1.0)


class TestPerceiverCrossAttentionBlock:
    """Mode handling (.eval() / nnx.view), held-RNG absence, and all-False mask guard."""

    def test_eval_mode_and_view_govern_dropout_without_holding_rngs(self) -> None:
        block = PerceiverCrossAttentionBlock(
            PerceiverCrossAttentionConfig(
                query_dim=16,
                context_dim=12,
                num_heads=4,
                dropout_rate=0.5,
            ),
            rngs=nnx.Rngs(0),
        )
        # No RngKey should be held on the attention or dropout submodules.
        rng_state = nnx.state(block, nnx.RngState)
        assert jax.tree.leaves(rng_state) == []

        queries = jax.random.normal(jax.random.key(0), (2, 4, 16))
        context = jax.random.normal(jax.random.key(1), (2, 6, 12))

        # In training mode, distinct dropout keys produce distinct outputs.
        train_a = block(queries, context, rngs=nnx.Rngs(dropout=1))
        train_b = block(queries, context, rngs=nnx.Rngs(dropout=2))
        assert not bool(jnp.allclose(train_a, train_b))

        # nnx.view(block, deterministic=True) is deterministic even with keys.
        eval_view = nnx.view(block, deterministic=True)
        view_a = eval_view(queries, context, rngs=nnx.Rngs(dropout=1))
        view_b = eval_view(queries, context, rngs=nnx.Rngs(dropout=2))
        np.testing.assert_array_equal(np.asarray(view_a), np.asarray(view_b))

        # .eval() switches dropout off even when rngs are passed.
        block.eval()
        eval_a = block(queries, context, rngs=nnx.Rngs(dropout=1))
        eval_b = block(queries, context, rngs=nnx.Rngs(dropout=2))
        eval_none = block(queries, context)
        np.testing.assert_array_equal(np.asarray(eval_a), np.asarray(eval_b))
        np.testing.assert_array_equal(np.asarray(eval_a), np.asarray(eval_none))

    def test_all_false_context_mask_row_has_finite_forward_and_gradients(self) -> None:
        block = PerceiverCrossAttentionBlock(
            PerceiverCrossAttentionConfig(query_dim=16, context_dim=12, num_heads=4),
            rngs=nnx.Rngs(3),
        )
        queries = jax.random.normal(jax.random.key(0), (2, 4, 16))
        context = jax.random.normal(jax.random.key(1), (2, 6, 12))
        # Row 0 is completely masked out; row 1 has valid context tokens.
        mask = jnp.array([[False] * 6, [True, True, True, False, False, False]])

        def loss_fn(m: PerceiverCrossAttentionBlock, q: jax.Array, c: jax.Array) -> jax.Array:
            return jnp.mean(m(q, c, context_mask=mask) ** 2)

        loss, (grads_m, grad_q, grad_c) = nnx.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            block, queries, context
        )
        assert bool(jnp.isfinite(loss))
        assert bool(jnp.all(jnp.isfinite(grad_q)))
        assert bool(jnp.all(jnp.isfinite(grad_c)))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads_m))

    def test_graph_mode_false_compatibility_with_dropout(self) -> None:
        env = {**os.environ, "NNX_GRAPH_MODE": "false", "JAX_PLATFORMS": "cpu"}
        script = (
            "import flax, jax, numpy as np; "
            "from flax import nnx; "
            "assert flax.config.nnx_graph_mode is False; "
            "from artifex.generative_models.models.backbones.perceiver import "
            "PerceiverCrossAttentionBlock, PerceiverCrossAttentionConfig; "
            "b = PerceiverCrossAttentionBlock("
            "PerceiverCrossAttentionConfig(query_dim=16, context_dim=12, num_heads=4, "
            "dropout_rate=0.5), rngs=nnx.Rngs(0)); "
            "q = jax.random.normal(jax.random.key(0), (2, 4, 16)); "
            "c = jax.random.normal(jax.random.key(1), (2, 6, 12)); "
            "b.eval(); "
            "y1 = nnx.jit(lambda m, q, c: m(q, c, rngs=nnx.Rngs(dropout=1)))(b, q, c); "
            "y2 = nnx.jit(lambda m, q, c: m(q, c, rngs=nnx.Rngs(dropout=2)))(b, q, c); "
            "np.testing.assert_array_equal(np.asarray(y1), np.asarray(y2))"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, f"NNX_GRAPH_MODE=false failed: {result.stderr}"

    def test_rejects_mismatched_out_features_with_residual_query(self) -> None:
        with pytest.raises(ValueError, match="residual_query=True"):
            PerceiverCrossAttentionConfig(
                query_dim=8, context_dim=16, num_heads=4, out_features=16, residual_query=True
            )


class TestPerceiverResampler:
    """PerceiverResampler maps variable-length context to fixed latent count."""

    def test_variable_context_lengths_and_mask(self) -> None:
        resampler = PerceiverResampler(
            PerceiverResamplerConfig(
                latent_dim=16,
                context_dim=12,
                depth=2,
                num_heads=4,
            ),
            rngs=nnx.Rngs(0),
        )
        latents = jax.random.normal(jax.random.key(0), (2, 8, 16))
        ctx_short = jax.random.normal(jax.random.key(1), (2, 10, 12))
        ctx_long = jax.random.normal(jax.random.key(2), (2, 37, 12))

        out_short = resampler(latents, ctx_short)
        out_long = resampler(latents, ctx_long)
        assert out_short.shape == (2, 8, 16)
        assert out_long.shape == (2, 8, 16)

        # Masking out appended padding tokens matches float64 unpadded reference.
        padded_ctx = jnp.concatenate([ctx_short, jnp.full((2, 5, 12), 1e3)], axis=1)
        mask = jnp.concatenate([jnp.ones((2, 10), dtype=bool), jnp.zeros((2, 5), dtype=bool)], 1)
        out_masked = resampler(latents, padded_ctx, context_mask=mask)

        graphdef, state = nnx.split(resampler)
        with jax.enable_x64(True):
            state64 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), state)
            ref_mod = nnx.merge(graphdef, state64)
            lat64 = jnp.asarray(latents, dtype=jnp.float64)
            ctx64 = jnp.asarray(ctx_short, dtype=jnp.float64)
            ref64 = ref_mod(lat64, ctx64)
            kappa = _jacobian_condition_number(lambda inp: ref_mod(lat64, inp), ctx64)

        assert_forward_error(
            out_masked,
            np.asarray(ref64, dtype=np.float64),
            condition=kappa,
            what="PerceiverResampler masked padding vs float64 unpadded",
        )

    @pytest.mark.parametrize("context_dim", [16, 12])
    def test_attend_to_latents_flamingo_mode(self, context_dim: int) -> None:
        resampler = PerceiverResampler(
            PerceiverResamplerConfig(
                latent_dim=16,
                context_dim=context_dim,
                depth=2,
                num_heads=4,
                attend_to_latents=True,
            ),
            rngs=nnx.Rngs(5),
        )
        latents = jax.random.normal(jax.random.key(0), (2, 6, 16))
        ctx = jax.random.normal(jax.random.key(1), (2, 10, context_dim))
        mask = jnp.concatenate([jnp.ones((2, 7), dtype=bool), jnp.zeros((2, 3), dtype=bool)], 1)
        out = resampler(latents, ctx, context_mask=mask)
        assert out.shape == (2, 6, 16)
        assert bool(jnp.all(jnp.isfinite(out)))


class TestPerceiver:
    """Full Perceiver IO encoder-processor-decoder with NNX transform compatibility."""

    def test_encode_only_and_high_dim_output_without_query_bottleneck(self) -> None:
        cfg = PerceiverConfig(
            input_dim=12,
            latent_dim=16,
            num_latents=6,
            num_heads=4,
            encoder_depth=1,
            processor_depth=2,
            query_dim=2,  # Low-dim coordinate query
            output_dim=12,  # High-dim output > query_dim
            decoder_residual_query=False,
        )
        model = Perceiver(cfg, rngs=nnx.Rngs(7))
        assert model.output_proj is not None
        # Decoder projects at latent_dim (16), not narrowed to query_dim (2).
        assert model.output_proj.in_features == 16

        inputs = jax.random.normal(jax.random.key(0), (2, 25, 12))
        queries = jax.random.normal(jax.random.key(1), (2, 9, 2))

        latents = model(inputs)
        assert latents.shape == (2, 6, 16)

        decoded = model(inputs, queries=queries)
        assert decoded.shape == (2, 9, 12)
        assert bool(jnp.all(jnp.isfinite(decoded)))

    def test_nnx_jit_grad_and_split_merge_with_float64_reference(self) -> None:
        cfg = PerceiverConfig(
            input_dim=8,
            latent_dim=16,
            num_latents=4,
            num_heads=4,
            encoder_depth=1,
            processor_depth=1,
            query_dim=8,
            output_dim=4,
        )
        model = Perceiver(cfg, rngs=nnx.Rngs(11))
        inputs = jax.random.normal(jax.random.key(3), (2, 12, 8))
        queries = jax.random.normal(jax.random.key(4), (2, 5, 8))

        @nnx.jit
        def run(m: Perceiver, x: jax.Array, q: jax.Array) -> jax.Array:
            return m(x, queries=q)

        jitted = run(model, inputs, queries)

        graphdef, state = nnx.split(model)
        with jax.enable_x64(True):
            state64 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), state)
            model64 = nnx.merge(graphdef, state64)
            x64 = jnp.asarray(inputs, dtype=jnp.float64)
            q64 = jnp.asarray(queries, dtype=jnp.float64)
            ref64 = model64(x64, queries=q64)
            kappa = _jacobian_condition_number(lambda inp: model64(inp, queries=q64), x64)

        assert_forward_error(
            jitted,
            np.asarray(ref64, dtype=np.float64),
            condition=kappa,
            what="Perceiver float32 jit vs float64 reference",
        )

        grads = nnx.grad(lambda m: jnp.mean(m(inputs, queries=queries) ** 2))(model)
        leaves = jax.tree.leaves(grads)
        assert len(leaves) > 0
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)

        restored = nnx.merge(graphdef, state)
        assert_forward_error(
            restored(inputs, queries=queries),
            np.asarray(ref64, dtype=np.float64),
            condition=kappa,
            what="Perceiver split/merge vs float64 reference",
        )
