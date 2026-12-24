"""Tests for dtype-safe mask floors across causal, NLP, CLIP, and flow trainer (#162)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import TextEmbeddingConfig
from artifex.generative_models.core.layers.causal import (
    apply_causal_mask,
    create_attention_mask,
)
from artifex.generative_models.extensions.nlp.embeddings import TextEmbeddings
from artifex.generative_models.models.diffusion.clip_text_encoder import CLIPTextEncoder
from artifex.generative_models.training.trainers.flow_trainer import (
    FlowTrainer,
    FlowTrainingConfig,
)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_masked_attention_stays_finite_in_float16_on_all_masked_row(dtype: jnp.dtype) -> None:
    """Default mask floors use jnp.finfo(dtype).min with zero -inf overflow across dtypes."""
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        mask = create_attention_mask(4, 4, causal=True, dtype=dtype)
        assert mask.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(mask)))
        assert float(mask[0, 1]) == float(jnp.finfo(dtype).min)

        logits = jnp.ones((2, 4, 4), dtype=dtype)
        masked_logits = jax.jit(apply_causal_mask)(logits)
        assert masked_logits.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(masked_logits)))
        probs = jax.nn.softmax(masked_logits, axis=-1)
        assert bool(jnp.all(jnp.isfinite(probs)))
        assert float(jnp.max(jnp.abs(probs[:, 0, 1:]))) == 0.0

        # Grad and vmap compose cleanly under strict promotion and debug_nans.
        grad_fn = jax.jit(
            jax.vmap(jax.grad(lambda x: jnp.sum(jax.nn.softmax(apply_causal_mask(x), axis=-1))))
        )
        grads = grad_fn(logits)
        assert bool(jnp.all(jnp.isfinite(grads)))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_nlp_max_pooling_stays_finite_in_low_precision_and_all_masked_row(dtype: jnp.dtype) -> None:
    """TextEmbeddingsExtension max pooling uses jnp.finfo(dtype).min without -inf overflow."""
    config = TextEmbeddingConfig(
        name="test_emb",
        vocab_size=32,
        embedding_dim=8,
        max_sequence_length=4,
    )
    ext = TextEmbeddings(config, rngs=nnx.Rngs(0))
    tokens = jnp.array(
        [
            [[-1.0, 2.0, 0.5, -0.5, 1.0, 0.0, 3.0, -2.0]] * 4,
            [[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]] * 4,
        ],
        dtype=dtype,
    )
    # Row 0 has first 2 tokens active; Row 1 is completely masked out.
    attn_mask = jnp.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=dtype)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        pooled = jax.jit(
            lambda t, m: ext.extract_sentence_embedding(t, attention_mask=m, pooling_method="max")
        )(tokens, attn_mask)
        assert pooled.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(pooled)))
        assert bool(jnp.array_equal(pooled[0], tokens[0, 0]))
        assert bool(jnp.all(pooled[1] == jnp.asarray(jnp.finfo(dtype).min, dtype=dtype)))


def test_clip_text_encoder_attention_mask_keeps_real_tokens_and_ignores_padding() -> None:
    """CLIPTextEncoder passes boolean keep-masks so all-ones matches None and padding is ignored."""
    enc = CLIPTextEncoder(
        vocab_size=50,
        max_length=8,
        embedding_dim=16,
        num_layers=1,
        num_heads=2,
        rngs=nnx.Rngs(0),
    )
    enc.eval()
    ids = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32)
    ids_pad_changed = ids.at[0, 7].set(49)

    with jax.debug_nans(True), jax.debug_infs(True):
        out_none = jax.jit(lambda x: enc(x))(ids)
        out_all_ones = jax.jit(lambda x, m: enc(x, attention_mask=m))(
            ids, jnp.ones((1, 8), dtype=jnp.float32)
        )
        assert_forward_error(
            out_all_ones,
            out_none.astype(jnp.float64),
            condition=4.0,
            what="CLIPTextEncoder all-ones mask vs None",
        )

        mask = jnp.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.float32)
        o1 = jax.jit(lambda x, m: enc(x, attention_mask=m))(ids, mask)
        o2 = jax.jit(lambda x, m: enc(x, attention_mask=m))(ids_pad_changed, mask)
        assert bool(jnp.array_equal(o1[:, :7], o2[:, :7]))
        assert bool(jnp.array_equal(o1[:, 7:], jnp.zeros_like(o1[:, 7:])))

        # All-masked row remains finite under nnx.jit + nnx.grad.
        all_zero = jnp.zeros((1, 8), dtype=jnp.float32)
        loss, grads = nnx.value_and_grad(lambda m: jnp.sum(m(ids, attention_mask=all_zero) ** 2))(
            enc
        )
        assert bool(jnp.isfinite(loss))
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grads))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_flow_trainer_sinkhorn_coupling_stays_finite_in_low_precision(dtype: jnp.dtype) -> None:
    """FlowTrainer Sinkhorn OT categorical sampling uses jnp.finfo(dtype).min with no -inf."""
    trainer = FlowTrainer(FlowTrainingConfig(coupling="sinkhorn", sinkhorn_iters=10))
    x0 = jax.random.normal(jax.random.key(0), (4, 8), dtype=dtype)
    x1 = jax.random.normal(jax.random.key(1), (4, 8), dtype=dtype)
    loss_mask = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=dtype)

    with jax.debug_nans(True), jax.debug_infs(True):
        coupled = jax.jit(lambda a, b, k, m: trainer.couple_source_noise(a, b, k, loss_mask=m))(
            x0, x1, jax.random.key(2), loss_mask
        )
        assert coupled.shape == x0.shape
        assert coupled.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(coupled)))
