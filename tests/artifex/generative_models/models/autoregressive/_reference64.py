"""Shared float64 reference helpers for autoregressive model tests."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.models.autoregressive import TransformerAutoregressiveModel


def copy_state_as_float64(src: nnx.Module, dst: nnx.Module) -> None:
    """Copy non-cache leaves of ``src`` into ``dst``, casting floating-point leaves to float64."""
    state = nnx.state(src, nnx.Not(nnx.Cache))
    nnx.update(
        dst,
        jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.float64)
                if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
                else leaf
            ),
            state,
        ),
    )


def transformer_logits_from_embeddings(
    model: TransformerAutoregressiveModel, embeddings: jax.Array
) -> jax.Array:
    """Run the transformer stack from pre-lookup embeddings for condition-number estimation."""
    hidden = embeddings
    if model.pos_encoding is not None:
        hidden = model.pos_encoding(hidden)
    seq_len = hidden.shape[1]
    causal = nnx.make_causal_mask(jnp.ones((1, seq_len), dtype=jnp.bool_), dtype=jnp.bool_)
    for layer in model.transformer_layers:
        hidden = layer(hidden, mask=causal)
    return model.output_projection(model.layer_norm(hidden))


def transformer_ref64_and_cond(
    model: TransformerAutoregressiveModel,
    tokens: jax.Array,
    *,
    batch_size: int | None = 256,
) -> tuple[np.ndarray, float]:
    """Compute float64 logits from ``model64(tokens)`` and its Gohberg-Koltracht condition number.

    ``ref64`` comes directly from ``TransformerAutoregressiveModel.__call__``. The continuous
    from-embeddings helper is used only to differentiate with respect to embeddings inside
    ``mixed_condition_number``, and is verified against ``ref64`` at float64 roundoff so any
    drift between the helper and ``__call__`` fails immediately.
    """
    with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
        model64 = TransformerAutoregressiveModel(model.config, rngs=nnx.Rngs(0))
        model64.eval()
        copy_state_as_float64(model, model64)
        ref64 = model64(tokens)["logits"]
        emb64 = model64.token_embedding(tokens)
        from_emb64 = transformer_logits_from_embeddings(model64, emb64)
        cond = float(
            mixed_condition_number(
                lambda emb: transformer_logits_from_embeddings(model64, emb),
                emb64,
                batch_size=batch_size,
            )
        )
        assert_forward_error(
            from_emb64,
            ref64,
            condition=cond,
            what="transformer from-embeddings helper vs model64.__call__",
        )
        return np.asarray(ref64, dtype=np.float64), cond
