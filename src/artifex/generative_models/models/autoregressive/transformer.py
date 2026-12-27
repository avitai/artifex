"""Transformer-based autoregressive model for sequence generation."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from substrax.math import as_bool_mask

from artifex.generative_models.core.configuration import TransformerConfig
from artifex.generative_models.core.layers import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
    TransformerEncoderBlock,
)
from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention
from artifex.generative_models.core.layers.positional import rotary_dot_product_attention
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.tokens import decode_tokens_cached
from artifex.generative_models.models.autoregressive.base import AutoregressiveModel


# The encodings added to the embeddings. A rotary encoding acts inside the attention.
_ADDED_ENCODINGS = {
    "sinusoidal": SinusoidalPositionalEncoding,
    "learned": LearnedPositionalEncoding,
}


def _search_beams(
    model: nnx.Module,
    sequences: jax.Array,
    forward_arguments: dict[str, Any],
    *,
    start: int,
) -> tuple[jax.Array, jax.Array]:
    """Extend the beams from ``start`` to the end of the buffer; return them with their scores."""
    beam_size, length = sequences.shape

    def extend(
        beams: tuple[jax.Array, jax.Array], position: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        sequences, scores = beams
        logits = model(sequences, **forward_arguments)["logits"][:, position - 1]
        extended = (scores[:, None] + nnx.log_softmax(logits, axis=-1)).flatten()
        scores, best = jax.lax.top_k(extended, beam_size)
        beam, token = jnp.divmod(best, logits.shape[-1])
        return (sequences[beam].at[:, position].set(token), scores), None

    # The beams begin as copies of one prefix: only the first may be extended at first.
    scores = jnp.full(beam_size, -jnp.inf).at[0].set(0.0)
    return jax.lax.scan(extend, (sequences, scores), jnp.arange(start, length))[0]


def _decode_with_cache(  # noqa: PLR0913  # mirrors decode_tokens options for run_in_inference_mode
    model: TransformerAutoregressiveModel,
    sequences: jax.Array,
    key: jax.Array,
    *,
    start: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> jax.Array:
    """Prefill the prompt in one pass and decode ``sequences[:, start:]`` with KV caches."""
    batch, length = sequences.shape
    embed_dtype = model.token_embedding.embedding[...].dtype
    model.init_cache((batch, length, model.embed_dim), dtype=embed_dtype)
    graphdef, cache_state, static_state = nnx.split(model, nnx.Cache, ...)

    def _run_prefill(prompt: jax.Array) -> tuple[nnx.State, jax.Array]:
        prefill_model = nnx.merge(graphdef, cache_state, static_state)
        logits = prefill_model.prefill_cache(prompt)
        return nnx.state(prefill_model, nnx.Cache), logits

    def _run_step(
        cache: nnx.State, token_col: jax.Array, position: jax.Array
    ) -> tuple[nnx.State, jax.Array]:
        step_model = nnx.merge(graphdef, cache, static_state)
        logits = step_model.decode_step(token_col, position)
        return nnx.state(step_model, nnx.Cache), logits

    return decode_tokens_cached(
        _run_prefill,
        _run_step,
        sequences,
        start,
        key,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )


class TransformerAutoregressiveModel(AutoregressiveModel):
    """Transformer-based autoregressive model for sequence generation.

    Uses masked self-attention to maintain the autoregressive property
    while enabling parallel training and efficient representation learning.
    """

    def __init__(
        self,
        config: TransformerConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize transformer autoregressive model.

        Args:
            config: TransformerConfig with model configuration
            rngs: Random number generators

        Raises:
            TypeError: If config is not a TransformerConfig
        """
        if not isinstance(config, TransformerConfig):
            raise TypeError(f"config must be TransformerConfig, got {type(config).__name__}")

        super().__init__(
            vocab_size=config.vocab_size,
            sequence_length=config.sequence_length,
            rngs=rngs,
        )

        # Store config
        self.config = config

        # Extract values from config for convenience
        network = config.network
        self.embed_dim = network.embed_dim
        self.num_layers = config.num_layers
        self.num_heads = network.num_heads
        self.mlp_dim = int(network.embed_dim * network.mlp_ratio)
        self.dropout_rate = config.dropout_rate

        # Token embedding
        self.token_embedding = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=self.embed_dim,
            rngs=rngs,
        )

        encoding = _ADDED_ENCODINGS.get(network.positional_encoding)
        self.pos_encoding = encoding and encoding(
            dim=self.embed_dim, max_len=config.sequence_length, rngs=rngs
        )
        is_rotary = network.positional_encoding == "rotary"

        # Dropout
        if self.dropout_rate > 0:
            self.dropout = nnx.Dropout(rate=self.dropout_rate)

        # Transformer layers
        self.transformer_layers = cast(list[TransformerEncoderBlock], nnx.List([]))
        for _ in range(self.num_layers):
            layer = TransformerEncoderBlock(
                hidden_dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_ratio=network.mlp_ratio,
                dropout_rate=self.dropout_rate,
                attention_dropout_rate=network.attention_dropout_rate,
                use_bias=network.use_bias,
                activation=network.activation,
                layer_norm_epsilon=network.layer_norm_eps,
                attention_fn=(
                    rotary_dot_product_attention if is_rotary else flash_dot_product_attention
                ),
                rngs=rngs,
            )
            self.transformer_layers.append(layer)

        # Layer normalization before output
        self.layer_norm = nnx.LayerNorm(
            self.embed_dim, epsilon=network.layer_norm_eps, rngs=rngs, use_fast_variance=False
        )

        # Output projection to vocabulary
        self.output_projection = nnx.Linear(
            in_features=self.embed_dim,
            out_features=config.vocab_size,
            use_bias=network.use_bias,
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        mask: jax.Array | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass through transformer.

        Args:
            x: Input token indices [batch, seq_len]
            rngs: Random number generators
            mask: Boolean padding mask [batch, seq_len], True for a real token. No position
                attends to padding, except a padded position to itself
            **kwargs: Additional keyword arguments

        Returns:
            dictionary containing logits and intermediate representations
        """
        # Token embeddings
        embeddings = self.token_embedding(x)

        # Add positional encoding
        if self.pos_encoding is not None:
            embeddings = self.pos_encoding(embeddings, rngs=rngs)

        # Apply dropout
        if self.dropout_rate > 0:
            embeddings = self.dropout(embeddings, rngs=rngs)

        # Create boolean causal mask for current sequence length via flax.nnx
        seq_len = x.shape[1]
        attention_mask = nnx.make_causal_mask(
            jnp.ones((1, seq_len), dtype=jnp.bool_), dtype=jnp.bool_
        )
        if mask is not None:
            # Without its own token, a padded position at the start would have nothing to
            # attend to, and the softmax of an empty set spreads over every later token.
            valid = as_bool_mask(mask)
            key_mask = nnx.make_attention_mask(
                jnp.ones_like(valid), valid, pairwise_fn=jnp.logical_and, dtype=jnp.bool_
            )
            own_token = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]
            attention_mask = cast(
                jax.Array,
                nnx.combine_masks(attention_mask, key_mask | own_token, dtype=jnp.bool_),
            )

        # Pass through transformer layers
        hidden_states = embeddings
        for layer in self.transformer_layers:
            hidden_states = layer(
                hidden_states,
                mask=attention_mask,
                rngs=rngs,
            )

        # Layer normalization
        hidden_states = self.layer_norm(hidden_states)

        # Project to vocabulary
        logits = self.output_projection(hidden_states)

        return {
            "logits": logits,
            "hidden_states": hidden_states,
            "embeddings": embeddings,
        }

    def encode(self, x: jax.Array, *, rngs: nnx.Rngs | None = None, **kwargs) -> jax.Array:
        """Encode sequences to hidden representations.

        Args:
            x: Input token indices [batch, seq_len]
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Hidden representations [batch, seq_len, embed_dim]
        """
        outputs = self(x, rngs=rngs, **kwargs)
        return outputs["hidden_states"]

    def init_cache(self, input_shape: tuple[int, ...], dtype: DTypeLike = jnp.float32) -> None:
        """Allocate per-layer KV caches via ``flax.nnx.MultiHeadAttention.init_cache``.

        Args:
            input_shape: Full decoded sequence embedding shape ``[batch, max_length, embed_dim]``.
            dtype: Data type of the cached keys and values.
        """
        for layer in self.transformer_layers:
            layer.init_cache(input_shape, dtype=dtype)

    def prefill_cache(self, prompt: jax.Array) -> jax.Array:
        """Populate layer KV caches for ``prompt`` in one parallel causal pass.

        Writes keys (rotated before caching for rotary encoding) and values for positions
        ``[0, prompt_len)``, sets each layer's ``cache_index`` to ``prompt_len``, and projects
        only the final prompt position to vocabulary logits. For full sequence generation,
        :meth:`generate_with_cache` compiles prefill and autoregressive decoding as one
        program and is the fast path.

        Args:
            prompt: Prompt token ids of shape ``[batch, prompt_len]`` with ``prompt_len >= 1``.

        Returns:
            Next-token logits for the final prompt position, shape ``[batch, vocab_size]``.

        Raises:
            ValueError: If ``prompt`` is empty or exceeds the positional table or cache capacity.
        """
        prompt_len = prompt.shape[1]
        if prompt_len < 1:
            raise ValueError("prefill_cache requires at least one prompt token")
        embeddings = self.token_embedding(prompt)
        if self.pos_encoding is not None:
            embeddings = self.pos_encoding(embeddings)
        causal_mask = nnx.make_causal_mask(
            jnp.ones((1, prompt_len), dtype=jnp.bool_), dtype=jnp.bool_
        )
        is_rotary = self.config.network.positional_encoding == "rotary"
        hidden_states = embeddings
        for layer in self.transformer_layers:
            hidden_states = layer.prefill_cache(
                hidden_states,
                mask=causal_mask,
                rotary=is_rotary,
            )
        last_hidden = self.layer_norm(hidden_states[:, -1:, :])
        return self.output_projection(last_hidden)[:, 0, :]

    def decode_step(self, token: jax.Array, position: jax.Array) -> jax.Array:
        """Score a single token at ``position`` against the initialized layer KV caches.

        For full sequence generation, :meth:`generate_with_cache` compiles prefill and
        autoregressive decoding as one program and is the fast path.

        Args:
            token: Single-step token ids of shape ``[batch, 1]``.
            position: Scalar integer position index in ``[0, max_length)``.

        Returns:
            Next-token logits of shape ``[batch, vocab_size]``.
        """
        embeddings = self.token_embedding(token)
        if self.pos_encoding is not None:
            embeddings = self.pos_encoding(embeddings, position_offset=position)
        is_rotary = self.config.network.positional_encoding == "rotary"
        hidden_states = embeddings
        for layer in self.transformer_layers:
            hidden_states = layer.decode_step(
                hidden_states,
                position=position,
                rotary=is_rotary,
            )
        hidden_states = self.layer_norm(hidden_states)
        return self.output_projection(hidden_states)[:, 0, :]

    def generate(
        self,
        n_samples: int = 1,
        prompt: jax.Array | None = None,
        max_length: int | None = None,
        *,
        rngs: nnx.Rngs,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate sequences with optional prompt.

        Args:
            n_samples: Number of sequences to generate
            prompt: Optional prompt tokens [prompt_len] or [batch, prompt_len]; without one,
                each sequence begins with ``START_TOKEN``
            max_length: Maximum generation length
            rngs: Call-time random number generators
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Top-p (nucleus) sampling
            **kwargs: Additional keyword arguments

        Returns:
            Generated sequences [n_samples, max_length]
        """
        sequences, prompt_len = self._prepare_sequences(n_samples, prompt, max_length)
        return self._continue(
            sequences,
            prompt_len,
            rngs=rngs,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            **kwargs,
        )

    def generate_with_cache(
        self,
        n_samples: int = 1,
        prompt: jax.Array | None = None,
        max_length: int | None = None,
        *,
        rngs: nnx.Rngs,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate sequences using Flax NNX ``MultiHeadAttention`` KV caching.

        Allocates per-layer caches inside an inference-mode view, prefills the prompt in
        one parallel causal forward pass, and scans autoregressive decoding in ``O(L^2)``
        total work instead of re-evaluating full causal attention (``O(L^3)``) at every token.

        Args:
            n_samples: Number of sequences to generate.
            prompt: Optional prompt tokens ``[prompt_len]`` or ``[batch, prompt_len]``.
            max_length: Maximum generation length (defaults to ``self.sequence_length``).
            rngs: Call-time random number generators.
            temperature: Sampling temperature.
            top_k: Top-k sampling.
            top_p: Top-p (nucleus) sampling.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Generated sequences of shape ``[n_samples, max_length]``.

        Raises:
            ValueError: If ``max_length`` exceeds the positional encoding table length.
        """
        del kwargs
        key = self._get_rng_key(rngs, self.rng_collection)
        sequences, prompt_len = self._prepare_sequences(n_samples, prompt, max_length)
        if self.pos_encoding is not None and sequences.shape[1] > self.pos_encoding.max_len:
            raise ValueError(
                f"Sequence length {sequences.shape[1]} exceeds maximum length "
                f"{self.pos_encoding.max_len}"
            )
        return run_in_inference_mode(
            _decode_with_cache,
            self,
            sequences,
            key,
            start=prompt_len,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def compute_perplexity(
        self, sequences: jax.Array, *, rngs: nnx.Rngs | None = None, **kwargs
    ) -> jax.Array:
        """Compute perplexity of sequences.

        Args:
            sequences: Input sequences [batch, seq_len]
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Perplexity values [batch]
        """
        # Get model outputs
        outputs = self(sequences, rngs=rngs, **kwargs)
        logits = outputs["logits"]

        # Compute negative log likelihood
        batch_size, seq_len, vocab_size = logits.shape

        # Shift for autoregressive prediction
        shifted_targets = sequences[:, 1:]  # Remove first token
        shifted_logits = logits[:, :-1, :]  # Remove last prediction

        # Compute cross-entropy loss
        log_probs = nnx.log_softmax(shifted_logits, axis=-1)
        target_log_probs = jnp.take_along_axis(
            log_probs, jnp.expand_dims(shifted_targets, -1), axis=-1
        ).squeeze(-1)

        # Average negative log likelihood
        avg_nll = -jnp.mean(target_log_probs, axis=-1)

        # Perplexity is exp(average negative log likelihood)
        perplexity = jnp.exp(avg_nll)

        return perplexity

    def beam_search(
        self,
        prompt: jax.Array | None = None,
        beam_size: int = 4,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Generate sequences using beam search, with the model in inference mode.

        Args:
            prompt: Optional prompt tokens [prompt_len]
            beam_size: Size of the beam
            max_length: Maximum generation length
            **kwargs: Additional keyword arguments of the forward pass

        Returns:
            Tuple of (sequences, scores) for top beam_size sequences
        """
        if max_length is None:
            max_length = self.sequence_length

        if prompt is None:
            prompt = jnp.array([self.START_TOKEN])
        start_pos = len(prompt)
        sequences = jnp.zeros((beam_size, max_length), dtype=jnp.int32)
        sequences = sequences.at[:, :start_pos].set(prompt)
        return run_in_inference_mode(_search_beams, self, sequences, kwargs, start=start_pos)

    def get_attention_weights(
        self,
        x: jax.Array,
        layer_idx: int | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs,
    ) -> jax.Array:
        """Extract attention weights from a specific layer.

        Args:
            x: Input sequences [batch, seq_len]
            layer_idx: Index of layer to extract weights from (last layer if None)
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Attention weights [batch, num_heads, seq_len, seq_len]
        """
        raise NotImplementedError(
            "Attention-weight extraction is not implemented by the retained transformer surface."
        )
