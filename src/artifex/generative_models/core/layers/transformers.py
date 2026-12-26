"""Transformer encoder and decoder layers with flexible positional encodings.

Built on the Flax NNX API. Dropout is driven by whichever rng stream `nnx.Rngs`
resolves, and autoregressive decoding requires `init_cache(...)` to be called
once before the first `decode=True` pass.
"""

from collections.abc import Callable
from typing import cast, Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from substrax.math import as_bool_mask

from artifex.generative_models.core.layers._utils import get_activation_function
from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention

# Import positional encodings
from artifex.generative_models.core.layers.positional import (
    LearnedPositionalEncoding,
    rotate_heads,
    SinusoidalPositionalEncoding,
)


PositionalEncodingModule = SinusoidalPositionalEncoding | LearnedPositionalEncoding | nnx.RoPE


def _build_positional_encoding(
    pos_encoding_type: Literal["sinusoidal", "learned", "rotary", "none"],
    *,
    shape_params: tuple[int, int, int],
    dropout_rate: float,
    rngs: nnx.Rngs,
) -> PositionalEncodingModule | None:
    """Create the configured positional encoding module, or ``None`` for ``'none'``.

    Args:
        pos_encoding_type: One of ``'sinusoidal'``, ``'learned'``, ``'rotary'``, ``'none'``.
        shape_params: Tuple ``(hidden_dim, max_len, pos_encoding_base)``.
        dropout_rate: Dropout probability for positional encodings.
        rngs: Random number generators.

    Returns:
        Configured positional encoding module, or ``None`` when disabled.

    Raises:
        ValueError: If ``pos_encoding_type`` is unsupported or rotary ``hidden_dim`` is odd.
    """
    hidden_dim, max_len, pos_encoding_base = shape_params
    if pos_encoding_type == "none":
        return None
    if pos_encoding_type == "sinusoidal":
        return SinusoidalPositionalEncoding(
            dim=hidden_dim,
            max_len=max_len,
            dropout_rate=dropout_rate,
            rngs=rngs,
        )
    if pos_encoding_type == "learned":
        return LearnedPositionalEncoding(
            dim=hidden_dim,
            max_len=max_len,
            dropout_rate=dropout_rate,
            rngs=rngs,
        )
    if pos_encoding_type == "rotary":
        if hidden_dim % 2 != 0:
            raise ValueError(f"Hidden dimension must be even for rotary encoding, got {hidden_dim}")
        return nnx.RoPE(
            theta=float(pos_encoding_base),
            embedding_size=hidden_dim,
            max_seq_len=max_len,
        )
    raise ValueError(f"Unsupported positional encoding type: {pos_encoding_type}")


def _apply_positional_encoding(
    pos_encoding: PositionalEncodingModule,
    x: jax.Array,
    *,
    max_len: int,
    pos_dropout: nnx.Dropout | None,
    rngs: nnx.Rngs | None,
) -> jax.Array:
    """Apply either an artifex positional encoding module or Flax ``nnx.RoPE``."""
    if isinstance(pos_encoding, nnx.RoPE):
        seq_len = x.shape[1]
        if seq_len > max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum length {max_len}")
        x = pos_encoding(x)
        if pos_dropout is not None:
            x = pos_dropout(x, rngs=rngs)
        return x
    return pos_encoding(x, rngs=rngs)


class FeedForwardNetwork(nnx.Module):
    """Feed-forward network (MLP) for transformer blocks.

    This implements the standard two-layer MLP used in transformer architectures.

    Attributes:
        in_features: Input dimension
        hidden_features: Hidden dimension
        out_features: Output dimension
        dropout_rate: Dropout probability
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        dropout_rate: float = 0.0,
        use_bias: bool = True,
        kernel_init: Callable = nnx.initializers.xavier_uniform(),
        bias_init: Callable = nnx.initializers.zeros,
        activation: str = "gelu",
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the feed-forward network.

        Args:
            in_features: Input dimension.
            hidden_features: Hidden dimension. If None, defaults to 4*in_features.
            out_features: Output dimension. If None, defaults to in_features.
            dropout_rate: Dropout probability.
            use_bias: Whether to use bias in linear projections.
            kernel_init: Kernel initialization function.
            bias_init: Bias initialization function.
            activation: Name of the activation function.
            rngs: Random number generators.
        """
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features or in_features * 4
        self.out_features = out_features or in_features
        self.dropout_rate = dropout_rate
        self.activation_fn = get_activation_function(activation)

        # Initialize layers
        self.fc1 = nnx.Linear(
            in_features=in_features,
            out_features=self.hidden_features,
            use_bias=use_bias,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )

        self.fc2 = nnx.Linear(
            in_features=self.hidden_features,
            out_features=self.out_features,
            use_bias=use_bias,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )

        # A requested dropout rate is the only condition for building the layer. It holds
        # no key: a training call passes its dropout keys as ``rngs``.
        if dropout_rate > 0:
            self.dropout = nnx.Dropout(rate=dropout_rate)
        else:
            self.dropout: nnx.Dropout | None = None

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply feed-forward network to input.

        Args:
            x: Input tensor of shape [batch, ..., in_features].
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Output tensor of shape [batch, ..., out_features].
        """
        # First layer with activation
        x = self.fc1(x)
        x = self.activation_fn(x)

        # Apply dropout after first layer if needed
        if self.dropout is not None:
            x = self.dropout(x, rngs=rngs)

        # Second layer
        x = self.fc2(x)

        # Apply dropout after second layer if needed
        if self.dropout is not None:
            x = self.dropout(x, rngs=rngs)

        return x


def attention_dropout_rngs(
    attention: nnx.MultiHeadAttention, rngs: nnx.Rngs | None
) -> nnx.Rngs | None:
    """Return the dropout keys of an attention call, or None for an attention without dropout.

    ``nnx.MultiHeadAttention`` reads the ``dropout`` stream of the keys it is given at every
    rate, while ``nnx.Dropout`` reads it only to drop.

    Args:
        attention: The attention layer.
        rngs: The keys of the block's call.

    Returns:
        The keys to pass to the attention.
    """
    return rngs if attention.dropout_rate > 0 else None


def _prepare_boolean_attention_mask(
    mask: jax.Array,
    *,
    is_decoder: bool = False,
) -> jax.Array:
    """Normalize a 2D, 3D, or 4D attention mask into a boolean ``[batch, heads_or_1, q, k]`` mask.

    Uses ``flax.nnx.make_attention_mask``, ``flax.nnx.make_causal_mask``, and
    ``flax.nnx.combine_masks`` with ``dtype=jnp.bool_`` so masking floors are applied once
    inside attention without additive ``finfo.min + finfo.min`` overflow and without
    materializing redundant per-head copies.

    Args:
        mask: Input mask of shape ``[batch, length]``, ``[batch, q_len, k_len]``, or
            ``[batch, heads_or_1, q_len, k_len]``.
        is_decoder: When ``True`` and ``mask`` is 2D, combine key padding with a causal mask.

    Returns:
        Boolean attention mask broadcastable to ``[batch, num_heads, q_len, k_len]``.

    Raises:
        ValueError: If ``mask.ndim`` is not 2, 3, or 4.
    """
    valid = as_bool_mask(mask)
    if valid.ndim == 2:
        if is_decoder:
            causal_mask = nnx.make_causal_mask(valid, dtype=jnp.bool_)
            key_mask = nnx.make_attention_mask(
                jnp.ones_like(valid), valid, pairwise_fn=jnp.logical_and, dtype=jnp.bool_
            )
            return cast(jax.Array, nnx.combine_masks(causal_mask, key_mask, dtype=jnp.bool_))
        return nnx.make_attention_mask(valid, valid, pairwise_fn=jnp.logical_and, dtype=jnp.bool_)
    if valid.ndim == 3:
        return valid[:, None, :, :]
    if valid.ndim == 4:
        return valid
    raise ValueError(f"mask must have rank 2, 3, or 4, got shape {valid.shape}")


def _project_qkv(
    attn: nnx.MultiHeadAttention, x: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project self-attention query, key, and value heads (with optional QK norm)."""
    query = attn.query(x)
    key = attn.key(x)
    value = attn.value(x)
    if attn.normalize_qk:
        if attn.query_ln is None or attn.key_ln is None:
            raise RuntimeError("normalize_qk=True requires initialized query_ln and key_ln")
        query = attn.query_ln(query)
        key = attn.key_ln(key)
    return query, key, value


class TransformerEncoderBlock(nnx.Module):
    """Transformer encoder block.

    This implements a single layer of the transformer encoder with self-attention.

    Attributes:
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to hidden_dim
        dropout_rate: Dropout probability
        attention_dropout_rate: Dropout probability for attention
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        kernel_init: Callable = nnx.initializers.xavier_uniform(),
        bias_init: Callable = nnx.initializers.zeros,
        use_bias: bool = True,
        normalize_qk: bool = False,
        broadcast_dropout: bool = True,
        activation: str = "gelu",
        layer_norm_epsilon: float = 1e-6,
        attention_fn: Callable[..., jax.Array] = flash_dot_product_attention,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the transformer encoder block.

        Args:
            hidden_dim: Hidden dimension.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of MLP hidden dimension to hidden_dim.
            dropout_rate: Dropout probability.
            attention_dropout_rate: Dropout probability for attention.
            kernel_init: Kernel initialization function.
            bias_init: Bias initialization function.
            use_bias: Whether to use bias in linear projections.
            normalize_qk: Whether to apply QK normalization (improves training stability).
            broadcast_dropout: Whether to use broadcasted dropout along batch dims.
            activation: Name of the activation function of the feed-forward network.
            layer_norm_epsilon: Added to the variance in layer normalization.
            attention_fn: Computes the attention from queries, keys and values.
            rngs: Random number generators.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate

        # Self-attention layer
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_dim,
            qkv_features=hidden_dim,
            out_features=hidden_dim,
            broadcast_dropout=broadcast_dropout,
            dropout_rate=attention_dropout_rate,
            kernel_init=kernel_init,
            bias_init=bias_init,
            use_bias=use_bias,
            decode=False,  # For encoder, decode is always False
            normalize_qk=normalize_qk,
            attention_fn=attention_fn,
            keep_rngs=False,
            # A fresh block trains, as nnx.Dropout does; .eval() and nnx.view switch it.
            deterministic=False,
            rngs=rngs,
        )

        # Feed-forward network
        self.mlp = FeedForwardNetwork(
            in_features=hidden_dim,
            hidden_features=int(hidden_dim * mlp_ratio),
            out_features=hidden_dim,
            dropout_rate=dropout_rate,
            use_bias=use_bias,
            kernel_init=kernel_init,
            bias_init=bias_init,
            activation=activation,
            rngs=rngs,
        )

        # Layer normalization
        self.norm1 = nnx.LayerNorm(
            hidden_dim, epsilon=layer_norm_epsilon, use_fast_variance=False, rngs=rngs
        )
        self.norm2 = nnx.LayerNorm(
            hidden_dim, epsilon=layer_norm_epsilon, use_fast_variance=False, rngs=rngs
        )

        # See FeedForwardNetwork: the requested rate alone decides whether dropout exists.
        if dropout_rate > 0:
            self.dropout = nnx.Dropout(rate=dropout_rate)
        else:
            self.dropout: nnx.Dropout | None = None

    def init_cache(self, input_shape: tuple[int, ...], dtype: DTypeLike = jnp.float32) -> None:
        """Allocate the self-attention KV cache used by incremental decoding.

        Args:
            input_shape: Shape of the complete decoded sequence,
                ``[batch, max_length, hidden_dim]``.
            dtype: Data type of the cached keys and values.
        """
        self.attention.init_cache(input_shape, dtype=dtype)

    def _require_initialized_cache(
        self,
    ) -> tuple[nnx.Cache[jax.Array], nnx.Cache[jax.Array], nnx.Cache[jax.Array]]:
        """Return ``(cached_key, cached_value, cache_index)`` or raise if uninitialized."""
        attn = self.attention
        if attn.cached_key is None or attn.cached_value is None or attn.cache_index is None:
            raise ValueError("Autoregressive cache not initialized, call init_cache first.")
        return attn.cached_key, attn.cached_value, attn.cache_index

    def _finish_block(self, residual: jax.Array, attn_out: jax.Array) -> jax.Array:
        """Apply attention output projection, residual addition, and pre-norm MLP block."""
        x = residual + self.attention.out(attn_out)
        return x + self.mlp(self.norm2(x))

    def prefill_cache(
        self,
        x: jax.Array,
        *,
        mask: jax.Array | None = None,
        rotary: bool = False,
    ) -> jax.Array:
        """Populate the KV cache for positions ``[0, P)`` in one parallel causal pass.

        Follows the pre-cache RoPE layout used by MaxText (``inference/kvcache.py``) and
        Hugging Face Transformers (``cache_utils.py``): rotary keys are rotated before writing
        to ``cached_key`` so subsequent decode steps never re-rotate the cache.

        Args:
            x: Prompt hidden states of shape ``[batch, prompt_len, hidden_dim]``.
            mask: Optional causal attention mask for the prompt.
            rotary: Whether to apply RoPE to queries and keys before caching keys.

        Returns:
            Block output of shape ``[batch, prompt_len, hidden_dim]``.

        Raises:
            ValueError: If the KV cache is uninitialized or ``prompt_len`` exceeds cache capacity.
        """
        cached_key, cached_value, cache_index = self._require_initialized_cache()
        *batch_dims, max_length, _num_kv_heads, _head_dim = cached_key.shape
        prompt_len = x.shape[-2]
        if prompt_len > max_length:
            raise ValueError(
                f"Prompt length {prompt_len} exceeds cache maximum length {max_length}"
            )
        prepared_mask = (
            _prepare_boolean_attention_mask(mask, is_decoder=False) if mask is not None else None
        )
        query, key, value = _project_qkv(self.attention, self.norm1(x))
        if rotary:
            query = rotate_heads(query)
            key = rotate_heads(key)
            attn_fn = flash_dot_product_attention
        else:
            attn_fn = self.attention.attention_fn
        zero = jnp.asarray(0, dtype=jnp.int32)
        indices = (zero,) * len(batch_dims) + (zero, zero, zero)
        cached_key[...] = jax.lax.dynamic_update_slice(cached_key[...], key, indices)
        cached_value[...] = jax.lax.dynamic_update_slice(cached_value[...], value, indices)
        cache_index[...] = jnp.asarray(prompt_len, dtype=cache_index[...].dtype)
        attn_out = attn_fn(
            query,
            key,
            value,
            mask=prepared_mask,
            deterministic=True,
            dtype=self.attention.dtype,
            precision=self.attention.precision,
        )
        return self._finish_block(x, attn_out)

    def decode_step(
        self,
        x: jax.Array,
        *,
        position: jax.Array,
        rotary: bool = False,
    ) -> jax.Array:
        """Advance the KV cache by one token at ``position`` in deterministic inference mode.

        For rotary attention, rotates only the single incoming query and key at ``position``
        before writing the rotated key to ``cached_key`` and attending against the cached keys.
        For non-rotary attention, delegates directly to ``MultiHeadAttention(..., decode=True)``.

        Args:
            x: Single-step hidden states of shape ``[batch, 1, hidden_dim]``.
            position: Scalar integer position index in ``[0, max_length)``.
            rotary: Whether rotary positional encoding is active.

        Returns:
            Block output of shape ``[batch, 1, hidden_dim]``.

        Raises:
            ValueError: If the KV cache is uninitialized or ``x`` does not have length 1.
        """
        if not rotary:
            return self(x, decode=True)
        cached_key, cached_value, cache_index = self._require_initialized_cache()
        *batch_dims, max_length, num_kv_heads, head_dim = cached_key.shape
        query, key, value = _project_qkv(self.attention, self.norm1(x))
        expected_shape = (*batch_dims, 1, num_kv_heads, head_dim)
        if key.shape != expected_shape:
            raise ValueError(
                f"Autoregressive cache shape error, expected key shape {expected_shape} "
                f"instead got {key.shape}."
            )
        input_positions = jnp.broadcast_to(position, (*batch_dims, 1))
        query = rotate_heads(query, input_positions)
        key = rotate_heads(key, input_positions)
        cur_index = cache_index[...]
        zero = jnp.asarray(0, dtype=cur_index.dtype)
        indices = (zero,) * len(batch_dims) + (cur_index, zero, zero)
        updated_key = jax.lax.dynamic_update_slice(cached_key[...], key, indices)
        updated_value = jax.lax.dynamic_update_slice(cached_value[...], value, indices)
        cached_key[...] = updated_key
        cached_value[...] = updated_value
        cache_index[...] = cur_index + jnp.asarray(1, dtype=cur_index.dtype)
        cache_mask = jnp.broadcast_to(
            jnp.arange(max_length) <= cur_index,
            (*batch_dims, 1, 1, max_length),
        )
        attn_out = flash_dot_product_attention(
            query,
            updated_key,
            updated_value,
            mask=cache_mask,
            deterministic=True,
            dtype=self.attention.dtype,
            precision=self.attention.precision,
        )
        return self._finish_block(x, attn_out)

    def __call__(
        self,
        x: jax.Array,
        mask: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        decode: bool = False,
    ) -> jax.Array:
        """Apply transformer encoder block to input.

        Args:
            x: Input tensor of shape [batch, length, hidden_dim].
            mask: Attention mask.
            rngs: Random number generators.
            decode: Whether to use the incremental KV cache allocated by ``init_cache``.

        Returns:
            Output tensor of shape [batch, length, hidden_dim].
        """
        # Process mask if provided
        if mask is not None:
            mask = _prepare_boolean_attention_mask(mask, is_decoder=False)

        # Self-attention with pre-normalization
        residual = x
        x = self.norm1(x)
        x = self.attention(
            inputs_q=x,  # Explicit parameter name
            mask=mask,
            rngs=attention_dropout_rngs(self.attention, rngs),
            decode=decode,
        )

        # Apply dropout if needed
        if self.dropout is not None:
            x = self.dropout(x, rngs=rngs)

        # Add residual connection
        x = residual + x

        # Feed-forward network with pre-normalization
        residual = x
        x = self.norm2(x)
        x = self.mlp(x, rngs=rngs)

        # Add residual connection
        x = residual + x

        return x


class TransformerDecoderBlock(nnx.Module):
    """Transformer decoder block.

    This implements a single layer of the transformer decoder with self-attention
    and cross-attention.

    Attributes:
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to hidden_dim
        dropout_rate: Dropout probability
        attention_dropout_rate: Dropout probability for attention
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        kernel_init: Callable = nnx.initializers.xavier_uniform(),
        bias_init: Callable = nnx.initializers.zeros,
        use_bias: bool = True,
        normalize_qk: bool = False,
        broadcast_dropout: bool = True,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the transformer decoder block.

        Args:
            hidden_dim: Hidden dimension.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of MLP hidden dimension to hidden_dim.
            dropout_rate: Dropout probability.
            attention_dropout_rate: Dropout probability for attention.
            kernel_init: Kernel initialization function.
            bias_init: Bias initialization function.
            use_bias: Whether to use bias in linear projections.
            normalize_qk: Whether to apply QK normalization (improves training stability).
            broadcast_dropout: Whether to use broadcasted dropout along batch dims.
            rngs: Random number generators.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate

        # Self-attention layer
        self.self_attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_dim,
            qkv_features=hidden_dim,
            out_features=hidden_dim,
            broadcast_dropout=broadcast_dropout,
            dropout_rate=attention_dropout_rate,
            kernel_init=kernel_init,
            bias_init=bias_init,
            use_bias=use_bias,
            decode=True,  # For decoder, decode can be True
            normalize_qk=normalize_qk,
            attention_fn=flash_dot_product_attention,
            keep_rngs=False,
            # A fresh block trains, as nnx.Dropout does; .eval() and nnx.view switch it.
            deterministic=False,
            rngs=rngs,
        )

        # Cross-attention layer
        self.cross_attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_dim,
            qkv_features=hidden_dim,
            out_features=hidden_dim,
            broadcast_dropout=broadcast_dropout,
            dropout_rate=attention_dropout_rate,
            kernel_init=kernel_init,
            bias_init=bias_init,
            use_bias=use_bias,
            decode=False,  # Cross-attention doesn't use autoregressive cache
            normalize_qk=normalize_qk,
            attention_fn=flash_dot_product_attention,
            keep_rngs=False,
            # A fresh block trains, as nnx.Dropout does; .eval() and nnx.view switch it.
            deterministic=False,
            rngs=rngs,
        )

        # Feed-forward network
        self.mlp = FeedForwardNetwork(
            in_features=hidden_dim,
            hidden_features=int(hidden_dim * mlp_ratio),
            out_features=hidden_dim,
            dropout_rate=dropout_rate,
            use_bias=use_bias,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )

        # Layer normalization
        self.norm1 = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)
        self.norm2 = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)
        self.norm3 = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)

        # See FeedForwardNetwork: the requested rate alone decides whether dropout exists.
        if dropout_rate > 0:
            self.dropout = nnx.Dropout(rate=dropout_rate)
        else:
            self.dropout: nnx.Dropout | None = None

    def init_cache(self, input_shape: tuple[int, ...], dtype: DTypeLike = jnp.float32) -> None:
        """Allocate the self-attention cache used by autoregressive decoding.

        Follows the `nnx.MultiHeadAttention` contract: call this once, with the
        full shape the decoded sequence will reach, before any `decode=True`
        forward pass. Calling it again discards previously decoded positions.

        Args:
            input_shape: Shape of the complete decoded sequence,
                [batch, max_length, hidden_dim].
            dtype: Data type of the cached keys and values.
        """
        self.self_attention.init_cache(input_shape, dtype=dtype)

    def __call__(
        self,
        x: jax.Array,
        encoder_output: jax.Array,
        self_attention_mask: jax.Array | None = None,
        cross_attention_mask: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        decode: bool = False,
    ) -> jax.Array:
        """Apply transformer decoder block to input.

        Args:
            x: Input tensor of shape [batch, length, hidden_dim].
            encoder_output: Encoder output of shape [batch, enc_length, hidden_dim].
            self_attention_mask: Mask for self-attention.
            cross_attention_mask: Mask for cross-attention.
            rngs: Random number generators.
            decode: Whether to use autoregressive decoding.

        Returns:
            Output tensor of shape [batch, length, hidden_dim].
        """
        # Process masks if provided
        if self_attention_mask is not None:
            self_attention_mask = _prepare_boolean_attention_mask(
                self_attention_mask, is_decoder=True
            )

        if cross_attention_mask is not None:
            cross_attention_mask = _prepare_boolean_attention_mask(
                cross_attention_mask, is_decoder=False
            )

        # Self-attention with pre-normalization
        residual = x
        x = self.norm1(x)
        x = self.self_attention(
            inputs_q=x,  # Explicit parameter name for self-attention
            mask=self_attention_mask,
            rngs=attention_dropout_rngs(self.self_attention, rngs),
            decode=decode,
        )

        # Apply dropout if needed
        if self.dropout is not None:
            x = self.dropout(x, rngs=rngs)

        # Add residual connection
        x = residual + x

        # Cross-attention with pre-normalization
        residual = x
        x = self.norm2(x)
        x = self.cross_attention(
            inputs_q=x,  # query from decoder
            inputs_k=encoder_output,  # key from encoder
            inputs_v=encoder_output,  # value from encoder
            mask=cross_attention_mask,
            rngs=attention_dropout_rngs(self.cross_attention, rngs),
        )

        # Apply dropout if needed
        if self.dropout is not None:
            x = self.dropout(x, rngs=rngs)

        # Add residual connection
        x = residual + x

        # Feed-forward network with pre-normalization
        residual = x
        x = self.norm3(x)
        x = self.mlp(x, rngs=rngs)

        # Add residual connection
        x = residual + x

        return x


class TransformerEncoder(nnx.Module):
    """Transformer encoder.

    This implements a stack of transformer encoder blocks with positional encoding.

    Attributes:
        num_layers: Number of encoder layers
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to hidden_dim
        dropout_rate: Dropout probability
        attention_dropout_rate: Dropout probability for attention
    """

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        kernel_init: Callable = nnx.initializers.xavier_uniform(),
        bias_init: Callable = nnx.initializers.zeros,
        use_bias: bool = True,
        normalize_qk: bool = False,
        broadcast_dropout: bool = True,
        max_len: int = 1024,
        pos_encoding_type: Literal["sinusoidal", "learned", "rotary", "none"] = "sinusoidal",
        pos_encoding_base: int = 10000,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the transformer encoder.

        Args:
            num_layers: Number of encoder layers.
            hidden_dim: Hidden dimension.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of MLP hidden dimension to hidden_dim.
            dropout_rate: Dropout probability.
            attention_dropout_rate: Dropout probability for attention.
            kernel_init: Kernel initialization function.
            bias_init: Bias initialization function.
            use_bias: Whether to use bias in linear projections.
            normalize_qk: Whether to apply QK normalization (improves training stability).
            broadcast_dropout: Whether to use broadcasted dropout along batch dims.
            max_len: Maximum sequence length for positional encoding.
            pos_encoding_type: Type of positional encoding to use.
                One of "sinusoidal", "learned", "rotary", or "none".
            pos_encoding_base: Base for frequency computation in rotary encoding.
            rngs: Random number generators.
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.max_len = max_len
        self.pos_encoding_type = pos_encoding_type
        self.pos_dropout: nnx.Dropout | None = (
            nnx.Dropout(rate=dropout_rate)
            if pos_encoding_type == "rotary" and dropout_rate > 0
            else None
        )

        # Create positional encoding if needed (don't initialize to None)
        pos_enc = _build_positional_encoding(
            pos_encoding_type,
            shape_params=(hidden_dim, max_len, pos_encoding_base),
            dropout_rate=dropout_rate,
            rngs=rngs,
        )
        if pos_enc is not None:
            self.pos_encoding: PositionalEncodingModule = pos_enc

        # Create encoder layers
        self.layers = nnx.List([])
        for _ in range(num_layers):
            self.layers.append(
                TransformerEncoderBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout_rate=dropout_rate,
                    attention_dropout_rate=attention_dropout_rate,
                    kernel_init=kernel_init,
                    bias_init=bias_init,
                    use_bias=use_bias,
                    normalize_qk=normalize_qk,
                    broadcast_dropout=broadcast_dropout,
                    rngs=rngs,
                )
            )

        # Final layer normalization
        self.norm = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        mask: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply transformer encoder to input.

        Args:
            x: Input tensor of shape [batch, length, hidden_dim].
            mask: Attention mask.
            rngs: Random number generators.

        Returns:
            Output tensor of shape [batch, length, hidden_dim].
        """
        # Apply positional encoding if enabled
        if hasattr(self, "pos_encoding"):
            x = _apply_positional_encoding(
                self.pos_encoding,
                x,
                max_len=self.max_len,
                pos_dropout=self.pos_dropout,
                rngs=rngs,
            )

        # Apply encoder layers
        for layer in self.layers:
            x = layer(
                x,
                mask=mask,
                rngs=rngs,
            )

        # Apply final layer normalization
        x = self.norm(x)

        return x


class TransformerDecoder(nnx.Module):
    """Transformer decoder.

    This implements a stack of transformer decoder blocks with positional encoding.

    Attributes:
        num_layers: Number of decoder layers
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to hidden_dim
        dropout_rate: Dropout probability
        attention_dropout_rate: Dropout probability for attention
    """

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        kernel_init: Callable = nnx.initializers.xavier_uniform(),
        bias_init: Callable = nnx.initializers.zeros,
        use_bias: bool = True,
        normalize_qk: bool = False,
        broadcast_dropout: bool = True,
        max_len: int = 1024,
        pos_encoding_type: Literal["sinusoidal", "learned", "rotary", "none"] = "sinusoidal",
        pos_encoding_base: int = 10000,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the transformer decoder.

        Args:
            num_layers: Number of decoder layers.
            hidden_dim: Hidden dimension.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of MLP hidden dimension to hidden_dim.
            dropout_rate: Dropout probability.
            attention_dropout_rate: Dropout probability for attention.
            kernel_init: Kernel initialization function.
            bias_init: Bias initialization function.
            use_bias: Whether to use bias in linear projections.
            normalize_qk: Whether to apply QK normalization (improves training stability).
            broadcast_dropout: Whether to use broadcasted dropout along batch dims.
            max_len: Maximum sequence length for positional encoding.
            pos_encoding_type: Type of positional encoding to use.
                One of "sinusoidal", "learned", "rotary", or "none".
            pos_encoding_base: Base for frequency computation in rotary encoding.
            rngs: Random number generators.
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.pos_encoding_type = pos_encoding_type

        # Create positional encoding if needed (don't initialize to None)
        self.max_len = max_len
        self.pos_dropout: nnx.Dropout | None = (
            nnx.Dropout(rate=dropout_rate)
            if pos_encoding_type == "rotary" and dropout_rate > 0
            else None
        )
        pos_enc = _build_positional_encoding(
            pos_encoding_type,
            shape_params=(hidden_dim, max_len, pos_encoding_base),
            dropout_rate=dropout_rate,
            rngs=rngs,
        )
        if pos_enc is not None:
            self.pos_encoding: PositionalEncodingModule = pos_enc

        # Create decoder layers
        self.layers = nnx.List([])
        for _ in range(num_layers):
            self.layers.append(
                TransformerDecoderBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout_rate=dropout_rate,
                    attention_dropout_rate=attention_dropout_rate,
                    kernel_init=kernel_init,
                    bias_init=bias_init,
                    use_bias=use_bias,
                    normalize_qk=normalize_qk,
                    broadcast_dropout=broadcast_dropout,
                    rngs=rngs,
                )
            )

        # Final layer normalization
        self.norm = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)

    def init_cache(self, input_shape: tuple[int, ...], dtype: DTypeLike = jnp.float32) -> None:
        """Allocate the self-attention cache for every decoder layer.

        Follows the `nnx.MultiHeadAttention` contract: call this once, with the
        full shape the decoded sequence will reach, before any `decode=True`
        forward pass. Calling it again discards previously decoded positions.

        Args:
            input_shape: Shape of the complete decoded sequence,
                [batch, max_length, hidden_dim].
            dtype: Data type of the cached keys and values.
        """
        for layer in self.layers:
            layer.init_cache(input_shape, dtype=dtype)

    def __call__(
        self,
        x: jax.Array,
        encoder_output: jax.Array,
        self_attention_mask: jax.Array | None = None,
        cross_attention_mask: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        decode: bool = False,
    ) -> jax.Array:
        """Apply transformer decoder to input.

        Args:
            x: Input tensor of shape [batch, length, hidden_dim].
            encoder_output: Encoder output of shape [batch, enc_length, hidden_dim].
            self_attention_mask: Mask for self-attention.
            cross_attention_mask: Mask for cross-attention.
            rngs: Random number generators.
            decode: Whether to use autoregressive decoding.

        Returns:
            Output tensor of shape [batch, length, hidden_dim].
        """
        # Apply positional encoding if enabled
        if hasattr(self, "pos_encoding"):
            x = _apply_positional_encoding(
                self.pos_encoding,
                x,
                max_len=self.max_len,
                pos_dropout=self.pos_dropout,
                rngs=rngs,
            )

        # The cache is deliberately not (re)allocated here. Doing so per call
        # reset cache_index to zero on every step, so an incremental decode
        # never accumulated context: each token attended only to itself.
        # Callers must call init_cache(...) once before decoding; an
        # uninitialised cache raises from nnx.MultiHeadAttention.

        # Apply decoder layers
        for layer in self.layers:
            x = layer(
                x,
                encoder_output,
                self_attention_mask=self_attention_mask,
                cross_attention_mask=cross_attention_mask,
                rngs=rngs,
                decode=decode,
            )

        # Apply final layer normalization
        x = self.norm(x)

        return x


def create_transformer(
    num_encoder_layers: int,
    num_decoder_layers: int,
    hidden_dim: int,
    num_heads: int,
    mlp_ratio: float = 4.0,
    dropout_rate: float = 0.0,
    attention_dropout_rate: float = 0.0,
    normalize_qk: bool = False,
    broadcast_dropout: bool = True,
    max_len: int = 1024,
    pos_encoding_type: Literal["sinusoidal", "learned", "rotary", "none"] = "sinusoidal",
    pos_encoding_base: int = 10000,
    use_different_encoder_decoder_pos: bool = False,
    encoder_pos_encoding_type: Literal["sinusoidal", "learned", "rotary", "none"] | None = None,
    decoder_pos_encoding_type: Literal["sinusoidal", "learned", "rotary", "none"] | None = None,
    *,
    rngs: nnx.Rngs,
) -> tuple[TransformerEncoder, TransformerDecoder]:
    """Create a transformer encoder and decoder.

    Args:
        num_encoder_layers: Number of encoder layers.
        num_decoder_layers: Number of decoder layers.
        hidden_dim: Hidden dimension.
        num_heads: Number of attention heads.
        mlp_ratio: Ratio of MLP hidden dimension to hidden_dim.
        dropout_rate: Dropout probability.
        attention_dropout_rate: Dropout probability for attention.
        normalize_qk: Whether to apply QK normalization (improves training stability).
        broadcast_dropout: Whether to use broadcasted dropout along batch dims.
        max_len: Maximum sequence length for positional encoding.
        pos_encoding_type: Type of positional encoding to use for both encoder and decoder.
            One of "sinusoidal", "learned", "rotary", or "none".
        pos_encoding_base: Base for frequency computation in rotary encoding.
        use_different_encoder_decoder_pos: Whether to use different positional encoding types
            for encoder and decoder.
        encoder_pos_encoding_type: Type of positional encoding to use for encoder.
            Only used if use_different_encoder_decoder_pos is True.
        decoder_pos_encoding_type: Type of positional encoding to use for decoder.
            Only used if use_different_encoder_decoder_pos is True.
        rngs: Random number generators.


    Returns:
        Tuple of (encoder, decoder)
    """
    if use_different_encoder_decoder_pos:
        if encoder_pos_encoding_type is None or decoder_pos_encoding_type is None:
            raise ValueError(
                "encoder_pos_encoding_type and decoder_pos_encoding_type must be provided "
                "when use_different_encoder_decoder_pos is True"
            )
        encoder_pos_type = encoder_pos_encoding_type
        decoder_pos_type = decoder_pos_encoding_type
    else:
        encoder_pos_type = pos_encoding_type
        decoder_pos_type = pos_encoding_type

    encoder = TransformerEncoder(
        num_layers=num_encoder_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout_rate=dropout_rate,
        attention_dropout_rate=attention_dropout_rate,
        normalize_qk=normalize_qk,
        broadcast_dropout=broadcast_dropout,
        max_len=max_len,
        pos_encoding_type=encoder_pos_type,
        pos_encoding_base=pos_encoding_base,
        rngs=rngs,
    )

    decoder = TransformerDecoder(
        num_layers=num_decoder_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout_rate=dropout_rate,
        attention_dropout_rate=attention_dropout_rate,
        normalize_qk=normalize_qk,
        broadcast_dropout=broadcast_dropout,
        max_len=max_len,
        pos_encoding_type=decoder_pos_type,
        pos_encoding_base=pos_encoding_base,
        rngs=rngs,
    )

    return encoder, decoder
