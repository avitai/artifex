"""Positional encoding implementations for transformers.

This module provides various positional encoding implementations that can be
used with transformer models using Flax NNX.
"""

from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike

from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention


ROTARY_BASE = 10000


def _slice_positional_table(
    table: jax.Array,
    seq_len: int,
    max_len: int,
    position_offset: jax.Array | int | None,
) -> jax.Array:
    """Return ``table[offset : offset + seq_len]``, rejecting out-of-bounds concrete offsets."""
    if seq_len > max_len:
        raise ValueError(f"Sequence length {seq_len} exceeds maximum length {max_len}")
    if position_offset is None:
        return table[:seq_len, :]
    try:
        offset = int(position_offset)
    except jax.errors.ConcretizationTypeError:
        offset = None
    if offset is not None:
        if offset < 0:
            raise ValueError(f"position_offset must be non-negative, got {offset}")
        if offset + seq_len > max_len:
            raise ValueError(f"Sequence length {offset + seq_len} exceeds maximum length {max_len}")
    return jax.lax.dynamic_slice_in_dim(table, position_offset, seq_len, axis=0)


class PositionalEncoding(nnx.Module):
    """Base class for positional encodings.

    This class defines the common interface for all positional encodings.
    Subclasses should implement the `__call__` method.

    Attributes:
        dim: Dimension of the positional encoding.
        max_len: Maximum sequence length.
        dropout_rate: Dropout probability.
        dropout: Dropout layer if dropout_rate > 0.
    """

    def __init__(
        self,
        dim: int,
        max_len: int,
        dropout_rate: float = 0.0,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the positional encoding.

        Args:
            dim: Dimension of the encoding.
            max_len: Maximum sequence length.
            dropout_rate: Dropout probability.
            rngs: Random number generators.
        """
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.dropout_rate = dropout_rate

        # Validate that rngs is provided when dropout_rate > 0
        if self.dropout_rate > 0 and rngs is None:
            raise ValueError("rngs must be provided when dropout_rate > 0")

        # Initialize dropout if needed
        if self.dropout_rate > 0:
            self.dropout = nnx.Dropout(rate=self.dropout_rate)
        else:
            self.dropout = None

    @abstractmethod
    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply positional encoding to input. To be implemented by subclasses.

        Args:
            x: Input tensor of shape [batch, length, dim].
            rngs: Random number generators for dropout.

        Returns:
            Output tensor with positional encoding applied.
        """
        raise NotImplementedError("Subclasses must implement this method")


class SinusoidalPositionalEncoding(PositionalEncoding):
    """Sinusoidal positional encoding.

    This implementation follows the original transformer paper, using
    sine and cosine functions of different frequencies.

    Attributes:
        pe: The precomputed sinusoidal encodings, not a trained parameter.
    """

    def __init__(
        self,
        dim: int,
        max_len: int,
        dropout_rate: float = 0.0,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the sinusoidal positional encoding.

        Args:
            dim: Dimension of the encoding.
            max_len: Maximum sequence length.
            dropout_rate: Dropout probability.
            rngs: Random number generators, primarily for dropout if enabled.
                  Not used for the direct calculation of sinusoidal encodings.
        """
        super().__init__(dim=dim, max_len=max_len, dropout_rate=dropout_rate, rngs=rngs)

        # Initialize the positional encoding matrix
        position = jnp.arange(max_len, dtype=jnp.float32)[:, None]  # max_len, 1
        div_term = jnp.exp(
            jnp.arange(0, dim, 2, dtype=jnp.float32)
            * (
                -jnp.log(jnp.asarray(10000.0, dtype=jnp.float32))
                / jnp.asarray(dim, dtype=jnp.float32)
            )
        )  # dim/2

        pe = jnp.zeros((max_len, dim), dtype=jnp.float32)

        # Apply sin to even indices in the array; 2i
        pe = pe.at[:, 0::2].set(jnp.sin(position * div_term))
        # Apply cos to odd indices in the array; 2i+1
        if dim % 2 == 1:
            # Handle odd dimension case
            pe = pe.at[:, 1::2].set(jnp.cos(position * div_term[:-1]))
        else:
            pe = pe.at[:, 1::2].set(jnp.cos(position * div_term))

        # An optimizer updates every nnx.Param, so a fixed table is a plain Variable.
        self.pe = nnx.Variable(pe)

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        position_offset: jax.Array | int | None = None,
    ) -> jax.Array:
        """Apply sinusoidal positional encoding to input.

        Args:
            x: Input tensor of shape [batch, length, dim].
            rngs: Random number generators for dropout.
            position_offset: Optional starting position index for incremental decoding.

        Returns:
            Output tensor with positional encoding added.

        Raises:
            RuntimeError: If dropout is enabled without an initialized dropout layer.
        """
        seq_len = x.shape[1]
        pe_slice = _slice_positional_table(self.pe[...], seq_len, self.max_len, position_offset)
        x = x + pe_slice.astype(x.dtype)

        # The dropout layer follows the mode .train() and .eval() set.
        if self.dropout_rate > 0:
            if self.dropout is None:
                raise RuntimeError("Dropout layer not initialized")
            x = self.dropout(x, rngs=rngs)

        return x


class LearnedPositionalEncoding(PositionalEncoding):
    """Learned positional encoding.

    Instead of using fixed sinusoidal functions, this encoding learns
    the position embeddings during training.

    Attributes:
        pe: Trainable parameter storing the learned positional embeddings.
        kernel_init: Initialization function for the embedding.
    """

    def __init__(
        self,
        dim: int,
        max_len: int,
        dropout_rate: float = 0.0,
        kernel_init: Callable = nnx.initializers.normal(stddev=0.02),
        *,
        rngs: nnx.Rngs,  # Made required since we need it for initialization
    ):
        """Initialize the learned positional encoding.

        Args:
            dim: Dimension of the encoding.
            max_len: Maximum sequence length.
            dropout_rate: Dropout probability.
            kernel_init: Initialization function for the embedding.
            rngs: Random number generators. Required for embedding initialization
                  and if dropout_rate > 0.
        """
        # Call super with rngs
        super().__init__(dim=dim, max_len=max_len, dropout_rate=dropout_rate, rngs=rngs)

        self.kernel_init = kernel_init

        # Get a JAX PRNGKey for parameter initialization from nnx.Rngs
        # 'params' is a conventional key name for parameter initialization RNGs
        key = rngs.params()

        # Initialize the learned positional encoding using Param class
        # The shape is (max_len, dim) as we learn one embedding vector per position.
        self.pe = nnx.Param(self.kernel_init(key, (max_len, dim)))

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        position_offset: jax.Array | int | None = None,
    ) -> jax.Array:
        """Apply learned positional encoding to input.

        Args:
            x: Input tensor of shape [batch, length, dim].
            rngs: Random number generators for dropout.
            position_offset: Optional starting position index for incremental decoding.

        Returns:
            Output tensor with positional encoding added.

        Raises:
            RuntimeError: If dropout is enabled without an initialized dropout layer.
        """
        seq_len = x.shape[1]
        pe_slice = _slice_positional_table(self.pe[...], seq_len, self.max_len, position_offset)
        x = x + pe_slice.astype(x.dtype)

        # The dropout layer follows the mode .train() and .eval() set.
        if self.dropout_rate > 0:
            if self.dropout is None:
                raise RuntimeError("Dropout layer not initialized")
            x = self.dropout(x, rngs=rngs)

        return x


def precompute_rope_freqs(
    dim: int,
    max_seq_len: int | None = None,
    base: float = ROTARY_BASE,
    dtype: DTypeLike = jnp.float32,
    *,
    positions: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute the rotation angle of each position and feature pair.

    Args:
        dim: Dimension of the features, an even number.
        max_seq_len: Number of contiguous positions ``0 .. max_seq_len - 1``. Mutually
            exclusive with ``positions``.
        base: Base for the exponential frequency scaling.
        dtype: Data type of the angles.
        positions: Explicit position indices of arbitrary leading shape ``[...]``.

    Returns:
        Sine and cosine of the angles, shape ``[max_seq_len, dim // 2]`` when
        ``max_seq_len`` is given or ``[*positions.shape, dim // 2]`` when ``positions``
        is given.

    Raises:
        ValueError: If ``dim`` is odd, or if neither or both of ``max_seq_len`` and
            ``positions`` are provided.
    """
    if dim % 2 != 0:
        raise ValueError(f"dim must be even for RoPE, got {dim}")
    if positions is None:
        if max_seq_len is None:
            raise ValueError("Provide exactly one of max_seq_len or positions")
        pos = jnp.arange(max_seq_len, dtype=dtype)
    else:
        if max_seq_len is not None:
            raise ValueError("Provide exactly one of max_seq_len or positions")
        pos = jnp.asarray(positions, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    base_arr = jnp.asarray(base, dtype=dtype)
    dim_arr = jnp.asarray(dim, dtype=dtype)
    inverse_frequencies = one / (base_arr ** (jnp.arange(0, dim, 2, dtype=dtype) / dim_arr))
    angles = pos[..., None] * inverse_frequencies
    return jnp.sin(angles), jnp.cos(angles)


def apply_rope(x: jax.Array, freqs_sin: jax.Array, freqs_cos: jax.Array) -> jax.Array:
    """Rotate each pair of features (i, i + dim // 2) by the angle of its position.

    Args:
        x: Features [..., seq_len, dim].
        freqs_sin: Sine of the angles, [..., at least seq_len, dim // 2].
        freqs_cos: Cosine of the angles, [..., at least seq_len, dim // 2].

    Returns:
        The rotated features, with the shape of ``x``.
    """
    seq_len = x.shape[-2]
    sin, cos = freqs_sin[..., :seq_len, :], freqs_cos[..., :seq_len, :]
    first, second = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([first * cos - second * sin, first * sin + second * cos], axis=-1)


def rotary_dot_product_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    input_positions: jax.Array | None = None,
    **kwargs: Any,
) -> jax.Array:
    """Dot-product attention whose weights depend on the distance between two positions.

    Each query and key is rotated by an angle proportional to its position (Su et al. 2021,
    "RoFormer", https://arxiv.org/abs/2104.09864). It is an ``attention_fn`` for
    ``nnx.MultiHeadAttention`` over both whole sequences and single-token cached decoding.

    Because ``flax.nnx.MultiHeadAttention`` exposes no hook prior to its KV cache write
    (unlike implementations that rotate keys before caching them), cached decoding stores
    unrotated keys and re-rotates the full cache every step at ``O(max_length * head_dim)``
    work per layer per step, the same asymptotic order as ``Q K^T``.

    Args:
        query: Queries [batch..., length, heads, depth], with an even depth.
        key: Keys [batch..., length, heads, depth].
        value: Values [batch..., length, heads, depth].
        input_positions: Optional position indices ``[batch..., q_length]`` for ``query``
            during incremental cached decoding. When ``key`` holds a full cache whose length
            differs from ``query``, ``key`` is rotated at positions ``0 .. k_length - 1``.
        **kwargs: Further arguments of ``flash_dot_product_attention``.

    Returns:
        Attention output with the shape of ``query``.
    """
    key_positions = (
        input_positions
        if (input_positions is not None and key.shape[-3] == query.shape[-3])
        else None
    )
    return flash_dot_product_attention(
        _rotate_heads(query, input_positions),
        _rotate_heads(key, key_positions),
        value,
        **kwargs,
    )


def _rotate_heads(x: jax.Array, positions: jax.Array | None = None) -> jax.Array:
    """Rotate features ``[batch..., length, heads, depth]`` by position, alike for all heads."""
    length, _, depth = x.shape[-3:]
    if positions is None:
        angles = precompute_rope_freqs(depth, length, dtype=x.dtype)
    else:
        angles = precompute_rope_freqs(
            depth, dtype=x.dtype, positions=jnp.expand_dims(positions, axis=-2)
        )
    return jnp.swapaxes(apply_rope(jnp.swapaxes(x, -3, -2), *angles), -3, -2)
