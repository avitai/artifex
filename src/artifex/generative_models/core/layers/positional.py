"""Positional encoding implementations for transformers.

This module provides various positional encoding implementations that can be
used with transformer models using Flax NNX.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike

from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention


ROTARY_BASE = 10000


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
        position = jnp.arange(max_len)[:, None]  # max_len, 1
        div_term = jnp.exp(jnp.arange(0, dim, 2) * (-jnp.log(10000.0) / dim))  # dim/2

        pe = jnp.zeros((max_len, dim))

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
    ) -> jax.Array:
        """Apply sinusoidal positional encoding to input.

        Args:
            x: Input tensor of shape [batch, length, dim].
            rngs: Random number generators for dropout.

        Returns:
            Output tensor with positional encoding added.
        """
        # Add positional encoding
        # Input x has shape [batch, length, dim]
        # self.pe has shape [max_len, dim]
        # We slice self.pe to the actual sequence length of x
        seq_len = x.shape[1]

        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum length {self.max_len}")

        # The positional encoding is added to the input embeddings.
        # Broadcasting takes care of the batch dimension.
        x = x + self.pe[:seq_len, :]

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
    ) -> jax.Array:
        """Apply learned positional encoding to input.

        Args:
            x: Input tensor of shape [batch, length, dim].
            rngs: Random number generators for dropout.

        Returns:
            Output tensor with positional encoding added.
        """
        # Add positional encoding
        seq_len = x.shape[1]

        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum length {self.max_len}")

        # Add the learned positional embeddings (sliced to the current sequence length)
        # to the input embeddings.
        x = x + self.pe[:seq_len, :]

        # The dropout layer follows the mode .train() and .eval() set.
        if self.dropout_rate > 0:
            if self.dropout is None:
                raise RuntimeError("Dropout layer not initialized")
            x = self.dropout(x, rngs=rngs)

        return x


def precompute_rope_freqs(
    dim: int,
    max_seq_len: int,
    base: float = ROTARY_BASE,
    dtype: DTypeLike = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Compute the rotation angle of each position and feature pair.

    Args:
        dim: Dimension of the features, an even number.
        max_seq_len: Number of positions.
        base: Base for the exponential frequency scaling.
        dtype: Data type of the angles.

    Returns:
        Sine and cosine of the angles, each [max_seq_len, dim // 2].

    Raises:
        ValueError: If ``dim`` is odd.
    """
    if dim % 2 != 0:
        raise ValueError(f"dim must be even for RoPE, got {dim}")
    inverse_frequencies = 1.0 / (base ** (jnp.arange(0, dim, 2, dtype=dtype) / dim))
    angles = jnp.outer(jnp.arange(max_seq_len, dtype=dtype), inverse_frequencies)
    return jnp.sin(angles), jnp.cos(angles)


def apply_rope(x: jax.Array, freqs_sin: jax.Array, freqs_cos: jax.Array) -> jax.Array:
    """Rotate each pair of features (i, i + dim // 2) by the angle of its position.

    Args:
        x: Features [..., seq_len, dim].
        freqs_sin: Sine of the angles, [at least seq_len, dim // 2].
        freqs_cos: Cosine of the angles, [at least seq_len, dim // 2].

    Returns:
        The rotated features, with the shape of ``x``.
    """
    seq_len = x.shape[-2]
    sin, cos = freqs_sin[:seq_len], freqs_cos[:seq_len]
    first, second = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([first * cos - second * sin, first * sin + second * cos], axis=-1)


def rotary_dot_product_attention(
    query: jax.Array, key: jax.Array, value: jax.Array, **kwargs: Any
) -> jax.Array:
    """Dot-product attention whose weights depend on the distance between two positions.

    Each query and key is rotated by an angle proportional to its position (Su et al. 2021,
    "RoFormer", https://arxiv.org/abs/2104.09864). It is an ``attention_fn`` for
    ``nnx.MultiHeadAttention`` over whole sequences.

    Args:
        query: Queries [batch..., length, heads, depth], with an even depth.
        key: Keys [batch..., length, heads, depth].
        value: Values [batch..., length, heads, depth].
        **kwargs: Further arguments of ``flash_dot_product_attention``.

    Returns:
        Attention output with the shape of ``query``.
    """
    return flash_dot_product_attention(_rotate_heads(query), _rotate_heads(key), value, **kwargs)


def _rotate_heads(x: jax.Array) -> jax.Array:
    """Rotate the features [batch..., length, heads, depth] by position, alike for all heads."""
    length, _, depth = x.shape[-3:]
    angles = precompute_rope_freqs(depth, length, dtype=x.dtype)
    return jnp.swapaxes(apply_rope(jnp.swapaxes(x, -3, -2), *angles), -3, -2)


class RotaryPositionalEncoding(PositionalEncoding):
    """Rotary positional encoding (RoPE).

    RoPE performs rotation of the embedding features, where the amount of
    rotation depends on the position and feature dimension.

    Attributes:
        base: Base for frequency computation.
        sin: Precomputed sine of the angles, not a trained parameter.
        cos: Precomputed cosine of the angles, not a trained parameter.
    """

    def __init__(
        self,
        dim: int,
        max_len: int,
        base: int = ROTARY_BASE,
        dropout_rate: float = 0.0,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the rotary positional encoding.

        Args:
            dim: Dimension of the encoding (must be even).
            max_len: Maximum sequence length.
            base: Base for frequency computation.
            dropout_rate: Dropout probability.
            rngs: Random number generators, primarily for dropout if enabled.
                  Not used for the direct calculation of RoPE sin/cos values.
        """
        # Check that dimension is even, as RoPE operates on pairs of features.
        if dim % 2 != 0:
            raise ValueError(f"Dimension must be even for RoPE, got {dim}")

        super().__init__(dim=dim, max_len=max_len, dropout_rate=dropout_rate, rngs=rngs)

        self.base = base

        sin_val, cos_val = precompute_rope_freqs(dim, max_len, base)

        # An optimizer updates every nnx.Param, so a fixed table is a plain Variable.
        self.sin = nnx.Variable(sin_val)
        self.cos = nnx.Variable(cos_val)

    def __call__(
        self,
        x: jax.Array,  # Input shape: [batch, length, dim]
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply rotary positional encoding to input.

        Args:
            x: Input tensor of shape [batch, length, dim].
            rngs: Random number generators for dropout.

        Returns:
            Output tensor with rotary positional encoding applied.
        """
        seq_len = x.shape[1]

        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum length {self.max_len}")

        x_rotated = apply_rope(x, self.sin[...], self.cos[...])

        # The dropout layer follows the mode .train() and .eval() set.
        if self.dropout_rate > 0:
            if self.dropout is None:
                raise RuntimeError("Dropout layer not initialized")
            x_rotated = self.dropout(x_rotated, rngs=rngs)

        return x_rotated
