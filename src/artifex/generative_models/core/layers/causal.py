"""Causal sequence utilities for autoregressive models.

Provides :func:`shift_right` for teacher-forcing sequence shifting. For causal and
padding attention masks, use Flax NNX's boolean mask builders directly:
``flax.nnx.make_causal_mask``, ``flax.nnx.make_attention_mask``, and
``flax.nnx.combine_masks`` (with ``dtype=jnp.bool_``).
"""

import jax
import jax.numpy as jnp


def shift_right(x: jax.Array, axis: int = -1, pad_value: int = 0) -> jax.Array:
    """Shift sequence right by one position for autoregressive training.

    This function shifts sequences to the right, adding padding at the beginning.
    This is commonly used to create teacher-forcing inputs for autoregressive training
    where the model predicts the next token given previous tokens.

    Args:
        x: Input sequence tensor
        axis: Axis to shift along (default: -1, last axis)
        pad_value: Value to use for padding (default: 0)

    Returns:
        Right-shifted sequence with padding at the beginning

    Example:
        >>> x = jnp.array([1, 2, 3, 4])
        >>> shifted = shift_right(x)
        >>> print(shifted)
        [0 1 2 3]
    """
    # Create padding specification
    padding = [(0, 0)] * x.ndim
    padding[axis] = (1, 0)

    # Pad the array
    shifted = jnp.pad(x, padding, mode="constant", constant_values=pad_value)

    # Remove the last element along the shifted axis to maintain original shape
    slices = [slice(None)] * x.ndim
    slices[axis] = slice(None, -1)

    return shifted[tuple(slices)]
