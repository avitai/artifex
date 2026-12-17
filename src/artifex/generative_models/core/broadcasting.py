"""Broadcasting of per-sample values against batched data."""

from __future__ import annotations

import jax


def expand_dims_to_match(arr: jax.Array, target_ndim: int) -> jax.Array:
    """Append axes of size one until an array has the target number of axes.

    NumPy broadcasting aligns shapes on the right, so a ``(batch,)`` array of noise levels or times
    does not broadcast against ``(batch, height, width, channels)`` data until it has the shape
    ``(batch, 1, 1, 1)``.

    Args:
        arr: Array whose axes are the leading axes of the target.
        target_ndim: Number of axes of the array it is combined with.

    Returns:
        The same values with shape ``arr.shape + (1, ..., 1)``.

    Raises:
        ValueError: If ``arr`` already has more axes than ``target_ndim``.

    Example:
        >>> expand_dims_to_match(jnp.array([0.5, 0.3]), 4).shape
        (2, 1, 1, 1)
    """
    missing = target_ndim - arr.ndim
    if missing < 0:
        raise ValueError(f"An array with {arr.ndim} axes cannot be expanded to {target_ndim} axes")
    return arr.reshape(arr.shape + (1,) * missing)
