"""Shared utilities for training modules.

This module provides common utilities used across different trainers to
eliminate code duplication and ensure consistent behavior.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx


def require_matching_prediction_type(model: nnx.Module, prediction_type: str) -> None:
    """Refuse a model whose configuration names another prediction type than its trainer.

    A model that reads its output as one quantity and is trained to predict another trains without
    an error and then samples wrongly. A model without a configured prediction type is accepted.

    Args:
        model: The model to train.
        prediction_type: The prediction type the trainer is configured with.

    Raises:
        ValueError: If ``model.config.prediction_type`` is set to something else.
    """
    configured = getattr(getattr(model, "config", None), "prediction_type", None)
    if configured is not None and configured != prediction_type:
        raise ValueError(
            f"The trainer's prediction_type='{prediction_type}' disagrees with "
            f"model.config.prediction_type='{configured}'"
        )


def extract_batch_data(
    batch: dict[str, Any],
    keys: tuple[str, ...] = ("image", "data"),
) -> jax.Array:
    """Extract data from batch dictionary using fallback keys.

    Searches for data in the batch dictionary using the provided keys
    in order, returning the first found value.

    Args:
        batch: Batch dictionary containing training data.
        keys: Tuple of keys to try in order. Defaults to ("image", "data").

    Returns:
        The data array from the batch.

    Raises:
        KeyError: If none of the keys are found in the batch.

    Example:
        >>> batch = {"image": jnp.ones((32, 28, 28, 1))}
        >>> data = extract_batch_data(batch)
        >>> data.shape
        (32, 28, 28, 1)
    """
    for key in keys:
        if key in batch:
            return batch[key]

    msg = f"Batch must contain one of {keys}"
    raise KeyError(msg)


def sample_logit_normal(
    key: jax.Array,
    shape: tuple[int, ...],
    loc: float = 0.0,
    scale: float = 1.0,
) -> jax.Array:
    """Sample from logit-normal distribution.

    Samples from normal distribution and applies sigmoid to get
    values concentrated around the center of [0, 1].

    Args:
        key: PRNG key for random sampling.
        shape: Output shape.
        loc: Location parameter (shifts the distribution).
        scale: Scale parameter (controls spread).

    Returns:
        Samples in (0, 1) interval.

    Example:
        >>> key = jax.random.key(0)
        >>> samples = sample_logit_normal(key, (1000,), loc=-0.5, scale=1.0)
        >>> # Samples will favor middle values
    """
    u = jax.random.normal(key, shape)
    u = u * scale + loc
    return nnx.sigmoid(u)


def sample_u_shaped(
    key: jax.Array,
    shape: tuple[int, ...],
) -> jax.Array:
    """Sample from U-shaped distribution in [0, 1].

    Samples favor endpoints (0 and 1), useful for rectified flow
    training where endpoint behavior is critical.

    Uses approximation via sin transform of uniform samples.

    Args:
        key: PRNG key for random sampling.
        shape: Output shape.

    Returns:
        Samples in [0, 1] interval favoring endpoints.

    Example:
        >>> key = jax.random.key(0)
        >>> samples = sample_u_shaped(key, (1000,))
        >>> # More samples near 0 and 1 than 0.5
    """
    u = jax.random.uniform(key, shape)
    # Transform to favor endpoints: t = sin(pi * u / 2)^2
    return jnp.sin(jnp.pi * u / 2) ** 2
