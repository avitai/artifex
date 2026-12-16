"""Reading the primary prediction out of a model output."""

from __future__ import annotations

from typing import Any

import jax


FLOW_PREDICTION_KEYS: tuple[str, ...] = (
    "velocity",
    "prediction",
    "predicted_noise",
    "output",
)


def extract_model_prediction(
    output: dict[str, Any] | jax.Array,
    keys: tuple[str, ...] = ("predicted_noise", "prediction", "output", "noise"),
) -> jax.Array:
    """Extract prediction array from model output.

    Diffusion models return dict for extensibility. This utility extracts
    the primary prediction using priority-ordered keys.

    Args:
        output: Model output (dict or direct array).
        keys: Priority-ordered keys to check. First match is returned.

    Returns:
        The prediction array.

    Example:
        >>> output = {"predicted_noise": jnp.ones((2, 28, 28, 1))}
        >>> pred = extract_model_prediction(output)
        >>> pred.shape
        (2, 28, 28, 1)
    """
    if not isinstance(output, dict):
        return output

    for key in keys:
        if key in output:
            return output[key]

    # Fallback to first value
    return next(iter(output.values()))
