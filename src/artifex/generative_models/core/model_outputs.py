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
    """Read the prediction out of a model output.

    A model returns either the prediction array or a dictionary that holds it beside other values,
    such as losses and intermediate features.

    Args:
        output: Model output, an array or a dictionary.
        keys: Keys that name the prediction. The first one present is used.

    Returns:
        The prediction array.

    Raises:
        KeyError: If a dictionary has none of the keys.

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

    raise KeyError(
        f"The model output has none of the prediction keys {list(keys)}. "
        f"Its keys are {sorted(output)}"
    )
