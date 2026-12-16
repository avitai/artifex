"""Finding the waveform an audio extension analyses."""

from typing import Any

import jax
import jax.numpy as jnp


_WAVEFORM_KEYS = ("audio", "waveform", "generated_audio")


def waveform_from(model_outputs: Any) -> jax.Array:
    """Return the waveform in a model's outputs.

    Args:
        model_outputs: The waveform itself, or a dictionary holding it as ``audio``, ``waveform``
            or ``generated_audio``.

    Returns:
        The waveform, of shape ``[length]`` or ``[batch, length]``.

    Raises:
        KeyError: If the dictionary holds none of those entries.
    """
    if not isinstance(model_outputs, dict):
        return jnp.asarray(model_outputs)
    for key in _WAVEFORM_KEYS:
        if model_outputs.get(key) is not None:
            return jnp.asarray(model_outputs[key])
    raise KeyError(
        f"the model outputs need a waveform under one of {_WAVEFORM_KEYS}, "
        f"got the entries {sorted(model_outputs)}"
    )
