"""Composition of extension losses inside a training objective.

A model holds the extensions it trains in ``model.extensions``, so an optimizer built from the
model updates their parameters; an objective reads them there with :func:`model_extensions`.
"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp

from artifex.generative_models.extensions.base.extensions import Extension, LossExtension


def model_extensions(model: object) -> Mapping[str, Extension]:
    """Return the extensions a model holds in its ``extensions`` attribute.

    A model without the attribute holds none. The objective reads a trained loss term here
    and holds none itself, so a parameter of the term is one of the model's parameters.

    Args:
        model: The model.

    Returns:
        The extensions by name, empty when the model has no ``extensions`` attribute.

    Raises:
        TypeError: If ``model.extensions`` is not a mapping of names to extensions.
    """
    extensions = getattr(model, "extensions", None)
    if extensions is None:
        return {}
    if not isinstance(extensions, Mapping):
        raise TypeError(
            f"model.extensions must map names to extensions, got {type(extensions).__name__}"
        )
    return extensions


def extension_losses(
    extensions: Mapping[str, Extension],
    batch: dict[str, Any],
    model_outputs: Any,
    *,
    step: jax.Array | int | None = None,
) -> dict[str, jax.Array]:
    """Return the weighted loss of each enabled extension that has one.

    Call it in the objective, on the outputs the objective already computed, and add the
    values to the base loss. Each ``loss_fn`` returns a raw loss and the weight is applied
    here, once. A compiled function that calls this takes the module that holds the
    extensions as an argument, so their state leaves it.

    A weight that is a schedule raises ``ValueError`` when ``step`` is ``None``.

    Args:
        extensions: Extensions by name. Disabled ones, and those that are not a
            ``LossExtension``, are skipped.
        batch: Batch of training data.
        model_outputs: Outputs the model returned for ``batch``.
        step: Training step, required when a weight is a schedule. It may be traced.

    Returns:
        The weighted scalar losses, by extension name.
    """
    losses: dict[str, jax.Array] = {}
    for name, extension in extensions.items():
        if isinstance(extension, LossExtension) and extension.is_enabled():
            loss = jnp.asarray(extension.loss_fn(batch, model_outputs))
            losses[name] = jnp.asarray(extension.get_weight(step), dtype=loss.dtype) * loss
    return losses


def add_extension_losses(
    loss: jax.Array, metrics: dict[str, Any], losses: Mapping[str, jax.Array]
) -> tuple[jax.Array, dict[str, Any]]:
    """Add the losses of :func:`extension_losses` to an objective's loss and its metrics.

    Args:
        loss: Base loss.
        metrics: Metrics of the base loss.
        losses: Weighted extension losses by extension name.

    Returns:
        The total loss, and the metrics with ``loss`` set to the total and each extension's
        weighted loss under its name.

    Raises:
        ValueError: If an extension has the name of a metric.
    """
    taken = sorted(losses.keys() & metrics.keys())
    if taken:
        raise ValueError(f"extension names {taken} are already metrics of the objective")
    total = sum(losses.values(), start=loss)
    return total, {**metrics, **losses, "loss": total}
