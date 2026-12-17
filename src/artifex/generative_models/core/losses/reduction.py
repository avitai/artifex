"""Reduction of element-wise losses to a scalar."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from calibrax.metrics import reduce_values

from artifex.generative_models.core.broadcasting import expand_dims_to_match


def reduce_masked_per_sample_loss(
    element_loss: jax.Array,
    loss_mask: jax.Array | None = None,
    *,
    sample_weights: jax.Array | None = None,
) -> jax.Array:
    """Average per-sample element-wise losses with optional mask and sample weights.

    Samples whose ``loss_mask`` entries are all zero are excluded from both the
    numerator and denominator so padded or inactive rows do not dilute active
    sample losses.

    Args:
        element_loss: Unreduced loss tensor of shape ``(batch, ...)``.
        loss_mask: Optional mask broadcastable to ``element_loss.shape``.
        sample_weights: Optional per-sample weight vector of shape ``(batch,)``
            (for example Min-SNR-gamma timestep weights).

    Returns:
        Scalar reduced loss in ``element_loss.dtype``.
    """
    feature_axes = tuple(range(1, element_loss.ndim))
    if loss_mask is None:
        per_sample_loss = reduce_values(element_loss, reduction="mean", axis=feature_axes)
        sample_valid: jax.Array | None = None
    else:
        expanded_mask = expand_dims_to_match(
            jnp.asarray(loss_mask, dtype=element_loss.dtype),
            element_loss.ndim,
        )
        mask = jnp.broadcast_to(expanded_mask, element_loss.shape)
        active = mask > 0
        per_sample_loss = reduce_values(
            element_loss,
            mask=active,
            weights=mask,
            reduction="mean",
            axis=feature_axes,
        )
        sample_valid = jnp.any(active, axis=feature_axes)

    if sample_weights is not None:
        per_sample_loss = per_sample_loss * jnp.asarray(sample_weights, dtype=element_loss.dtype)
    return reduce_values(per_sample_loss, mask=sample_valid, reduction="mean")
