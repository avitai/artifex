"""Projection of a sampler's clean-signal estimate onto a feasible set.

The reference implementation is google-research/hackable_diffusion
(``hackable_diffusion/lib/inference/projection.py``): a static threshold clips the estimate, and
a dynamic threshold (Saharia et al., NeurIPS 2022) rescales each sample by a percentile of its
magnitude. A sampler that predicts noise or velocity re-derives that prediction from the
projected estimate, so the pair it steps with stays consistent with ``x_t``.
"""

import jax
import jax.numpy as jnp

from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
    StaticThresholdConfig,
)


def project_clean_estimate(x0: jax.Array, projection: CleanEstimateProjection) -> jax.Array:
    """Project a batch of clean-signal estimates.

    Args:
        x0: Clean-signal estimates with the batch on the leading axis.
        projection: The projection to apply.

    Returns:
        The projected estimates, with the shape and dtype of ``x0``. A dynamic threshold computes
        its percentile in float32 or wider.
    """
    if isinstance(projection, StaticThresholdConfig):
        return jnp.clip(x0, projection.min_value, projection.max_value)
    sample_axes = tuple(range(1, x0.ndim))
    working = x0.astype(jnp.promote_types(x0.dtype, jnp.float32))
    threshold = jnp.percentile(
        jnp.abs(working), projection.percentile, axis=sample_axes, keepdims=True
    )
    threshold = jnp.maximum(threshold, 1.0)
    return (jnp.clip(working, -threshold, threshold) / threshold).astype(x0.dtype)
