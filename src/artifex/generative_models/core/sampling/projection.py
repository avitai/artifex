"""Projection of a sampler's clean-signal estimate onto a feasible set.

Built-in config projections (:class:`StaticThresholdConfig`, :class:`DynamicThresholdConfig`)
clip or dynamically threshold clean-signal estimates (Saharia et al., NeurIPS 2022). Callers
with domain constraints pass a runtime callable implementing :class:`CleanEstimateProjector`
at sampling time, which keeps non-serializable callables out of JSON-pure configuration
documents. ECI sampling (Cheng et al., ICLR 2025) projects this estimate in flow-matching
sampling: it extrapolates to the clean endpoint, corrects it onto the constraint set and
interpolates back. Projecting the sampler's state itself after every step, as Projected
Diffusion Models do (Christopher et al., NeurIPS 2024), is ``state_projection`` of
:func:`~artifex.generative_models.core.sampling.sde.sde_sampling`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
    StaticThresholdConfig,
)


@runtime_checkable
class CleanEstimateProjector(Protocol):
    """Runtime protocol for projecting clean-signal estimates ``x0`` during sampling.

    A sampler passes the context of its step so projectors can implement annealed or
    schedule-aware projections under ``jax.jit`` and ``jax.vmap``: the timestep ``t`` and the
    two scales of ``x_t = alpha * x0 + sigma * eps``, the signal scale ``alpha`` and the noise
    scale ``sigma``. Each scale comes from the sampler's own table, so a projector never needs
    to recompute one from the other (``sqrt(1 - sigma**2)`` cancels as ``alpha`` goes to 0).
    The variance-preserving samplers pass ``sqrt_alphas_cumprod[t]`` and
    ``sqrt_one_minus_alphas_cumprod[t]``, the variance-exploding ones ``alpha = 1``, and flow
    matching ``alpha = t`` and ``sigma = 1 - t``. The values a sampler provides share one
    leading batch shape ``(B,)`` (or scalar ``()`` for single-step schedulers) rather than
    being broadcast to ``x0.shape``; a value the sampler does not define is ``None``.
    """

    def __call__(
        self,
        x0: jax.Array,
        *,
        t: jax.Array | None = None,
        alpha: jax.Array | None = None,
        sigma: jax.Array | None = None,
    ) -> jax.Array:
        """Project clean-signal estimate ``x0`` onto a feasible set."""
        ...


def project_clean_estimate(
    x0: jax.Array,
    projection: CleanEstimateProjection | CleanEstimateProjector,
    *,
    t: jax.Array | None = None,
    alpha: jax.Array | None = None,
    sigma: jax.Array | None = None,
) -> jax.Array:
    """Project a batch of clean-signal estimates.

    Args:
        x0: Clean-signal estimates with the batch on the leading axis.
        projection: Declarative :data:`CleanEstimateProjection` config or a runtime
            :class:`CleanEstimateProjector` callable.
        t: Optional diffusion timestep array forwarded to callable projectors.
        alpha: Optional signal scale array forwarded to callable projectors.
        sigma: Optional noise scale array forwarded to callable projectors.

    Returns:
        The projected estimates, with the shape and dtype of ``x0``. A dynamic threshold computes
        its percentile in float32 or wider.
    """
    if callable(projection):
        return projection(x0, t=t, alpha=alpha, sigma=sigma)
    if isinstance(projection, StaticThresholdConfig):
        lo = jnp.asarray(projection.min_value, dtype=x0.dtype)
        hi = jnp.asarray(projection.max_value, dtype=x0.dtype)
        return jnp.clip(x0, lo, hi)
    sample_axes = tuple(range(1, x0.ndim))
    with jax.numpy_dtype_promotion("standard"):
        work_dtype = jnp.promote_types(x0.dtype, jnp.float32)
    working = x0.astype(work_dtype)
    if not sample_axes:
        threshold = jnp.abs(working)
    else:
        threshold = jnp.percentile(
            jnp.abs(working), projection.percentile, axis=sample_axes, keepdims=True
        )
    threshold = jnp.maximum(threshold, jnp.ones((), dtype=work_dtype))
    return (jnp.clip(working, -threshold, threshold) / threshold).astype(x0.dtype)
