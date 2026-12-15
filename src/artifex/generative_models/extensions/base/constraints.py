"""Domain-agnostic constraint and potential-guidance extensions.

Provides pure-JAX interval penalties, box projections, and Tree-Mode-compatible
``ConstraintExtension`` / ``SamplingExtension`` building blocks that domain
packages can compose or subclass without duplicating boundary math.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike
from substrax.math import safe_divide, safe_norm

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    FlatBottomConstraintConfig,
    PotentialGuidanceConfig,
)
from artifex.generative_models.extensions.base.extensions import (
    ConstraintExtension,
    SamplingExtension,
)


def flat_bottom_excess(
    values: jax.Array,
    *,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
    tolerance: ArrayLike = 0.0,
) -> jax.Array:
    """Compute non-negative excess outside ``[lower - tolerance, upper + tolerance]``.

    Args:
        values: Input array of scalar or batched values.
        lower: Optional lower bound (unbounded below when ``None``).
        upper: Optional upper bound (unbounded above when ``None``).
        tolerance: Non-negative deadband tolerance extending both bounds.

    Returns:
        Elementwise non-negative violation magnitude with the shape of ``values``.
    """
    arr = jnp.asarray(values)
    tol = jnp.asarray(tolerance, dtype=arr.dtype)
    excess = jnp.zeros_like(arr)
    if lower is not None:
        lo = jnp.asarray(lower, dtype=arr.dtype) - tol
        excess = excess + jax.nn.relu(lo - arr)
    if upper is not None:
        hi = jnp.asarray(upper, dtype=arr.dtype) + tol
        excess = excess + jax.nn.relu(arr - hi)
    return excess


def flat_bottom_penalty(
    values: jax.Array,
    *,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
    tolerance: ArrayLike = 0.0,
    power: float = 2.0,
) -> jax.Array:
    """Compute an autograd-safe flat-bottom interval penalty.

    Inside ``[lower - tolerance, upper + tolerance]`` the penalty and its
    derivative are identically zero. Outside the band, the excess is raised to
    ``power`` using a double-where guard so ``jax.grad`` stays finite at zero
    excess for every ``power > 0``.

    Args:
        values: Input array of scalar or batched values.
        lower: Optional lower bound (unbounded below when ``None``).
        upper: Optional upper bound (unbounded above when ``None``).
        tolerance: Non-negative deadband tolerance extending both bounds.
        power: Positive exponent applied to the bound excess (default: ``2.0``).

    Returns:
        Elementwise penalty array with the same shape and dtype as ``values``.

    Raises:
        ValueError: If ``power <= 0``.
    """
    if power <= 0.0:
        raise ValueError(f"power must be positive, got {power}")

    excess = flat_bottom_excess(values, lower=lower, upper=upper, tolerance=tolerance)
    if power == 2.0:
        return jnp.square(excess)
    if power == 1.0:
        return excess
    positive = excess > 0.0
    safe_excess = jnp.where(positive, excess, jnp.ones_like(excess))
    return jnp.where(positive, jnp.power(safe_excess, power), jnp.zeros_like(excess))


def box_project(
    values: jax.Array,
    *,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
) -> jax.Array:
    """Project values elementwise onto ``[lower, upper]``.

    Args:
        values: Input array to project.
        lower: Optional lower bound.
        upper: Optional upper bound.

    Returns:
        Array clipped to the active bounds.
    """
    arr = jnp.asarray(values)
    lo = None if lower is None else jnp.asarray(lower, dtype=arr.dtype)
    hi = None if upper is None else jnp.asarray(upper, dtype=arr.dtype)
    if lo is not None:
        arr = jnp.maximum(arr, lo)
    if hi is not None:
        arr = jnp.minimum(arr, hi)
    return arr


def _extract_array(payload: Any, key: str | None) -> jax.Array:
    """Extract a JAX array from either a direct array or a mapping payload."""
    if isinstance(payload, Mapping):
        if key is None:
            raise KeyError("value_key must be set when passing mapping outputs")
        return jnp.asarray(payload[key])
    return jnp.asarray(payload)


def _extract_mask(batch: Any, mask_key: str | None) -> jax.Array | None:
    """Extract an optional mask array from a mapping batch."""
    if mask_key is None or not isinstance(batch, Mapping) or mask_key not in batch:
        return None
    raw_mask = batch[mask_key]
    return None if raw_mask is None else jnp.asarray(raw_mask)


def _masked_mean(values: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Compute a mean over all entries or over active masked entries."""
    if mask is None:
        return jnp.mean(values)
    weights = jnp.asarray(mask, dtype=values.dtype)
    return safe_divide(jnp.sum(values * weights), jnp.sum(weights))


def _interval_metrics(
    excess: jax.Array,
    penalty: jax.Array,
    *,
    weight: float,
    mask: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Compute pure-array interval validation metrics."""
    if mask is not None:
        active = jnp.asarray(mask) > 0
        masked_excess = jnp.where(active, excess, jnp.zeros_like(excess))
        violated = jnp.where(active, (excess > 0.0).astype(excess.dtype), jnp.zeros_like(excess))
        mean_violation = _masked_mean(masked_excess, active)
        violation_rate = _masked_mean(violated, active)
        max_violation = jnp.max(masked_excess)
        loss = jnp.asarray(weight, dtype=penalty.dtype) * _masked_mean(penalty, active)
    else:
        mean_violation = jnp.mean(excess)
        violation_rate = jnp.mean((excess > 0.0).astype(excess.dtype))
        max_violation = jnp.max(excess)
        loss = jnp.asarray(weight, dtype=penalty.dtype) * jnp.mean(penalty)

    return {
        "loss": loss,
        "max_violation": max_violation,
        "mean_violation": mean_violation,
        "violation_rate": violation_rate,
        "is_feasible": (max_violation == 0.0).astype(excess.dtype),
    }


class FlatBottomConstraintExtension(ConstraintExtension):
    """Domain-agnostic flat-bottom interval constraint extension.

    Computes smooth deadband penalties, pure-array validation metrics, and
    optional box projection onto ``[lower - tolerance, upper + tolerance]``.
    Stores no RNG state and emits only JAX arrays for full NNX Tree Mode,
    ``nnx.jit``, ``nnx.vmap``, and ``jax.grad`` compatibility.
    """

    config: FlatBottomConstraintConfig

    def __init__(
        self,
        config: FlatBottomConstraintConfig,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        """Initialize the flat-bottom constraint extension.

        Args:
            config: Flat-bottom constraint configuration.
            rngs: Optional RNG keys (unused; kept for extension API uniformity).

        Raises:
            TypeError: If ``config`` is not a ``FlatBottomConstraintConfig``.
        """
        if not isinstance(config, FlatBottomConstraintConfig):
            raise TypeError(
                f"config must be FlatBottomConstraintConfig, got {type(config).__name__}"
            )
        super().__init__(config, rngs=rngs)

    def _effective_bounds(self) -> tuple[float | None, float | None]:
        """Return effective lower and upper bounds including deadband tolerance."""
        lo = None if self.config.lower is None else self.config.lower - self.config.tolerance
        hi = None if self.config.upper is None else self.config.upper + self.config.tolerance
        return lo, hi

    def __call__(
        self,
        inputs: Any,
        model_outputs: Any,
        **kwargs: Any,
    ) -> dict[str, jax.Array]:
        """Evaluate flat-bottom constraint loss and violation metrics.

        Args:
            inputs: Optional input mapping (may contain ``config.mask_key``).
            model_outputs: Array or mapping containing ``config.value_key``.
            **kwargs: Optional ``mask`` override array.

        Returns:
            Dictionary of scalar JAX array metrics.
        """
        values = _extract_array(model_outputs, self.config.value_key)
        if not self.is_enabled():
            zero = jnp.asarray(0.0, dtype=values.dtype)
            return {
                "loss": zero,
                "max_violation": zero,
                "mean_violation": zero,
                "violation_rate": zero,
                "is_feasible": jnp.asarray(1.0, dtype=values.dtype),
            }
        mask = kwargs.get("mask")
        if mask is None:
            mask = _extract_mask(inputs, self.config.mask_key)
        excess = flat_bottom_excess(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
        )
        penalty = flat_bottom_penalty(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
            power=self.config.power,
        )
        return _interval_metrics(excess, penalty, weight=self.config.weight, mask=mask)

    def loss_fn(
        self,
        batch: dict[str, Any],
        model_outputs: Any,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute the weighted flat-bottom constraint loss.

        Args:
            batch: Batch mapping (may carry ``config.mask_key``).
            model_outputs: Array or mapping containing ``config.value_key``.
            **kwargs: Optional ``mask`` override array.

        Returns:
            Scalar JAX array loss.
        """
        values = _extract_array(model_outputs, self.config.value_key)
        if not self.is_enabled():
            return jnp.asarray(0.0, dtype=values.dtype)
        mask = kwargs.get("mask")
        if mask is None:
            mask = _extract_mask(batch, self.config.mask_key)
        penalty = flat_bottom_penalty(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
            power=self.config.power,
        )
        return jnp.asarray(self.config.weight, dtype=penalty.dtype) * _masked_mean(penalty, mask)

    def validate(self, outputs: Any) -> dict[str, jax.Array]:
        """Validate outputs against the configured flat-bottom interval.

        Args:
            outputs: Array or mapping containing ``config.value_key``.

        Returns:
            Dictionary of scalar JAX array validation metrics.
        """
        return self({}, outputs)

    def project(self, outputs: Any) -> Any:
        """Project outputs onto the feasible flat-bottom interval.

        Args:
            outputs: Array or mapping containing ``config.value_key``.

        Returns:
            Projected array or updated mapping copy when projection is enabled.

        Raises:
            KeyError: If ``outputs`` is a mapping and ``config.value_key`` is ``None``.
        """
        if not self.is_enabled() or not self.config.projection_enabled:
            return outputs
        lo, hi = self._effective_bounds()
        if isinstance(outputs, Mapping):
            key = self.config.value_key
            if key is None:
                raise KeyError("value_key must be set when projecting mapping outputs")
            updated = dict(outputs)
            updated[key] = box_project(jnp.asarray(outputs[key]), lower=lo, upper=hi)
            return updated
        return box_project(jnp.asarray(outputs), lower=lo, upper=hi)


class BoxConstraintExtension(ConstraintExtension):
    """Domain-agnostic box-bound constraint extension.

    Enforces ``[lower, upper]`` box constraints via smooth penalty loss,
    pure-array validation metrics, and hard elementwise projection.
    """

    config: BoxConstraintConfig

    def __init__(
        self,
        config: BoxConstraintConfig,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        """Initialize the box constraint extension.

        Args:
            config: Box constraint configuration.
            rngs: Optional RNG keys (unused; kept for extension API uniformity).

        Raises:
            TypeError: If ``config`` is not a ``BoxConstraintConfig``.
        """
        if not isinstance(config, BoxConstraintConfig):
            raise TypeError(f"config must be BoxConstraintConfig, got {type(config).__name__}")
        super().__init__(config, rngs=rngs)

    def __call__(
        self,
        inputs: Any,
        model_outputs: Any,
        **kwargs: Any,
    ) -> dict[str, jax.Array]:
        """Evaluate box constraint loss and violation metrics.

        Args:
            inputs: Unused input payload.
            model_outputs: Array or mapping containing ``config.value_key``.
            **kwargs: Optional ``mask`` array.

        Returns:
            Dictionary of scalar JAX array metrics.
        """
        del inputs
        values = _extract_array(model_outputs, self.config.value_key)
        if not self.is_enabled():
            zero = jnp.asarray(0.0, dtype=values.dtype)
            return {
                "loss": zero,
                "max_violation": zero,
                "mean_violation": zero,
                "violation_rate": zero,
                "is_feasible": jnp.asarray(1.0, dtype=values.dtype),
            }
        mask = kwargs.get("mask")
        excess = flat_bottom_excess(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
        )
        penalty = flat_bottom_penalty(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
            power=self.config.power,
        )
        return _interval_metrics(excess, penalty, weight=self.config.weight, mask=mask)

    def loss_fn(
        self,
        batch: dict[str, Any],
        model_outputs: Any,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute weighted box constraint violation loss.

        Args:
            batch: Unused batch mapping.
            model_outputs: Array or mapping containing ``config.value_key``.
            **kwargs: Optional ``mask`` array.

        Returns:
            Scalar JAX array loss.
        """
        del batch
        values = _extract_array(model_outputs, self.config.value_key)
        if not self.is_enabled():
            return jnp.asarray(0.0, dtype=values.dtype)
        penalty = flat_bottom_penalty(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
            power=self.config.power,
        )
        return jnp.asarray(self.config.weight, dtype=penalty.dtype) * _masked_mean(
            penalty, kwargs.get("mask")
        )

    def validate(self, outputs: Any) -> dict[str, jax.Array]:
        """Validate outputs against ``[lower, upper]`` bounds.

        Args:
            outputs: Array or mapping containing ``config.value_key``.

        Returns:
            Dictionary of scalar JAX array validation metrics.
        """
        return self({}, outputs)

    def project(self, outputs: Any) -> Any:
        """Project outputs onto ``[lower, upper]``.

        Args:
            outputs: Array or mapping containing ``config.value_key``.

        Returns:
            Projected array or updated mapping copy when projection is enabled.

        Raises:
            KeyError: If ``outputs`` is a mapping and ``config.value_key`` is ``None``.
        """
        if not self.is_enabled() or not self.config.projection_enabled:
            return outputs
        if isinstance(outputs, Mapping):
            key = self.config.value_key
            if key is None:
                raise KeyError("value_key must be set when projecting mapping outputs")
            updated = dict(outputs)
            updated[key] = box_project(
                jnp.asarray(outputs[key]),
                lower=self.config.lower,
                upper=self.config.upper,
            )
            return updated
        return box_project(jnp.asarray(outputs), lower=self.config.lower, upper=self.config.upper)


class PotentialGuidanceExtension(SamplingExtension):
    """Differentiable potential-gradient guidance for sampling loops.

    Modifies score predictions by adding ``guidance_scale * grad_x potential(x)``
    (with optional L2 gradient clipping), supports gradient-ascent post-processing
    steps, and filters samples by finite/thresholded potential values.
    """

    config: PotentialGuidanceConfig

    def __init__(
        self,
        config: PotentialGuidanceConfig,
        *,
        potential_fn: Callable[[jax.Array, dict[str, Any]], jax.Array],
        rngs: nnx.Rngs | None = None,
    ) -> None:
        """Initialize the potential guidance extension.

        Args:
            config: Potential guidance configuration.
            potential_fn: Callable ``(sample, context) -> scalar_potential`` to
                maximize during guided sampling.
            rngs: Optional RNG keys (unused; kept for extension API uniformity).

        Raises:
            TypeError: If ``config`` is not a ``PotentialGuidanceConfig`` or
                ``potential_fn`` is not callable.
        """
        if not isinstance(config, PotentialGuidanceConfig):
            raise TypeError(f"config must be PotentialGuidanceConfig, got {type(config).__name__}")
        if not callable(potential_fn):
            raise TypeError(f"potential_fn must be callable, got {type(potential_fn).__name__}")
        super().__init__(config, rngs=rngs)
        self.potential_fn = potential_fn

    def potential_grad(self, sample: jax.Array, context: dict[str, Any]) -> jax.Array:
        """Compute the (optionally L2-clipped) potential gradient with respect to ``sample``.

        Args:
            sample: Current sample tensor.
            context: Auxiliary conditioning context forwarded to ``potential_fn``.

        Returns:
            Gradient array with the same shape as ``sample``.
        """
        arr = jnp.asarray(sample)
        grad = jax.grad(lambda x: jnp.sum(self.potential_fn(x, context)))(arr)
        clip = self.config.gradient_clip
        if clip is not None:
            if self.config.clip_mode == "global":
                grad_norm = safe_norm(grad.reshape(-1))
            elif grad.ndim > 1:
                grad_norm = safe_norm(grad, axis=-1, keepdims=True)
            else:
                grad_norm = safe_norm(grad)
            clip_val = jnp.asarray(clip, dtype=grad.dtype)
            over = grad_norm > clip_val
            safe_denom = jnp.where(over, grad_norm, clip_val)
            scale = jnp.where(over, safe_divide(clip_val, safe_denom), jnp.ones_like(grad_norm))
            grad = grad * scale
        return grad

    def modify_score(
        self,
        score: jax.Array,
        timestep: jax.Array,
        context: dict[str, Any],
    ) -> jax.Array:
        """Add potential-gradient guidance to a score prediction.

        Args:
            score: Unconditional or conditional score prediction.
            timestep: Current sampling timestep.
            context: Sampling context; reads ``sample`` (defaulting to ``score``)
                and optional ``guidance_weight`` (defaulting to ``1.0``).

        Returns:
            Guided score array with the same shape as ``score``.
        """
        del timestep
        if not self.is_enabled():
            return score
        sample = jnp.asarray(context.get("sample", score))
        grad = self.potential_grad(sample, context)
        step_weight = jnp.asarray(context.get("guidance_weight", 1.0), dtype=score.dtype)
        scale = jnp.asarray(self.config.guidance_scale, dtype=score.dtype) * step_weight
        return score + scale * grad

    def filter_samples(
        self,
        samples: jax.Array,
        context: dict[str, Any],
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate potential validity mask across a batch of samples.

        Args:
            samples: Batch of generated samples with leading batch axis.
            context: Auxiliary context; optionally carries ``min_potential``.

        Returns:
            Tuple ``(samples, validity_mask)`` with float validity mask of shape
            ``(samples.shape[0],)``.
        """
        arr = jnp.asarray(samples)
        if not self.is_enabled():
            return arr, jnp.ones(arr.shape[0], dtype=arr.dtype)
        scores = jax.vmap(lambda x: jnp.sum(self.potential_fn(x, context)))(arr)
        valid = jnp.isfinite(scores)
        if "min_potential" in context and context["min_potential"] is not None:
            valid = valid & (scores >= jnp.asarray(context["min_potential"], dtype=scores.dtype))
        return arr, valid.astype(arr.dtype)

    def post_process_sample(self, sample: jax.Array, context: dict[str, Any]) -> jax.Array:
        """Apply one potential-gradient ascent step when ``step_scale > 0``.

        Args:
            sample: Generated sample tensor.
            context: Auxiliary conditioning context.

        Returns:
            Updated sample tensor.
        """
        arr = jnp.asarray(sample)
        if not self.is_enabled() or self.config.step_scale == 0.0:
            return arr
        grad = self.potential_grad(arr, context)
        step = jnp.asarray(self.config.step_scale * self.config.guidance_scale, dtype=arr.dtype)
        return arr + step * grad


__all__ = [
    "BoxConstraintExtension",
    "FlatBottomConstraintExtension",
    "PotentialGuidanceExtension",
    "box_project",
    "flat_bottom_excess",
    "flat_bottom_penalty",
]
