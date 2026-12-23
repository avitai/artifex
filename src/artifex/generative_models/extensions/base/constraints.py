"""Domain-agnostic constraint and potential-guidance extensions.

Provides pure-JAX interval penalties, box projections, and Tree-Mode-compatible
``ConstraintExtension`` / ``SamplingExtension`` building blocks that domain
packages can compose or subclass without duplicating boundary math.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike
from substrax.math import safe_divide, scaled_norm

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
        loss = _masked_mean(penalty, active)
    else:
        mean_violation = jnp.mean(excess)
        violation_rate = jnp.mean((excess > 0.0).astype(excess.dtype))
        max_violation = jnp.max(excess)
        loss = jnp.mean(penalty)

    return {
        "loss": loss,
        "max_violation": max_violation,
        "mean_violation": mean_violation,
        "violation_rate": violation_rate,
        "is_feasible": (max_violation == 0.0).astype(excess.dtype),
    }


class _IntervalConstraint(ConstraintExtension):
    """Penalty, metrics and projection for an output that should stay in an interval.

    It holds no random state and returns only arrays, so it runs in Flax's tree mode and under
    ``nnx.jit``, ``nnx.vmap`` and ``jax.grad``.
    """

    config: BoxConstraintConfig | FlatBottomConstraintConfig

    def _projection_bounds(self) -> tuple[float | None, float | None]:
        """Return the interval ``project`` clips to."""
        return self.config.lower, self.config.upper

    def _penalty(self, values: jax.Array) -> jax.Array:
        """Return the penalty of each entry."""
        return flat_bottom_penalty(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
            power=self.config.power,
        )

    def __call__(self, inputs: Any, model_outputs: Any, **kwargs: Any) -> dict[str, jax.Array]:
        """Evaluate the penalty and the violation metrics.

        Args:
            inputs: Input mapping, which may hold ``config.mask_key``.
            model_outputs: Array or mapping containing ``config.value_key``.
            **kwargs: Unused.

        Returns:
            Scalar arrays ``loss``, ``max_violation``, ``mean_violation``, ``violation_rate`` and
            ``is_feasible``.
        """
        del kwargs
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
        excess = flat_bottom_excess(
            values,
            lower=self.config.lower,
            upper=self.config.upper,
            tolerance=self.config.tolerance,
        )
        mask = _extract_mask(inputs, self.config.mask_key)
        return _interval_metrics(excess, self._penalty(values), mask=mask)

    def loss_fn(self, batch: dict[str, Any], model_outputs: Any) -> jax.Array:
        """Average the penalty over the entries the mask keeps.

        Args:
            batch: Batch mapping, which may hold ``config.mask_key``.
            model_outputs: Array or mapping containing ``config.value_key``.

        Returns:
            Scalar loss, without the extension's weight.
        """
        values = _extract_array(model_outputs, self.config.value_key)
        if not self.is_enabled():
            return jnp.asarray(0.0, dtype=values.dtype)
        mask = _extract_mask(batch, self.config.mask_key)
        return _masked_mean(self._penalty(values), mask)

    def validate(self, outputs: Any) -> dict[str, jax.Array]:
        """Return the violation metrics of outputs, every entry included.

        Args:
            outputs: Array or mapping containing ``config.value_key``.

        Returns:
            Scalar arrays by metric name.
        """
        return self({}, outputs)

    def project(self, outputs: Any) -> Any:
        """Clip outputs to the interval.

        A mapping needs ``config.value_key``; without one, ``KeyError`` is raised.

        Args:
            outputs: Array or mapping containing ``config.value_key``.

        Returns:
            The clipped array, or a copy of the mapping with it. The outputs themselves when the
            extension or its projection is disabled.
        """
        if not self.is_enabled() or not self.config.projection_enabled:
            return outputs
        lower, upper = self._projection_bounds()
        values = _extract_array(outputs, self.config.value_key)
        projected = box_project(values, lower=lower, upper=upper)
        if isinstance(outputs, Mapping):
            return {**outputs, self.config.value_key: projected}
        return projected


class FlatBottomConstraintExtension(_IntervalConstraint):
    """Keeps an output within ``tolerance`` of an interval, and projects onto that wider one."""

    config: FlatBottomConstraintConfig

    def __init__(self, config: FlatBottomConstraintConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Initialize the flat-bottom constraint extension.

        Args:
            config: Flat-bottom constraint configuration.
            rngs: Unused; every extension's constructor takes it.

        Raises:
            TypeError: If ``config`` is not a ``FlatBottomConstraintConfig``.
        """
        if not isinstance(config, FlatBottomConstraintConfig):
            raise TypeError(
                f"config must be FlatBottomConstraintConfig, got {type(config).__name__}"
            )
        super().__init__(config, rngs=rngs)

    def _projection_bounds(self) -> tuple[float | None, float | None]:
        """Return the interval widened by the tolerance."""
        lower, upper, tolerance = self.config.lower, self.config.upper, self.config.tolerance
        return (
            None if lower is None else lower - tolerance,
            None if upper is None else upper + tolerance,
        )


class BoxConstraintExtension(_IntervalConstraint):
    """Keeps an output in ``[lower, upper]``, and projects onto exactly that."""

    config: BoxConstraintConfig

    def __init__(self, config: BoxConstraintConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Initialize the box constraint extension.

        Args:
            config: Box constraint configuration.
            rngs: Unused; every extension's constructor takes it.

        Raises:
            TypeError: If ``config`` is not a ``BoxConstraintConfig``.
        """
        if not isinstance(config, BoxConstraintConfig):
            raise TypeError(f"config must be BoxConstraintConfig, got {type(config).__name__}")
        super().__init__(config, rngs=rngs)


class Potential(Protocol):
    """A log-potential: one value per sample of a batch, at each sample's timestep."""

    def __call__(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        """Return the log-potential of each sample.

        Args:
            z: Samples with a leading batch axis.
            t: Integer timestep of each sample, shape ``(batch,)``.

        Returns:
            One value per sample, shape ``(batch,)``.
        """
        ...


class PotentialGuidanceExtension(SamplingExtension):
    """Guidance of a sampler by the gradient of a log-potential.

    A diffusion model's ``prediction`` takes the extension as ``potential_guidance`` and adds
    ``w_t * gradient`` to its score (Dhariwal and Nichol 2021, Algorithm 2), with the potential
    evaluated at the state or at the denoiser's clean estimate (``config.evaluated_at``; Chung
    et al. 2023). The weight ``w_t`` is a scalar or a table with one entry per timestep, held
    in a ``nnx.Variable`` so that a new weight compiles nothing. Without a weight table, the
    extension's own steps (``post_process_sample``) use the scalar weight; with one, they use
    its entry at timestep zero. The size of the final ascent step, ``step_scale``, is held the
    same way; without one there is no final step.
    """

    config: PotentialGuidanceConfig

    def __init__(
        self,
        config: PotentialGuidanceConfig,
        *,
        potential: Potential,
        scale: ArrayLike = 1.0,
        step_scale: ArrayLike | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        """Initialize the potential guidance extension.

        Args:
            config: Potential guidance configuration.
            potential: The log-potential to increase, called as ``potential(z, t=t)`` with
                one value per sample. A module keeps its arrays (a measurement, a target, a
                classifier's weights) traced through a compiled sampling loop.
            scale: The weight ``w_t``: a scalar, or a ``(num_timesteps,)`` table read at each
                sample's timestep.
            step_scale: The size of the ascent step ``post_process_sample`` takes on the
                finished samples, a scalar; ``None``, the default, takes no step.
            rngs: Unused; every extension's constructor takes it.

        Raises:
            TypeError: If ``config`` is not a ``PotentialGuidanceConfig`` or ``potential``
                is not callable.
            ValueError: If ``scale`` is neither a scalar nor a one-dimensional table, or
                ``step_scale`` is not a scalar.
        """
        if not isinstance(config, PotentialGuidanceConfig):
            raise TypeError(f"config must be PotentialGuidanceConfig, got {type(config).__name__}")
        if not callable(potential):
            raise TypeError(f"potential must be callable, got {type(potential).__name__}")
        weight = _strongly_typed(scale)
        if weight.ndim > 1:
            raise ValueError(
                f"scale must be a scalar or a (num_timesteps,) table, got shape {weight.shape}"
            )
        step = None if step_scale is None else _strongly_typed(step_scale)
        if step is not None and step.ndim != 0:
            raise ValueError(f"step_scale must be a scalar, got shape {step.shape}")
        super().__init__(config, rngs=rngs)
        self.potential = potential
        self.scale = nnx.Variable(weight)
        self.step_scale = None if step is None else nnx.Variable(step)

    def _values(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        """Evaluate the potential, one value per sample.

        Args:
            z: Samples with a leading batch axis.
            t: Integer timestep of each sample.

        Returns:
            The potential of each sample, shape ``(batch,)``.

        Raises:
            ValueError: If the potential does not return one value per sample.
        """
        values = jnp.asarray(self.potential(z, t=t))
        if values.shape != z.shape[:1]:
            raise ValueError(
                "potential must return one value per sample, shape "
                f"{z.shape[:1]}, got {values.shape}; a value summed over the batch "
                "would couple the samples' gradients"
            )
        return values

    def gradient(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        """The gradient of each sample's potential with respect to that sample, unclipped.

        Args:
            z: Samples with a leading batch axis.
            t: Integer timestep of each sample.

        Returns:
            The gradient, with the shape of ``z``.
        """
        return jax.grad(lambda sample: jnp.sum(self._values(sample, t=t)))(z)

    def clip(self, gradient: jax.Array) -> jax.Array:
        """Scale a gradient onto ``config.gradient_clip`` where its L2 norm exceeds it.

        ``clip_mode="per_element"`` measures the norm along the last axis and ``"global"``
        over the whole array. The scale is one wherever the norm is within the bound, so the
        clip is the identity there, derivatives included.

        Args:
            gradient: The gradient to clip.

        Returns:
            The clipped gradient, with the shape of ``gradient``.
        """
        bound = self.config.gradient_clip
        if bound is None:
            return gradient
        if self.config.clip_mode == "global":
            norm = scaled_norm(gradient.reshape(-1))
        elif gradient.ndim > 1:
            norm = scaled_norm(gradient, axis=-1, keepdims=True)
        else:
            norm = scaled_norm(gradient)
        limit = jnp.asarray(bound, dtype=gradient.dtype)
        over = norm > limit
        denominator = jnp.where(over, norm, limit)
        factor = jnp.where(over, safe_divide(limit, denominator), jnp.ones_like(norm))
        return gradient * factor

    def scale_at(self, t: jax.Array) -> jax.Array:
        """The weight of each sample at its timestep.

        Args:
            t: Integer timestep of each sample, shape ``(batch,)``.

        Returns:
            One weight per sample, shape ``(batch,)``.
        """
        weight = self.scale[...]
        if weight.ndim == 0:
            return jnp.broadcast_to(weight, t.shape)
        return weight[t]

    def filter_samples(self, samples: jax.Array, context: dict[str, Any]) -> jax.Array:
        """Mark samples whose potential is finite and at least ``context["min_potential"]``.

        The potential is evaluated at timestep zero, the finished samples.

        Args:
            samples: Batch of generated samples with leading batch axis.
            context: Auxiliary context; optionally carries ``min_potential``.

        Returns:
            A boolean mask, shape ``(samples.shape[0],)``, true for each sample to keep;
            every sample is kept while the extension is disabled.
        """
        if not self.is_enabled():
            return super().filter_samples(samples, context)
        scores = self._values(samples, t=_finished(samples))
        valid = jnp.isfinite(scores)
        if "min_potential" in context and context["min_potential"] is not None:
            valid = valid & (scores >= jnp.asarray(context["min_potential"], dtype=scores.dtype))
        return valid

    def post_process_sample(self, sample: jax.Array, context: dict[str, Any]) -> jax.Array:
        """Take one clipped ascent step ``step_scale * w_0 * clip(gradient)`` when enabled.

        Args:
            sample: Batch of generated samples with leading batch axis.
            context: Auxiliary context (unused).

        Returns:
            The updated samples.
        """
        del context
        if not self.is_enabled() or self.step_scale is None:
            return sample
        t = _finished(sample)
        size = self.step_scale[...].astype(sample.dtype)
        step = size * self.scale_at(t).astype(sample.dtype)
        step = step.reshape(step.shape + (1,) * (sample.ndim - 1))
        return sample + step * self.clip(self.gradient(sample, t=t))


def _strongly_typed(value: ArrayLike) -> jax.Array:
    """``value`` as an array of its own dtype, never weakly typed.

    A Python number is weakly typed, a different abstract type from a strongly typed array of
    the same dtype, so a weight passed once as each would compile two programs.
    """
    array = jnp.asarray(value)
    return jnp.asarray(array, dtype=array.dtype)


def _finished(samples: jax.Array) -> jax.Array:
    """Timestep zero for each sample of a batch: the samples a sampler returns."""
    return jnp.zeros(samples.shape[:1], dtype=jnp.int32)
