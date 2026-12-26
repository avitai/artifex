"""Diffusion sampling step records, time schedules, and prediction converters.

Implements the schedule and prediction-conversion layer of the model-independent
diffusion sampler (following ``google/hackable_diffusion`` commit ``d8b5ca4``,
HuggingFace ``diffusers``, and ``crowsonkb/k-diffusion``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from substrax.math import safe_divide
from substrax.rng import require_key
from substrax.validation import validate_non_negative_int, validate_positive_int

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.noise_schedule import karras_sigmas, NoiseSchedule
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)


DiscretePredictionType = Literal["epsilon", "x0", "v", "score"]
SigmaPredictionType = Literal["x0", "epsilon", "score", "v"]
TimestepSpacing = Literal["leading", "linspace", "trailing", "quadratic"]
DDPMVarianceType = Literal["fixed_small", "fixed_large", "learned", "learned_range"]
DPMSolverType = Literal["midpoint", "heun"]
InferenceFn = Callable[..., jax.Array]
UpdateConditioningFn = Callable[[Any, "DiffusionStep"], Any]
EarlyStoppingFn = Callable[[jax.Array, "DiffusionStep", "DiffusionStep"], jax.Array]


# --------------------------------------------------------------------------------------
# Batch-independent PRNG helper
# --------------------------------------------------------------------------------------


def sample_batch_normal(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype | Any | None = None,
) -> jax.Array:
    """Draw Gaussian noise so sample ``i`` is identical at batch size 1 and N.

    Folding the batch index into ``key`` via ``jax.random.fold_in`` guarantees
    bitwise batch-size invariance regardless of sample element count parity or
    backend Threefry vectorization.

    Args:
        key: Single JAX PRNG key.
        shape: Target tensor shape ``(batch_size, *sample_shape)`` (or ``()``).
        dtype: Floating output dtype (defaults to JAX's active default float dtype).

    Returns:
        Standard normal array of ``shape`` and ``dtype``.
    """
    key = require_key(key)
    out_dtype = jnp.result_type(float) if dtype is None else jnp.dtype(dtype)
    if len(shape) == 0:
        return jax.random.normal(key, (), dtype=out_dtype)
    batch_size = shape[0]
    sample_shape = shape[1:]
    indices = jnp.arange(batch_size, dtype=jnp.int32)
    sample_keys = jax.vmap(lambda idx: jax.random.fold_in(key, idx))(indices)
    return jax.vmap(
        lambda sample_key: jax.random.normal(sample_key, sample_shape, dtype=out_dtype)
    )(sample_keys)


# --------------------------------------------------------------------------------------
# Step records (registered JAX pytrees)
# --------------------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class StepInfo:
    """Per-step schedule and PRNG metadata produced once before the scan loop.

    Attributes:
        step: Zero-based step index (``int32``).
        time: Current timestep (discrete ``int32`` or continuous/sigma float).
        next_time: Target timestep after this transition (``-1`` for terminal
            discrete steps, ``0.0`` for terminal sigma/flow steps).
        key: Independent per-step JAX PRNG key from a wide ``jax.random.split``,
            or ``None`` when the step draws no randomness (for example deterministic
            ``DDIMStep(eta=0.0)`` or ``finalize`` calls).
    """

    step: jax.Array
    time: jax.Array
    next_time: jax.Array
    key: jax.Array | None
    total_steps: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class DiffusionStep:
    """Carried state of one reverse-diffusion step.

    Attributes:
        xt: Current sample tensor with leading batch axis.
        step_info: The :class:`StepInfo` for this state.
        aux: Auxiliary array dictionary carried by multistep steppers (for example
            ``prev_x0``, ``prev_lambda``, and ``has_prev`` in :class:`DPMSolver2MStep`).
    """

    xt: jax.Array
    step_info: StepInfo
    aux: dict[str, jax.Array] = dataclasses.field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Time schedules
# --------------------------------------------------------------------------------------


@runtime_checkable
class TimeSchedule(Protocol):
    """Protocol for reverse-diffusion time schedules."""

    def all_step_infos(
        self,
        key: jax.Array,
        num_steps: int,
        data_spec: jax.Array,
    ) -> StepInfo:
        """Build stacked :class:`StepInfo` arrays of leading length ``num_steps``."""
        ...


def discrete_timesteps(
    num_train_timesteps: int,
    num_inference_steps: int,
    *,
    spacing: TimestepSpacing = "leading",
    steps_offset: int = 0,
) -> jax.Array:
    """Construct descending integer diffusion timesteps.

    Implements the ``"leading"``, ``"linspace"``, and ``"trailing"`` spacing rules
    of Lin et al. (WACV 2024, Table 2) and HuggingFace ``diffusers``, plus the
    ``"quadratic"`` spacing of Song et al. (ICLR 2021).

    Notes on conventions compared to ``diffusers``:
    - Under ``"leading"`` spacing, if ``steps_offset`` pushes the largest timestep
      past ``num_train_timesteps - 1``, this function raises ``ValueError`` rather
      than silently clamping or overflowing.
    - Under ``"quadratic"`` spacing, integer truncation of the quadratic grid can
      produce duplicate low timesteps when ``num_inference_steps`` is large relative
      to ``num_train_timesteps``; callers needing strictly unique descending indices
      should pass ``custom_timesteps`` on :class:`DiscreteTimeSchedule`.

    Args:
        num_train_timesteps: Total training timesteps ``T``.
        num_inference_steps: Number of inference steps ``1 <= N <= T``.
        spacing: Spacing rule (``"leading"``, ``"linspace"``, ``"trailing"``,
            or ``"quadratic"``).
        steps_offset: Non-negative integer offset added for ``"leading"`` spacing.

    Returns:
        Descending 1D ``int32`` JAX array of shape ``(num_inference_steps,)``.

    Raises:
        ValueError: If parameters are out of range or ``spacing`` is unsupported.
    """
    n_train = validate_positive_int(num_train_timesteps, "num_train_timesteps")
    n_infer = validate_positive_int(num_inference_steps, "num_inference_steps")
    offset = validate_non_negative_int(steps_offset, "steps_offset")
    if n_infer > n_train:
        raise ValueError(
            f"num_inference_steps ({n_infer}) cannot exceed num_train_timesteps ({n_train})"
        )

    if spacing == "linspace":
        steps = np.round(np.linspace(0, n_train - 1, n_infer))[::-1].astype(np.int32)
    elif spacing == "leading":
        step_ratio = n_train // n_infer
        steps = (np.arange(0, n_infer) * step_ratio)[::-1].astype(np.int32) + offset
        if int(steps[0]) >= n_train:
            raise ValueError(
                f"steps_offset ({offset}) pushes leading timestep {int(steps[0])} "
                f"past num_train_timesteps - 1 ({n_train - 1})"
            )
    elif spacing == "trailing":
        step_ratio = n_train / n_infer
        steps = np.round(np.arange(n_train, 0.0, -step_ratio)).astype(np.int32) - 1
    elif spacing == "quadratic":
        seq = np.linspace(0.0, math.sqrt(n_train * 0.8), n_infer) ** 2
        steps = seq.astype(np.int32)[::-1].copy()
    else:
        raise ValueError(
            f"Unsupported spacing {spacing!r}; expected one of "
            "'leading', 'linspace', 'trailing', or 'quadratic'"
        )
    return jnp.asarray(steps, dtype=jnp.int32)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DiscreteTimeSchedule:
    """Descending integer timestep schedule with ``next_time = -1`` at the terminal step.

    Attributes:
        num_train_timesteps: Total training timesteps ``T``.
        spacing: Spacing rule passed to :func:`discrete_timesteps`.
        steps_offset: Integer offset applied under ``"leading"`` spacing.
        custom_timesteps: Optional explicit descending 1D integer timestep sequence.
    """

    num_train_timesteps: int
    spacing: TimestepSpacing = "leading"
    steps_offset: int = 0
    custom_timesteps: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Validate schedule parameters at construction."""
        n_train = validate_positive_int(self.num_train_timesteps, "num_train_timesteps")
        validate_non_negative_int(self.steps_offset, "steps_offset")
        if self.spacing not in ("leading", "linspace", "trailing", "quadratic"):
            raise ValueError(f"Unsupported spacing {self.spacing!r}")
        if self.custom_timesteps is not None:
            if len(self.custom_timesteps) == 0:
                raise ValueError("custom_timesteps cannot be empty")
            for idx, value in enumerate(self.custom_timesteps):
                t_val = validate_non_negative_int(value, f"custom_timesteps[{idx}]")
                if t_val >= n_train:
                    raise ValueError(f"custom_timesteps[{idx}]={t_val} must be < {n_train}")
                if idx > 0 and t_val >= self.custom_timesteps[idx - 1]:
                    raise ValueError("custom_timesteps must be strictly descending")

    def all_step_infos(
        self,
        key: jax.Array,
        num_steps: int,
        data_spec: jax.Array,
    ) -> StepInfo:
        """Build stacked discrete :class:`StepInfo` records."""
        del data_spec
        key = require_key(key)
        n_steps = validate_positive_int(num_steps, "num_steps")
        if self.custom_timesteps is not None:
            if len(self.custom_timesteps) != n_steps:
                raise ValueError(
                    f"custom_timesteps length ({len(self.custom_timesteps)}) "
                    f"must equal num_steps ({n_steps})"
                )
            times = jnp.asarray(self.custom_timesteps, dtype=jnp.int32)
        else:
            times = discrete_timesteps(
                self.num_train_timesteps,
                n_steps,
                spacing=self.spacing,
                steps_offset=self.steps_offset,
            )
        next_times = jnp.concatenate([times[1:], jnp.full((1,), -1, dtype=jnp.int32)])
        return StepInfo(
            step=jnp.arange(n_steps, dtype=jnp.int32),
            time=times,
            next_time=next_times,
            key=jax.random.split(key, n_steps),
            total_steps=jnp.full((n_steps,), n_steps, dtype=jnp.int32),
        )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class KarrasTimeSchedule:
    """Karras et al. (2022) descending sigma grid ending at ``next_time = 0.0``.

    Attributes:
        sigma_min: Smallest positive noise level before the terminal denoise to 0.
        sigma_max: Starting prior noise level.
        rho: Curvature exponent (default ``7.0`` per Karras et al. 2022).
    """

    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0
    num_substeps: int = 1

    def __post_init__(self) -> None:
        """Validate sigma bounds, curvature exponent, and substep count."""
        if self.sigma_min <= 0.0 or self.sigma_max <= self.sigma_min:
            raise ValueError(
                f"Expected 0 < sigma_min < sigma_max, got {self.sigma_min}, {self.sigma_max}"
            )
        if self.rho <= 0.0:
            raise ValueError(f"rho must be positive, got {self.rho}")
        if self.num_substeps not in (1, 2):
            raise ValueError(f"num_substeps must be 1 or 2, got {self.num_substeps}")

    def all_step_infos(
        self,
        key: jax.Array,
        num_steps: int,
        data_spec: jax.Array,
    ) -> StepInfo:
        """Build stacked Karras sigma :class:`StepInfo` records.

        When ``num_substeps == 2`` (for second-order :class:`EDMHeunStep`), ``num_steps``
        is the total number of model evaluations ``2 * M - 1`` (odd) across ``M`` sigma
        levels: ``M - 1`` predictor/corrector pairs plus one final Euler denoise to ``0``.
        ``total_steps`` records ``M`` (the interval count ``len(sigmas) - 1`` used for
        stochastic churn ``gamma``).
        """
        key = require_key(key)
        n_steps = validate_positive_int(num_steps, "num_steps")
        dtype = data_spec.dtype
        if self.num_substeps == 2:
            if n_steps % 2 != 1:
                raise ValueError(
                    f"KarrasTimeSchedule(num_substeps=2) requires odd num_steps = 2*M - 1 "
                    f"(M - 1 Heun pairs plus 1 final Euler step), got {n_steps}"
                )
            n_intervals = (n_steps + 1) // 2
        else:
            n_intervals = n_steps

        if n_intervals == 1:
            sigmas = jnp.asarray([self.sigma_max], dtype=dtype)
        else:
            sigmas = karras_sigmas(
                n_intervals,
                sigma_min=self.sigma_min,
                sigma_max=self.sigma_max,
                rho=self.rho,
                dtype=dtype,
            )
        interval_keys = jax.random.split(key, n_intervals)
        if self.num_substeps == 2 and n_intervals > 1:
            pred_times = sigmas[:-1]
            corr_times = sigmas[1:]
            times = jnp.concatenate(
                [jnp.stack([pred_times, corr_times], axis=1).reshape((-1,)), sigmas[-1:]]
            )
            next_times = jnp.concatenate(
                [
                    jnp.stack([corr_times, corr_times], axis=1).reshape((-1,)),
                    jnp.zeros((1,), dtype=dtype),
                ]
            )
            keys = jnp.concatenate(
                [jnp.repeat(interval_keys[:-1], 2, axis=0), interval_keys[-1:]], axis=0
            )
        else:
            times = sigmas
            next_times = jnp.concatenate([sigmas[1:], jnp.zeros((1,), dtype=dtype)])
            keys = interval_keys
        return StepInfo(
            step=jnp.arange(n_steps, dtype=jnp.int32),
            time=times,
            next_time=next_times,
            key=keys,
            total_steps=jnp.full((n_steps,), n_intervals, dtype=jnp.int32),
        )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class ContinuousTimeSchedule:
    """Uniform continuous time grid from ``t_start`` to ``t_end``.

    Attributes:
        t_start: Starting time of the integration (e.g. ``1.0`` or ``0.0``).
        t_end: Terminal time of the integration (e.g. ``0.0`` or ``1.0``).
    """

    t_start: float = 1.0
    t_end: float = 0.0

    def all_step_infos(
        self,
        key: jax.Array,
        num_steps: int,
        data_spec: jax.Array,
    ) -> StepInfo:
        """Build stacked uniform continuous :class:`StepInfo` records."""
        key = require_key(key)
        n_steps = validate_positive_int(num_steps, "num_steps")
        dtype = data_spec.dtype
        grid = jnp.linspace(self.t_start, self.t_end, n_steps + 1, dtype=dtype)
        return StepInfo(
            step=jnp.arange(n_steps, dtype=jnp.int32),
            time=grid[:-1],
            next_time=grid[1:],
            key=jax.random.split(key, n_steps),
            total_steps=jnp.full((n_steps,), n_steps, dtype=jnp.int32),
        )


# --------------------------------------------------------------------------------------
# Prediction conversion, input scaling, and CFG inference wrapper
# --------------------------------------------------------------------------------------


def _broadcast_time(time: jax.Array, batch_size: int) -> jax.Array:
    """Broadcast a scalar or 1D time value to shape ``(batch_size,)``."""
    t = jnp.asarray(time)
    if t.ndim == 0:
        return jnp.full((batch_size,), t, dtype=t.dtype)
    if t.shape[0] == 1 and batch_size > 1:
        return jnp.broadcast_to(t, (batch_size,))
    return t


def scale_sigma_model_input(
    x: jax.Array,
    sigma: jax.Array,
    *,
    sigma_data: float | None = None,
) -> jax.Array:
    """Scale noisy input ``x`` by ``1 / sqrt(sigma^2 + c^2)`` for sigma-space models.

    When ``sigma_data is None`` uses ``c = 1.0`` (HuggingFace ``diffusers``
    ``EulerDiscreteScheduler.scale_model_input``); when ``sigma_data`` is provided,
    uses Karras et al. (2022, Table 1) ``c_in(sigma) = 1 / sqrt(sigma^2 + sigma_data^2)``.

    Args:
        x: Noisy sample tensor.
        sigma: Noise level scalar or per-sample array.
        sigma_data: Optional data standard deviation.

    Returns:
        Scaled model input matching ``x.shape`` and ``x.dtype``.
    """
    dtype = x.dtype
    s = expand_dims_to_match(jnp.asarray(sigma, dtype=dtype), x.ndim)
    c_sq = jnp.asarray(1.0 if sigma_data is None else sigma_data**2, dtype=dtype)
    return x * jax.lax.rsqrt(s * s + c_sq)


def make_scaled_sigma_inference_fn(
    inference_fn: InferenceFn,
    *,
    sigma_data: float | None = None,
) -> InferenceFn:
    """Wrap a sigma-space inference function with ``scale_sigma_model_input`` outside steppers.

    Args:
        inference_fn: Base callable ``(xt, sigma, conditioning=...) -> prediction``.
        sigma_data: Optional data standard deviation (``None`` uses ``c = 1.0``).

    Returns:
        Wrapped inference function scaling ``xt`` by ``1 / sqrt(sigma^2 + c^2)``.
    """

    def scaled_inference_fn(
        xt: jax.Array,
        time: jax.Array,
        *,
        conditioning: Any | None = None,
    ) -> jax.Array:
        scaled_x = scale_sigma_model_input(xt, time, sigma_data=sigma_data)
        return inference_fn(scaled_x, time, conditioning=conditioning)

    return scaled_inference_fn


def convert_discrete_prediction(  # noqa: PLR0913 - distinct domain inputs (output, xt, t, schedule, parameterization, projection)
    model_output: jax.Array,
    xt: jax.Array,
    t: jax.Array,
    noise_schedule: NoiseSchedule,
    *,
    prediction_type: DiscretePredictionType = "epsilon",
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Convert raw discrete-schedule model output to ``(pred_x0, pred_eps)``.

    Supports ``"epsilon"``, ``"x0"``, ``"v"``, and ``"score"`` parameterizations,
    applies optional ``x0_projection``, and re-derives ``pred_eps`` from the
    projected clean estimate so ``xt == alpha * pred_x0 + sigma * pred_eps``.

    Args:
        model_output: Raw model prediction matching ``xt.shape``.
        xt: Current noisy state.
        t: Integer timestep scalar or per-sample array.
        noise_schedule: Shared :class:`NoiseSchedule`.
        prediction_type: Model parameterization.
        x0_projection: Optional clean-estimate projection or projector callable.

    Returns:
        Tuple ``(pred_x0, pred_eps)`` in ``xt.dtype``.
    """
    dtype = xt.dtype
    t_idx = jnp.asarray(t, dtype=jnp.int32)
    pred_x0, pred_eps = noise_schedule.convert_predictions(
        model_output, xt, t_idx, prediction_type=prediction_type
    )
    if x0_projection is not None:
        t_proj = _broadcast_time(t_idx, xt.shape[0]) if xt.ndim >= 1 else t_idx
        pred_x0 = project_clean_estimate(
            pred_x0,
            x0_projection,
            t=t_proj,
            alpha=noise_schedule.sqrt_alphas_cumprod[t_proj].astype(dtype),
            sigma=noise_schedule.sqrt_one_minus_alphas_cumprod[t_proj].astype(dtype),
        )
        sqrt_alpha = expand_dims_to_match(
            noise_schedule.sqrt_alphas_cumprod[t_idx].astype(dtype), xt.ndim
        )
        sqrt_one_minus = expand_dims_to_match(
            noise_schedule.sqrt_one_minus_alphas_cumprod[t_idx].astype(dtype), xt.ndim
        )
        pred_eps = safe_divide(xt - sqrt_alpha * pred_x0, sqrt_one_minus)
    return pred_x0, pred_eps


def convert_sigma_prediction(
    model_output: jax.Array,
    xt: jax.Array,
    sigma: jax.Array,
    *,
    prediction_type: SigmaPredictionType = "x0",
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Convert raw sigma-space model output to the clean estimate ``denoised`` (``x0``).

    Args:
        model_output: Raw model prediction matching ``xt.shape``.
        xt: Current noisy state ``x0 + sigma * eps``.
        sigma: Current noise level scalar or per-sample array.
        prediction_type: Model parameterization (``"x0"``, ``"epsilon"``, ``"score"``, ``"v"``).
        x0_projection: Optional clean-estimate projection or projector callable.

    Returns:
        Predicted clean sample ``denoised`` in ``xt.dtype``.

    Raises:
        ValueError: If ``prediction_type`` is unsupported.
    """
    dtype = xt.dtype
    s_raw = jnp.asarray(sigma, dtype=dtype)
    s = expand_dims_to_match(s_raw, xt.ndim)
    out = model_output.astype(dtype)

    if prediction_type == "x0":
        denoised = out
    elif prediction_type == "epsilon":
        denoised = xt - s * out
    elif prediction_type == "score":
        denoised = xt + (s * s) * out
    elif prediction_type == "v":
        # Variance-preserving v = sqrt(abar) * eps - sqrt(1 - abar) * x0 in sigma space
        # (sigma = sqrt((1 - abar) / abar)): c_skip = 1 / (1 + sigma^2),
        # c_out = -sigma / sqrt(1 + sigma^2), matching diffusers and k-diffusion VDenoiser.
        s_sq_plus_one = s * s + jnp.ones((), dtype=dtype)
        denoised = xt / s_sq_plus_one - (s * jax.lax.rsqrt(s_sq_plus_one)) * out
    else:
        raise ValueError(
            f"Unsupported sigma prediction_type {prediction_type!r}; expected one of "
            "'x0', 'epsilon', 'score', or 'v'"
        )

    if x0_projection is not None:
        s_proj = _broadcast_time(s_raw, xt.shape[0]) if xt.ndim >= 1 else s_raw
        denoised = project_clean_estimate(
            denoised,
            x0_projection,
            t=None,
            alpha=jnp.ones_like(s_proj),
            sigma=s_proj,
        )
    return denoised


def make_cfg_inference_fn(
    inference_fn: InferenceFn,
    guidance: ClassifierFreeGuidance,
    *,
    limited_interval: tuple[float, float] | None = None,
) -> InferenceFn:
    """Wrap an inference function with classifier-free guidance outside the stepper.

    Uses :class:`ClassifierFreeGuidance` (``u + s * (c - u)`` in one doubled-batch
    forward pass). When ``limited_interval = (t_low, t_high)`` is supplied (Kynkaan-
    niemi et al., NeurIPS 2024), guidance is active only for ``t_low <= time <= t_high``
    and falls back to scale ``1.0`` (pure conditional prediction) outside the interval.

    Args:
        inference_fn: Base callable ``(xt, time, conditioning=...) -> prediction``.
        guidance: :class:`ClassifierFreeGuidance` holding unconditional input and scale.
        limited_interval: Optional ``(t_low, t_high)`` inclusive guidance window.

    Returns:
        Guided inference function with the same signature.

    Raises:
        ValueError: If ``limited_interval`` has ``t_low > t_high``.
    """
    if limited_interval is not None and limited_interval[0] > limited_interval[1]:
        raise ValueError(f"limited_interval must satisfy t_low <= t_high, got {limited_interval}")

    def guided_inference_fn(
        xt: jax.Array,
        time: jax.Array,
        *,
        conditioning: Any | None = None,
    ) -> jax.Array:
        if conditioning is None:
            return inference_fn(xt, time, conditioning=None)
        active_guidance = guidance
        if limited_interval is not None:
            t_low, t_high = limited_interval
            t_arr = jnp.asarray(time)
            in_window = (t_arr >= t_low) & (t_arr <= t_high)
            scale_arr = jnp.asarray(guidance.scale, dtype=xt.dtype)
            gated_scale = jnp.where(in_window, scale_arr, jnp.ones_like(scale_arr))
            active_guidance = ClassifierFreeGuidance(
                unconditional_conditioning=guidance.unconditional_conditioning,
                scale=gated_scale,
            )
        return active_guidance(
            lambda x_in, t_in, *, conditioning: inference_fn(x_in, t_in, conditioning=conditioning),
            xt,
            time,
            conditioning=conditioning,
        )

    return guided_inference_fn
