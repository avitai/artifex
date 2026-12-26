"""Model-independent diffusion sampler steppers (DDPM, DDIM, EDM, DPM-Solver++, Flow).

Each stepper implements :class:`SamplerStep` (``initialize``, ``update``,
``finalize``) independently of any model class. Step mathematics follow
HuggingFace ``diffusers`` (Apache-2.0), ``crowsonkb/k-diffusion`` (MIT),
and ``openai/improved-diffusion`` (MIT).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from substrax.math import safe_divide, safe_sqrt

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.noise_schedule import NoiseSchedule
from artifex.generative_models.core.sampling.diffusion.schedules import (
    convert_discrete_prediction,
    convert_sigma_prediction,
    DDPMVarianceType,
    DiffusionStep,
    DiscretePredictionType,
    DPMSolverType,
    sample_batch_normal,
    SigmaPredictionType,
    StepInfo,
)
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)


# --------------------------------------------------------------------------------------
# Stepper protocol & discrete schedule extraction helper
# --------------------------------------------------------------------------------------


def _require_step_key(key: jax.Array | None, stepper_name: str) -> jax.Array:
    """Require a non-``None`` PRNG key on a stochastic transition."""
    if key is None:
        raise ValueError(
            f"{stepper_name} requires a non-None StepInfo.key for stochastic transitions"
        )
    return key


@runtime_checkable
class SamplerStep(Protocol):
    """Protocol for swappable reverse-diffusion steppers."""

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Initialize carry state before the scan loop."""
        ...

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Advance state by one intermediate step."""
        ...

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Perform the terminal step (no stochastic noise injection)."""
        ...


def _validate_zero_snr_prediction_type(
    noise_schedule: NoiseSchedule | None,
    prediction_type: DiscretePredictionType,
) -> None:
    """Reject epsilon prediction under zero terminal SNR (sqrt(abar_{T-1}) == 0)."""
    if (
        noise_schedule is not None
        and noise_schedule.config.rescale_betas_zero_snr
        and prediction_type == "epsilon"
    ):
        raise ValueError(
            "Zero terminal SNR (rescale_betas_zero_snr=True) is incompatible with "
            "prediction_type='epsilon' because sqrt(alphas_cumprod[-1]) == 0 causes "
            "division by zero at t = T - 1; use prediction_type='v' or 'x0' "
            "(Lin et al., WACV 2024)."
        )


def _discrete_step_ratios(
    noise_schedule: NoiseSchedule,
    t_idx: jax.Array,
    t_prev: jax.Array,
    ndim: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Compute cancellation-free ``(current_alpha_t, current_beta_t)`` for ``t -> t_prev``.

    Uses Dekker (1971) compensated ``(hi, lo)`` float32 ``log_alphas_cumprod`` tables
    so ``1 - abar_t / abar_prev = -expm1((hi_t - hi_prev) + (lo_t - lo_prev))`` stays
    accurate to ~2 u across all strides and schedules in pure float32.
    """
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    t_prev_idx = jnp.asarray(t_prev, dtype=jnp.int32)
    clamped = jnp.maximum(t_prev_idx, 0)
    is_terminal = expand_dims_to_match(t_prev_idx < 0, ndim)

    alpha_t = expand_dims_to_match(noise_schedule.alphas_cumprod[t_idx].astype(dtype), ndim)
    alpha_prev = jnp.where(
        is_terminal,
        one,
        expand_dims_to_match(noise_schedule.alphas_cumprod[clamped].astype(dtype), ndim),
    )
    hi_t = expand_dims_to_match(noise_schedule.log_alphas_cumprod[t_idx].astype(dtype), ndim)
    lo_t = expand_dims_to_match(noise_schedule.log_alphas_cumprod_lo[t_idx].astype(dtype), ndim)
    hi_prev = jnp.where(
        is_terminal,
        zero,
        expand_dims_to_match(noise_schedule.log_alphas_cumprod[clamped].astype(dtype), ndim),
    )
    lo_prev = jnp.where(
        is_terminal,
        zero,
        expand_dims_to_match(noise_schedule.log_alphas_cumprod_lo[clamped].astype(dtype), ndim),
    )

    is_zero_t = alpha_t <= zero
    is_zero_prev = alpha_prev <= zero
    safe_log_ratio = jnp.where(is_zero_t | is_zero_prev, zero, (hi_t - hi_prev) + (lo_t - lo_prev))
    current_alpha_t = jnp.where(
        is_zero_t, zero, jnp.where(is_zero_prev, one, jnp.exp(safe_log_ratio))
    )
    current_beta_t = jnp.where(
        is_zero_t,
        one,
        jnp.where(is_zero_prev, zero, jnp.maximum(-jnp.expm1(safe_log_ratio), zero)),
    )
    return current_alpha_t, current_beta_t


def _discrete_prev_terms(
    noise_schedule: NoiseSchedule,
    t_prev: jax.Array,
    ndim: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Extract ``(alpha_prev, one_minus_prev, sqrt_alpha_prev, sqrt_one_minus_prev)``.

    For ``t_prev < 0`` (the clean terminal state), returns ``(1, 0, 1, 0)``.
    """
    t_prev_idx = jnp.asarray(t_prev, dtype=jnp.int32)
    clamped = jnp.maximum(t_prev_idx, 0)
    is_terminal = expand_dims_to_match(t_prev_idx < 0, ndim)
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)

    alpha_prev = jnp.where(
        is_terminal,
        one,
        expand_dims_to_match(noise_schedule.alphas_cumprod[clamped].astype(dtype), ndim),
    )
    one_minus_prev = jnp.where(
        is_terminal,
        zero,
        expand_dims_to_match(noise_schedule.one_minus_alphas_cumprod[clamped].astype(dtype), ndim),
    )
    sqrt_alpha_prev = jnp.where(
        is_terminal,
        one,
        expand_dims_to_match(noise_schedule.sqrt_alphas_cumprod[clamped].astype(dtype), ndim),
    )
    sqrt_one_minus_prev = jnp.where(
        is_terminal,
        zero,
        expand_dims_to_match(
            noise_schedule.sqrt_one_minus_alphas_cumprod[clamped].astype(dtype), ndim
        ),
    )
    return alpha_prev, one_minus_prev, sqrt_alpha_prev, sqrt_one_minus_prev


# --------------------------------------------------------------------------------------
# Concrete steppers
# --------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DDPMStep:
    """Ancestral DDPM reverse transition with strided and learned-variance support.

    Supports ``fixed_small``, ``fixed_large``, ``learned`` (predicted log-variance,
    following Nichol & Dhariwal / ``openai/improved-diffusion`` rather than raw
    variance as in ``diffusers``), and ``learned_range`` posterior variances. Uses
    float64-derived compensated log tables so pure float32 stays accurate across all
    timesteps and strides.

    Notes on conventions compared to ``diffusers``:
    - ``finalize`` never adds stochastic noise on the terminal step.
    - ``variance_type="learned"`` interprets the extra channels as log-variance
      (``exp(0.5 * pred_var)``), following ``improved-diffusion``.
    """

    noise_schedule: NoiseSchedule
    prediction_type: DiscretePredictionType = "epsilon"
    variance_type: DDPMVarianceType = "fixed_small"
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None
    temperature: float = 1.0

    def __post_init__(self) -> None:
        """Validate variance type, temperature, and zero-SNR compatibility."""
        if self.variance_type not in ("fixed_small", "fixed_large", "learned", "learned_range"):
            raise ValueError(f"Unsupported variance_type {self.variance_type!r}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {self.temperature}")
        _validate_zero_snr_prediction_type(self.noise_schedule, self.prediction_type)

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial :class:`DiffusionStep`."""
        return DiffusionStep(xt=initial_noise, step_info=first_step_info)

    def _split_predicted_variance(
        self,
        prediction: jax.Array,
        xt: jax.Array,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Split doubled channel outputs into ``(prediction, predicted_variance)``."""
        if self.variance_type in ("learned", "learned_range") and (
            prediction.shape[-1] == xt.shape[-1] * 2
        ):
            pred, pred_var = jnp.split(prediction, 2, axis=-1)
            return pred, pred_var
        return prediction, None

    def _posterior_std(  # noqa: PLR0913  # schedule variance inputs + unit-stride shortcut
        self,
        t_idx: jax.Array,
        is_unit_stride: jax.Array,
        one_minus_alpha_t: jax.Array,
        one_minus_alpha_prev: jax.Array,
        current_beta_t: jax.Array,
        predicted_variance: jax.Array | None,
        dtype: jnp.dtype,
    ) -> jax.Array:
        """Compute posterior standard deviation for the configured ``variance_type``."""
        clip_min = jnp.asarray(max(self.noise_schedule.clip_min, 1e-20), dtype=dtype)
        strided_small = safe_divide(
            one_minus_alpha_prev * current_beta_t, one_minus_alpha_t, fill_value=0.0
        )
        unit_small = expand_dims_to_match(
            self.noise_schedule.posterior_variance[t_idx].astype(dtype), is_unit_stride.ndim
        )
        fixed_small = jnp.maximum(jnp.where(is_unit_stride, unit_small, strided_small), clip_min)
        unit_large = expand_dims_to_match(
            self.noise_schedule.betas[t_idx].astype(dtype), is_unit_stride.ndim
        )
        fixed_large = jnp.maximum(jnp.where(is_unit_stride, unit_large, current_beta_t), clip_min)
        if self.variance_type == "fixed_small":
            return safe_sqrt(fixed_small)
        if self.variance_type == "fixed_large":
            return safe_sqrt(fixed_large)
        if predicted_variance is None:
            raise ValueError(
                f"variance_type={self.variance_type!r} requires model output with "
                "2x trailing channels"
            )
        if self.variance_type == "learned":
            return jnp.exp(jnp.asarray(0.5, dtype=dtype) * predicted_variance.astype(dtype))
        min_log = jnp.log(fixed_small)
        max_log = jnp.log(fixed_large)
        frac = (predicted_variance.astype(dtype) + jnp.ones((), dtype=dtype)) * jnp.asarray(
            0.5, dtype=dtype
        )
        log_var = frac * max_log + (jnp.ones((), dtype=dtype) - frac) * min_log
        return jnp.exp(jnp.asarray(0.5, dtype=dtype) * log_var)

    def _step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
        *,
        stochastic: bool,
        noise: jax.Array | None = None,
    ) -> DiffusionStep:
        """Compute one DDPM reverse transition from ``current_step.step_info.time``."""
        xt = current_step.xt
        dtype = xt.dtype
        t_idx = jnp.asarray(current_step.step_info.time, dtype=jnp.int32)
        t_prev = jnp.asarray(current_step.step_info.next_time, dtype=jnp.int32)
        pred_raw, pred_var = self._split_predicted_variance(prediction, xt)

        pred_x0, _ = convert_discrete_prediction(
            pred_raw,
            xt,
            t_idx,
            self.noise_schedule,
            prediction_type=self.prediction_type,
            x0_projection=self.x0_projection,
        )

        one_minus_alpha_t = expand_dims_to_match(
            self.noise_schedule.one_minus_alphas_cumprod[t_idx].astype(dtype), xt.ndim
        )
        _, one_minus_prev, sqrt_alpha_prev, _ = _discrete_prev_terms(
            self.noise_schedule, t_prev, xt.ndim, dtype
        )
        current_alpha_t, current_beta_t = _discrete_step_ratios(
            self.noise_schedule, t_idx, t_prev, xt.ndim, dtype
        )

        strided_coef1 = safe_divide(
            sqrt_alpha_prev * current_beta_t, one_minus_alpha_t, fill_value=1.0
        )
        strided_coef2 = safe_divide(
            safe_sqrt(current_alpha_t) * one_minus_prev, one_minus_alpha_t, fill_value=0.0
        )
        is_unit_stride = expand_dims_to_match(t_prev == (t_idx - jnp.int32(1)), xt.ndim)
        sched_coef1 = expand_dims_to_match(
            self.noise_schedule.posterior_mean_coef1[t_idx].astype(dtype), xt.ndim
        )
        sched_coef2 = expand_dims_to_match(
            self.noise_schedule.posterior_mean_coef2[t_idx].astype(dtype), xt.ndim
        )
        coef1 = jnp.where(is_unit_stride, sched_coef1, strided_coef1)
        coef2 = jnp.where(is_unit_stride, sched_coef2, strided_coef2)
        mean = coef1 * pred_x0 + coef2 * xt

        if not stochastic or self.temperature == 0.0:
            return DiffusionStep(xt=mean, step_info=next_step_info)

        std = self._posterior_std(
            t_idx,
            is_unit_stride,
            one_minus_alpha_t,
            one_minus_prev,
            current_beta_t,
            pred_var,
            dtype,
        )
        draw = (
            sample_batch_normal(
                _require_step_key(current_step.step_info.key, "DDPMStep"), xt.shape, dtype
            )
            if noise is None
            else noise.astype(dtype)
        )
        is_noisy = expand_dims_to_match(t_prev >= 0, xt.ndim)
        temp = jnp.asarray(self.temperature, dtype=dtype)
        next_xt = mean + jnp.where(is_noisy, temp * std * draw, jnp.zeros_like(mean))
        return DiffusionStep(xt=next_xt, step_info=next_step_info)

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take one stochastic DDPM step."""
        return self._step(prediction, current_step, next_step_info, stochastic=True)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take the terminal DDPM step without adding noise."""
        return self._step(prediction, current_step, last_step_info, stochastic=False)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DDIMStep:
    """Singularity- and cancellation-safe DDIM reverse transition (Song et al., ICLR 2021).

    ``eta = 0.0`` gives deterministic implicit ODE steps; ``eta = 1.0`` at consecutive
    timesteps matches the DDPM posterior distribution. Uses compensated float32 log
    differences and exact algebraic factorization of ``(1 - alpha_prev) - sigma_t^2`` to
    eliminate catastrophic cancellation near both ends of the schedule.

    Note on convention compared to ``diffusers``: each step transitions directly to
    ``current_step.step_info.next_time`` from the active schedule rather than assuming
    uniform ``t - T // N`` spacing.
    """

    noise_schedule: NoiseSchedule
    eta: float = 0.0
    prediction_type: DiscretePredictionType = "epsilon"
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None
    temperature: float = 1.0

    def __post_init__(self) -> None:
        """Validate eta, temperature, and zero-SNR compatibility."""
        if not 0.0 <= self.eta <= 1.0:
            raise ValueError(f"eta must be in [0, 1], got {self.eta}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {self.temperature}")
        _validate_zero_snr_prediction_type(self.noise_schedule, self.prediction_type)

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial :class:`DiffusionStep`."""
        return DiffusionStep(xt=initial_noise, step_info=first_step_info)

    def _step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
        *,
        stochastic: bool,
        noise: jax.Array | None = None,
    ) -> DiffusionStep:
        """Compute one DDIM transition from ``t`` to ``t_prev``."""
        xt = current_step.xt
        dtype = xt.dtype
        t_idx = jnp.asarray(current_step.step_info.time, dtype=jnp.int32)
        t_prev = jnp.asarray(current_step.step_info.next_time, dtype=jnp.int32)

        pred_x0, pred_eps = convert_discrete_prediction(
            prediction,
            xt,
            t_idx,
            self.noise_schedule,
            prediction_type=self.prediction_type,
            x0_projection=self.x0_projection,
        )
        alpha_prev, one_minus_prev, sqrt_alpha_prev, sqrt_one_minus_prev = _discrete_prev_terms(
            self.noise_schedule, t_prev, xt.ndim, dtype
        )

        if self.eta == 0.0:
            next_xt = sqrt_alpha_prev * pred_x0 + sqrt_one_minus_prev * pred_eps
            return DiffusionStep(xt=next_xt, step_info=next_step_info)

        one_minus_alpha_t = expand_dims_to_match(
            self.noise_schedule.one_minus_alphas_cumprod[t_idx].astype(dtype), xt.ndim
        )
        ratio_prev = jnp.maximum(safe_divide(one_minus_prev, one_minus_alpha_t), 0.0)
        current_alpha_t, ratio_step = _discrete_step_ratios(
            self.noise_schedule, t_idx, t_prev, xt.ndim, dtype
        )
        is_unit_stride = expand_dims_to_match(t_prev == (t_idx - jnp.int32(1)), xt.ndim)
        unit_post_var = expand_dims_to_match(
            self.noise_schedule.posterior_variance[t_idx].astype(dtype), xt.ndim
        )
        post_var = jnp.where(is_unit_stride, unit_post_var, ratio_prev * ratio_step)
        eta_arr = jnp.asarray(self.eta, dtype=dtype)
        sigma_t = eta_arr * safe_sqrt(jnp.maximum(post_var, 0.0))

        one = jnp.ones((), dtype=dtype)
        dir_factor = (one - eta_arr) * (one + eta_arr) + (eta_arr * eta_arr) * (
            current_alpha_t * ratio_prev
        )
        dir_coeff = safe_sqrt(jnp.maximum(one_minus_prev * dir_factor, 0.0))
        mean = sqrt_alpha_prev * pred_x0 + dir_coeff * pred_eps

        if not stochastic or self.temperature == 0.0:
            return DiffusionStep(xt=mean, step_info=next_step_info)

        draw = (
            sample_batch_normal(
                _require_step_key(current_step.step_info.key, "DDIMStep"), xt.shape, dtype
            )
            if noise is None
            else noise.astype(dtype)
        )
        is_noisy = expand_dims_to_match(t_prev >= 0, xt.ndim)
        temp = jnp.asarray(self.temperature, dtype=dtype)
        next_xt = mean + jnp.where(is_noisy, temp * sigma_t * draw, jnp.zeros_like(mean))
        return DiffusionStep(xt=next_xt, step_info=next_step_info)

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take one DDIM step."""
        return self._step(prediction, current_step, next_step_info, stochastic=True)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take the terminal DDIM step without adding noise."""
        return self._step(prediction, current_step, last_step_info, stochastic=False)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class EDMEulerStep:
    """First-order EDM Euler stepper with optional stochastic churn (Karras et al., 2022).

    Matches ``crowsonkb/k-diffusion`` ``sample_euler`` (MIT). Reads the sigma interval
    count for churn ``gamma`` from ``step_info.total_steps`` (populated by
    :class:`KarrasTimeSchedule`). Model-input scaling lives outside the stepper via
    :func:`make_scaled_sigma_inference_fn`.
    """

    s_churn: float = 0.0
    s_tmin: float = 0.0
    s_tmax: float = math.inf
    s_noise: float = 1.0
    prediction_type: SigmaPredictionType = "x0"
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None

    def __post_init__(self) -> None:
        """Validate churn and noise parameters."""
        if self.s_churn < 0.0:
            raise ValueError(f"s_churn must be non-negative, got {self.s_churn}")
        if self.s_noise < 0.0:
            raise ValueError(f"s_noise must be non-negative, got {self.s_noise}")

    def _apply_churn(
        self,
        xt: jax.Array,
        sigma: jax.Array,
        key: jax.Array | None,
        total_steps: jax.Array | None = None,
        *,
        noise: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Apply Karras et al. (2022) Algorithm 2 stochastic churn before model evaluation."""
        dtype = xt.dtype
        s = jnp.asarray(sigma, dtype=dtype)
        if self.s_churn == 0.0:
            return xt, s
        n_intervals = (
            jnp.ones((), dtype=dtype)
            if total_steps is None
            else jnp.maximum(jnp.asarray(total_steps, dtype=dtype), jnp.ones((), dtype=dtype))
        )
        gamma_cap = jnp.asarray(math.sqrt(2.0) - 1.0, dtype=dtype)
        gamma_val = jnp.minimum(jnp.asarray(self.s_churn, dtype=dtype) / n_intervals, gamma_cap)
        in_window = (s >= self.s_tmin) & (s <= self.s_tmax)
        gamma = jnp.where(in_window, gamma_val, jnp.zeros((), dtype=dtype))
        sigma_hat = s * (jnp.ones((), dtype=dtype) + gamma)
        # Carry gamma directly: sqrt(sigma_hat^2 - s^2) == s * sqrt(gamma * (2 + gamma)),
        # eliminating float32 cancellation from (sigma_hat - s) at small gamma.
        noise_scale = s * safe_sqrt(gamma * (jnp.asarray(2.0, dtype=dtype) + gamma))
        draw = (
            sample_batch_normal(_require_step_key(key, type(self).__name__), xt.shape, dtype)
            if noise is None
            else noise.astype(dtype)
        )
        x_hat = (
            xt
            + expand_dims_to_match(noise_scale, xt.ndim)
            * jnp.asarray(self.s_noise, dtype=dtype)
            * draw
        )
        return x_hat, sigma_hat

    def _churn_for_step(
        self,
        xt: jax.Array,
        step_info: StepInfo,
    ) -> tuple[jax.Array, StepInfo]:
        """Apply pre-evaluation churn for ``step_info`` and return ``(x_hat, updated_info)``."""
        x_hat, sigma_hat = self._apply_churn(
            xt, step_info.time, step_info.key, step_info.total_steps
        )
        return x_hat, dataclasses.replace(step_info, time=sigma_hat)

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial :class:`DiffusionStep` with optional pre-step churn."""
        x_hat, info_hat = self._churn_for_step(initial_noise, first_step_info)
        return DiffusionStep(xt=x_hat, step_info=info_hat)

    def _euler_advance(
        self,
        prediction: jax.Array,
        x_hat: jax.Array,
        sigma_hat: jax.Array,
        next_sigma: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute Euler update ``x_hat + ((x_hat - denoised) / sigma_hat) * delta_sigma``."""
        dtype = x_hat.dtype
        denoised = convert_sigma_prediction(
            prediction,
            x_hat,
            sigma_hat,
            prediction_type=self.prediction_type,
            x0_projection=self.x0_projection,
        )
        s_hat = expand_dims_to_match(sigma_hat.astype(dtype), x_hat.ndim)
        s_next = expand_dims_to_match(next_sigma.astype(dtype), x_hat.ndim)
        d = safe_divide(x_hat - denoised, s_hat)
        # When s_next == 0, x_hat + ((x_hat - denoised) / s_hat) * (-s_hat) == denoised exactly.
        next_xt = jnp.where(s_next == 0, denoised, x_hat + d * (s_next - s_hat))
        return next_xt, d

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take one Euler step in sigma space and prepare the churned next evaluation point."""
        xt = current_step.xt
        s_hat = jnp.asarray(current_step.step_info.time, dtype=xt.dtype)
        s_next = jnp.asarray(current_step.step_info.next_time, dtype=xt.dtype)
        next_xt, _ = self._euler_advance(prediction, xt, s_hat, s_next)
        x_next_hat, info_next_hat = self._churn_for_step(next_xt, next_step_info)
        return DiffusionStep(xt=x_next_hat, step_info=info_next_hat)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take the terminal Euler denoise step without post-step churn."""
        xt = current_step.xt
        s_hat = jnp.asarray(current_step.step_info.time, dtype=xt.dtype)
        s_next = jnp.asarray(current_step.step_info.next_time, dtype=xt.dtype)
        final_xt, _ = self._euler_advance(prediction, xt, s_hat, s_next)
        return DiffusionStep(xt=final_xt, step_info=last_step_info)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class EDMHeunStep(EDMEulerStep):
    """Second-order EDM Heun stepper with optional stochastic churn (Karras et al., 2022).

    Implements the single-evaluation-per-``update`` protocol of
    ``google/hackable_diffusion`` ``HeunStep`` (Apache-2.0, commit ``d8b5ca4``): carries
    a two-stage counter in ``aux`` and branches via ``jax.lax.switch`` between the Euler
    predictor (stage 0) and trapezoidal corrector (stage 1). Pair with
    ``KarrasTimeSchedule(num_substeps=2)`` and ``num_steps = 2 * M - 1`` evaluations for
    ``M`` sigma levels (``M - 1`` predictor/corrector pairs plus one final Euler denoise),
    matching ``crowsonkb/k-diffusion`` ``sample_heun`` (MIT).
    """

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial Heun carry with stage 0 and optional pre-step churn."""
        x_hat, info_hat = self._churn_for_step(initial_noise, first_step_info)
        return DiffusionStep(
            xt=x_hat,
            step_info=info_hat,
            aux={
                "stage": jnp.int32(0),
                "x_hat": x_hat,
                "sigma_hat": jnp.asarray(info_hat.time, dtype=x_hat.dtype),
                "d1": jnp.zeros_like(x_hat),
            },
        )

    def _predictor_step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Stage 0: compute Euler trial point and slope ``d1`` for the corrector stage."""
        x_hat = current_step.xt
        s_hat = jnp.asarray(current_step.step_info.time, dtype=x_hat.dtype)
        s_next = jnp.asarray(current_step.step_info.next_time, dtype=x_hat.dtype)
        trial_xt, d1 = self._euler_advance(prediction, x_hat, s_hat, s_next)
        return DiffusionStep(
            xt=trial_xt,
            step_info=dataclasses.replace(next_step_info, time=s_next),
            aux={
                "stage": jnp.int32(1),
                "x_hat": x_hat,
                "sigma_hat": s_hat,
                "d1": d1,
            },
        )

    def _corrector_transition(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
        *,
        churn_next: bool,
    ) -> DiffusionStep:
        """Stage 1: trapezoidal Heun correction, with optional churn for the next interval."""
        trial_xt = current_step.xt
        dtype = trial_xt.dtype
        x_hat = current_step.aux["x_hat"]
        sigma_hat = current_step.aux["sigma_hat"]
        d1 = current_step.aux["d1"]
        next_sigma = jnp.asarray(current_step.step_info.time, dtype=dtype)
        denoised_2 = convert_sigma_prediction(
            prediction,
            trial_xt,
            next_sigma,
            prediction_type=self.prediction_type,
            x0_projection=self.x0_projection,
        )
        s_hat = expand_dims_to_match(sigma_hat.astype(dtype), x_hat.ndim)
        s_next = expand_dims_to_match(next_sigma, x_hat.ndim)
        d2 = safe_divide(trial_xt - denoised_2, s_next)
        d_prime = jnp.asarray(0.5, dtype=dtype) * (d1 + d2)
        corrected = jnp.where(s_next == 0, trial_xt, x_hat + d_prime * (s_next - s_hat))
        if churn_next:
            out_xt, out_info = self._churn_for_step(corrected, next_step_info)
        else:
            out_xt, out_info = corrected, next_step_info
        return DiffusionStep(
            xt=out_xt,
            step_info=out_info,
            aux={
                "stage": jnp.int32(0),
                "x_hat": out_xt,
                "sigma_hat": jnp.asarray(out_info.time, dtype=dtype),
                "d1": d1,
            },
        )

    def _corrector_step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Stage 1 update: apply trapezoidal corrector and churn for the next interval."""
        return self._corrector_transition(prediction, current_step, next_step_info, churn_next=True)

    def _finalize_euler(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Terminal stage-0 denoise: single Euler step without post-step churn."""
        xt = current_step.xt
        s_hat = jnp.asarray(current_step.step_info.time, dtype=xt.dtype)
        s_next = jnp.asarray(current_step.step_info.next_time, dtype=xt.dtype)
        final_xt, d1 = self._euler_advance(prediction, xt, s_hat, s_next)
        return DiffusionStep(
            xt=final_xt,
            step_info=last_step_info,
            aux={
                "stage": jnp.int32(0),
                "x_hat": final_xt,
                "sigma_hat": jnp.asarray(last_step_info.time, dtype=xt.dtype),
                "d1": d1,
            },
        )

    def _finalize_corrector(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Terminal stage-1 corrector without post-step churn."""
        return self._corrector_transition(
            prediction, current_step, last_step_info, churn_next=False
        )

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Advance one Heun substage (predictor on stage 0, corrector on stage 1)."""
        return jax.lax.switch(
            current_step.aux["stage"],
            [self._predictor_step, self._corrector_step],
            prediction,
            current_step,
            next_step_info,
        )

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Complete the terminal Heun step without post-step churn."""
        return jax.lax.switch(
            current_step.aux["stage"],
            [self._finalize_euler, self._finalize_corrector],
            prediction,
            current_step,
            last_step_info,
        )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class EulerAncestralStep:
    """Stochastic Euler ancestral stepper in sigma space.

    Matches ``crowsonkb/k-diffusion`` ``sample_euler_ancestral`` (MIT) and
    HuggingFace ``diffusers`` ``EulerAncestralDiscreteScheduler`` (Apache-2.0).
    Model-input scaling lives outside the stepper via
    :func:`make_scaled_sigma_inference_fn`.
    """

    eta: float = 1.0
    s_noise: float = 1.0
    prediction_type: SigmaPredictionType = "x0"
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None

    def __post_init__(self) -> None:
        """Validate ancestral step hyperparameters."""
        if self.eta < 0.0:
            raise ValueError(f"eta must be non-negative, got {self.eta}")
        if self.s_noise < 0.0:
            raise ValueError(f"s_noise must be non-negative, got {self.s_noise}")

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial :class:`DiffusionStep`."""
        return DiffusionStep(xt=initial_noise, step_info=first_step_info)

    def _step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
        *,
        stochastic: bool,
        noise: jax.Array | None = None,
    ) -> DiffusionStep:
        """Compute one Euler ancestral transition."""
        xt = current_step.xt
        dtype = xt.dtype
        sigma_from = jnp.asarray(current_step.step_info.time, dtype=dtype)
        sigma_to = jnp.asarray(current_step.step_info.next_time, dtype=dtype)
        denoised = convert_sigma_prediction(
            prediction,
            xt,
            sigma_from,
            prediction_type=self.prediction_type,
            x0_projection=self.x0_projection,
        )

        # Factored differences avoid sigma_from^2 - sigma_to^2 cancellation in float32.
        if self.eta == 0.0:
            sigma_up = jnp.zeros_like(sigma_to)
            sigma_down = sigma_to
        else:
            diff_prod = jnp.maximum((sigma_from - sigma_to) * (sigma_from + sigma_to), 0.0)
            raw_up = jnp.asarray(self.eta, dtype=dtype) * safe_divide(
                sigma_to * safe_sqrt(diff_prod), sigma_from, fill_value=0.0
            )
            sigma_up = jnp.minimum(sigma_to, raw_up)
            sigma_down = safe_sqrt(jnp.maximum((sigma_to - sigma_up) * (sigma_to + sigma_up), 0.0))

        s_from = expand_dims_to_match(sigma_from, xt.ndim)
        s_down = expand_dims_to_match(sigma_down, xt.ndim)
        s_up = expand_dims_to_match(sigma_up, xt.ndim)
        s_to = expand_dims_to_match(sigma_to, xt.ndim)
        d = safe_divide(xt - denoised, s_from)
        mean = jnp.where(s_down == 0, denoised, xt + d * (s_down - s_from))

        if not stochastic or self.eta == 0.0 or self.s_noise == 0.0:
            return DiffusionStep(xt=mean, step_info=next_step_info)

        draw = (
            sample_batch_normal(
                _require_step_key(current_step.step_info.key, "EulerAncestralStep"),
                xt.shape,
                dtype,
            )
            if noise is None
            else noise.astype(dtype)
        )
        next_xt = mean + jnp.where(
            s_to > 0,
            jnp.asarray(self.s_noise, dtype=dtype) * s_up * draw,
            jnp.zeros_like(mean),
        )
        return DiffusionStep(xt=next_xt, step_info=next_step_info)

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take one stochastic Euler ancestral step."""
        return self._step(prediction, current_step, next_step_info, stochastic=True)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take the terminal Euler ancestral step without noise."""
        return self._step(prediction, current_step, last_step_info, stochastic=False)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DPMSolver2MStep:
    """Second-order multistep DPM-Solver++(2M) stepper (Lu et al., 2022).

    Works with both a discrete variance-preserving :class:`NoiseSchedule` (matching
    HuggingFace ``diffusers`` ``DPMSolverMultistepScheduler``) and continuous sigma
    schedules (``noise_schedule=None``, matching ``crowsonkb/k-diffusion``
    ``sample_dpmpp_2m``). Uses ``-jnp.expm1(-h)`` to avoid small-step cancellation.
    """

    noise_schedule: NoiseSchedule | None = None
    solver_type: DPMSolverType = "midpoint"
    prediction_type: DiscretePredictionType = "epsilon"
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None

    def __post_init__(self) -> None:
        """Validate solver type and zero-SNR compatibility."""
        if self.solver_type not in ("midpoint", "heun"):
            raise ValueError(f"solver_type must be 'midpoint' or 'heun', got {self.solver_type!r}")
        _validate_zero_snr_prediction_type(self.noise_schedule, self.prediction_type)

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Initialize multistep carry with empty previous-step history."""
        dtype = initial_noise.dtype
        return DiffusionStep(
            xt=initial_noise,
            step_info=first_step_info,
            aux={
                "prev_x0": jnp.zeros_like(initial_noise),
                "prev_lambda": jnp.zeros((), dtype=dtype),
                "has_prev": jnp.asarray(False, dtype=jnp.bool_),
                "prev_is_zero_snr": jnp.asarray(False, dtype=jnp.bool_),
            },
        )

    def _alpha_sigma_and_x0(
        self,
        prediction: jax.Array,
        xt: jax.Array,
        current_time: jax.Array,
        next_time: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Resolve ``(pred_x0, alpha_s0, sigma_s0, alpha_t, sigma_t, is_terminal)``."""
        dtype = xt.dtype
        if self.noise_schedule is not None:
            t_s0 = jnp.asarray(current_time, dtype=jnp.int32)
            t_next = jnp.asarray(next_time, dtype=jnp.int32)
            pred_x0, _ = convert_discrete_prediction(
                prediction,
                xt,
                t_s0,
                self.noise_schedule,
                prediction_type=self.prediction_type,
                x0_projection=self.x0_projection,
            )
            alpha_s0 = self.noise_schedule.sqrt_alphas_cumprod[t_s0].astype(dtype)
            sigma_s0 = self.noise_schedule.sqrt_one_minus_alphas_cumprod[t_s0].astype(dtype)
            is_terminal = t_next < 0
            clamped = jnp.maximum(t_next, 0)
            alpha_t = jnp.where(
                is_terminal,
                jnp.ones((), dtype=dtype),
                self.noise_schedule.sqrt_alphas_cumprod[clamped].astype(dtype),
            )
            sigma_t = jnp.where(
                is_terminal,
                jnp.zeros((), dtype=dtype),
                self.noise_schedule.sqrt_one_minus_alphas_cumprod[clamped].astype(dtype),
            )
            return pred_x0, alpha_s0, sigma_s0, alpha_t, sigma_t, is_terminal

        sigma_s0 = jnp.asarray(current_time, dtype=dtype)
        sigma_t = jnp.asarray(next_time, dtype=dtype)
        pred_x0 = convert_sigma_prediction(
            prediction,
            xt,
            sigma_s0,
            prediction_type=self.prediction_type,
            x0_projection=self.x0_projection,
        )
        one = jnp.ones((), dtype=dtype)
        return pred_x0, one, sigma_s0, one, sigma_t, sigma_t <= 0

    def _step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
        *,
        lower_order: bool,
    ) -> DiffusionStep:
        """Execute one 1st- or 2nd-order DPM-Solver++(2M) transition."""
        xt = current_step.xt
        dtype = xt.dtype
        pred_x0, alpha_s0, sigma_s0, alpha_t, sigma_t, is_terminal = self._alpha_sigma_and_x0(
            prediction,
            xt,
            current_step.step_info.time,
            current_step.step_info.next_time,
        )

        zero = jnp.zeros((), dtype=dtype)
        one = jnp.ones((), dtype=dtype)
        is_zero_snr = alpha_s0 <= zero
        safe_sigma_s0 = jnp.where(sigma_s0 > zero, sigma_s0, one)
        safe_sigma_t = jnp.where(is_terminal, safe_sigma_s0, sigma_t)
        safe_alpha_s0 = jnp.where(is_zero_snr, one, alpha_s0)
        safe_alpha_t = jnp.where(alpha_t > zero, alpha_t, one)

        # Double-where keeps gradients finite when alpha_s0 == 0 (lambda_s0 -> -inf, h -> +inf).
        # Exact limit as h -> +inf: -expm1(-h) -> 1, so
        # x_t = (sigma_t / sigma_s0) * x + alpha_t * x0_hat.
        lambda_s0 = jnp.log(safe_alpha_s0) - jnp.log(safe_sigma_s0)
        lambda_t = jnp.log(safe_alpha_t) - jnp.log(safe_sigma_t)
        raw_h = lambda_t - lambda_s0
        safe_h = jnp.where(is_zero_snr | is_terminal, one, raw_h)
        expm1_neg_h = jnp.where(is_zero_snr, one, -jnp.expm1(-safe_h))

        ratio_sigma = expand_dims_to_match(safe_divide(sigma_t, safe_sigma_s0), xt.ndim)
        alpha_t_b = expand_dims_to_match(alpha_t, xt.ndim)
        expm1_b = expand_dims_to_match(expm1_neg_h, xt.ndim)
        first_order = ratio_sigma * xt + alpha_t_b * expm1_b * pred_x0

        prev_x0 = current_step.aux.get("prev_x0", jnp.zeros_like(xt))
        prev_lambda = current_step.aux.get("prev_lambda", zero)
        has_prev = current_step.aux.get("has_prev", jnp.asarray(False, dtype=jnp.bool_))
        prev_is_zero_snr = current_step.aux.get(
            "prev_is_zero_snr", jnp.asarray(False, dtype=jnp.bool_)
        )

        # When the previous step had alpha_s0 == 0 (prev_lambda = -inf), h_0 -> +inf so r0 -> +inf
        # and the 2nd-order correction d1 = (pred_x0 - prev_x0) / r0 vanishes (1st order).
        h_0 = lambda_s0 - prev_lambda
        r0 = safe_divide(h_0, safe_h, fill_value=1.0)
        d1 = safe_divide(pred_x0 - prev_x0, expand_dims_to_match(r0, xt.ndim), fill_value=0.0)
        if self.solver_type == "midpoint":
            second_order = first_order + jnp.asarray(0.5, dtype=dtype) * alpha_t_b * expm1_b * d1
        else:
            phi2 = one - safe_divide(expm1_neg_h, safe_h, fill_value=1.0)
            second_order = first_order + alpha_t_b * expand_dims_to_match(phi2, xt.ndim) * d1

        use_second = (
            (~jnp.asarray(lower_order, dtype=jnp.bool_))
            & has_prev
            & (~is_terminal)
            & (~is_zero_snr)
            & (~prev_is_zero_snr)
        )
        non_terminal_xt = jnp.where(
            expand_dims_to_match(use_second, xt.ndim), second_order, first_order
        )
        next_xt = jnp.where(expand_dims_to_match(is_terminal, xt.ndim), pred_x0, non_terminal_xt)

        return DiffusionStep(
            xt=next_xt,
            step_info=next_step_info,
            aux={
                "prev_x0": pred_x0,
                "prev_lambda": lambda_s0,
                "has_prev": jnp.asarray(True, dtype=jnp.bool_),
                "prev_is_zero_snr": is_zero_snr,
            },
        )

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Advance with 2nd-order multistep update (1st-order on step 0)."""
        return self._step(prediction, current_step, next_step_info, lower_order=False)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Advance with lower-order final step to the clean terminal state."""
        return self._step(prediction, current_step, last_step_info, lower_order=True)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class FlowEulerStep:
    """First-order Euler ODE stepper for flow-matching velocity models.

    Computes ``x_{next} = x_t + (next_time - time) * velocity``, handling both
    ``1 -> 0`` and ``0 -> 1`` time orientations uniformly.
    """

    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial :class:`DiffusionStep`."""
        return DiffusionStep(xt=initial_noise, step_info=first_step_info)

    def _step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Advance state by ``dt * velocity``."""
        xt = current_step.xt
        dtype = xt.dtype
        t_cur = jnp.asarray(current_step.step_info.time, dtype=dtype)
        t_next = jnp.asarray(current_step.step_info.next_time, dtype=dtype)
        dt = expand_dims_to_match(t_next - t_cur, xt.ndim)
        next_xt = xt + dt * prediction.astype(dtype)
        if self.x0_projection is not None:
            next_xt = project_clean_estimate(
                next_xt,
                self.x0_projection,
                t=t_next,
                alpha=jnp.ones_like(t_next) - t_next,
                sigma=t_next,
            )
        return DiffusionStep(xt=next_xt, step_info=next_step_info)

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take one flow-matching Euler step."""
        return self._step(prediction, current_step, next_step_info)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take the terminal flow-matching Euler step."""
        return self._step(prediction, current_step, last_step_info)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class VESDEStep:
    """Euler-Maruyama reverse variance-exploding SDE stepper (Song et al., ICLR 2021).

    Integrates ``dx = -g(t)^2 score(x, t) dt + g(t) dW`` from ``t = 1`` to ``t = 0`` where
    ``sigma(t) = sigma_min * (sigma_max / sigma_min)^t`` and
    ``g(t)^2 = 2 * sigma(t)^2 * log(sigma_max / sigma_min)``, following
    ``google/hackable_diffusion`` ``SdeStep`` (Apache-2.0) and ``score_sde`` ``VESDE``.
    """

    sigma_min: float = 0.01
    sigma_max: float = 50.0
    stochastic_last_step: bool = False

    def __post_init__(self) -> None:
        """Validate noise bounds."""
        if self.sigma_min <= 0.0 or self.sigma_max <= self.sigma_min:
            raise ValueError(
                f"Expected 0 < sigma_min < sigma_max, got {self.sigma_min}, {self.sigma_max}"
            )

    def initialize(
        self,
        initial_noise: jax.Array,
        first_step_info: StepInfo,
    ) -> DiffusionStep:
        """Create the initial :class:`DiffusionStep`."""
        return DiffusionStep(xt=initial_noise, step_info=first_step_info)

    def _step(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
        *,
        stochastic: bool,
    ) -> DiffusionStep:
        """Take one Euler-Maruyama step of the reverse VE-SDE."""
        xt = current_step.xt
        dtype = xt.dtype
        t_cur = jnp.asarray(current_step.step_info.time, dtype=dtype)
        t_next = jnp.asarray(current_step.step_info.next_time, dtype=dtype)
        dt = jnp.maximum(t_cur - t_next, jnp.zeros((), dtype=dtype))
        log_ratio = jnp.asarray(math.log(self.sigma_max / self.sigma_min), dtype=dtype)
        log_sigma_min = jnp.asarray(math.log(self.sigma_min), dtype=dtype)
        sigma = jnp.exp(log_sigma_min + t_cur * log_ratio)
        g_sq = jnp.asarray(2.0, dtype=dtype) * log_ratio * (sigma * sigma)
        mean = xt + expand_dims_to_match(g_sq * dt, xt.ndim) * prediction.astype(dtype)
        if not stochastic:
            return DiffusionStep(xt=mean, step_info=next_step_info)
        g = sigma * safe_sqrt(jnp.asarray(2.0, dtype=dtype) * log_ratio)
        draw = sample_batch_normal(
            _require_step_key(current_step.step_info.key, "VESDEStep"), xt.shape, dtype
        )
        next_xt = mean + expand_dims_to_match(g * safe_sqrt(dt), xt.ndim) * draw
        return DiffusionStep(xt=next_xt, step_info=next_step_info)

    def update(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        next_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take one stochastic Euler-Maruyama reverse VE-SDE step."""
        return self._step(prediction, current_step, next_step_info, stochastic=True)

    def finalize(
        self,
        prediction: jax.Array,
        current_step: DiffusionStep,
        last_step_info: StepInfo,
    ) -> DiffusionStep:
        """Take the terminal reverse VE-SDE step."""
        return self._step(
            prediction, current_step, last_step_info, stochastic=self.stochastic_last_step
        )
