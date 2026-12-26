"""Reverse-diffusion sampling loops (single ``jax.lax.scan`` and early-stopping while loop)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from substrax.rng import require_key
from substrax.validation import validate_positive_int

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration.inference_config import DiffusionInferenceConfig
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.noise_schedule import NoiseSchedule
from artifex.generative_models.core.sampling.diffusion.schedules import (
    _broadcast_time,
    ContinuousTimeSchedule,
    DiffusionStep,
    DiscretePredictionType,
    DiscreteTimeSchedule,
    EarlyStoppingFn,
    InferenceFn,
    KarrasTimeSchedule,
    SigmaPredictionType,
    StepInfo,
    TimeSchedule,
    TimestepSpacing,
    UpdateConditioningFn,
)
from artifex.generative_models.core.sampling.diffusion.steppers import (
    DDIMStep,
    DDPMStep,
    DPMSolver2MStep,
    EDMEulerStep,
    EDMHeunStep,
    EulerAncestralStep,
    FlowEulerStep,
    SamplerStep,
)
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector


# --------------------------------------------------------------------------------------
# Sampling loops (single lax.scan and lax.while_loop early stopping)
# --------------------------------------------------------------------------------------


def _run_stepper_transition(
    stepper: SamplerStep,
    eval_fn: Callable[[jax.Array, jax.Array], jax.Array],
    current_step: DiffusionStep,
    next_step_info: StepInfo,
    *,
    is_final: bool,
) -> DiffusionStep:
    """Evaluate ``eval_fn`` once and advance ``stepper`` through the ``SamplerStep`` protocol."""
    t_batch = _broadcast_time(current_step.step_info.time, current_step.xt.shape[0])
    prediction = eval_fn(current_step.xt, t_batch)
    if is_final:
        return stepper.finalize(prediction, current_step, next_step_info)
    return stepper.update(prediction, current_step, next_step_info)


def _index_pytree(tree: Any, index: int | jax.Array) -> Any:
    """Slice leading axis of every array leaf in ``tree`` at ``index``."""
    return jax.tree.map(lambda leaf: leaf[index], tree)


def _concat_trajectory(
    first: DiffusionStep,
    intermediates: DiffusionStep | None,
    last: DiffusionStep,
) -> DiffusionStep:
    """Concatenate initial, scanned intermediate, and terminal steps along axis 0."""
    if intermediates is None:
        return jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), first, last)
    return jax.tree.map(
        lambda a, mid, b: jnp.concatenate(
            [jnp.expand_dims(a, axis=0), mid, jnp.expand_dims(b, axis=0)], axis=0
        ),
        first,
        intermediates,
        last,
    )


def _freeze_done_step(
    new_step: DiffusionStep,
    old_step: DiffusionStep,
    done: jax.Array,
) -> DiffusionStep:
    """Keep ``old_step`` leaves for batch elements already marked ``done``."""
    batch_size = done.shape[0]

    def _select(new_leaf: jax.Array, old_leaf: jax.Array) -> jax.Array:
        if new_leaf.ndim == 0 or new_leaf.shape[0] != batch_size:
            return new_leaf
        mask = expand_dims_to_match(done, new_leaf.ndim)
        return jnp.where(mask, old_leaf, new_leaf)

    return jax.tree.map(_select, new_step, old_step)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DiffusionSampler:
    """Model-independent reverse-diffusion sampler running one ``jax.lax.scan``.

    Follows ``google/hackable_diffusion`` ``DiffusionSampler`` (commit ``d8b5ca4``):
    pre-computes every per-step :class:`StepInfo` with one wide PRNG split, scans
    steps ``0..num_steps - 2`` through ``stepper.update``, and executes step
    ``num_steps - 1`` through ``stepper.finalize``.

    Attributes:
        time_schedule: Schedule producing stacked :class:`StepInfo` records.
        stepper: Swappable :class:`SamplerStep` algorithm.
        num_steps: Number of denoising steps (``>= 1``).
        store_trajectory: When ``True``, returns all ``num_steps + 1`` states
            (initial noise through final sample); otherwise returns ``None``.
        update_conditioning_fn: Optional per-step conditioning hook
            ``(conditioning, current_step) -> updated_conditioning``.
    """

    time_schedule: TimeSchedule
    stepper: SamplerStep
    num_steps: int
    store_trajectory: bool = False
    update_conditioning_fn: UpdateConditioningFn | None = None

    def __post_init__(self) -> None:
        """Validate step count."""
        validate_positive_int(self.num_steps, "num_steps")

    def __call__(
        self,
        inference_fn: InferenceFn,
        initial_noise: jax.Array,
        *,
        key: jax.Array,
        conditioning: Any | None = None,
    ) -> tuple[DiffusionStep, DiffusionStep | None]:
        """Run the full reverse-diffusion sampling chain.

        Args:
            inference_fn: Model callable ``(xt, time, conditioning=...) -> prediction``.
            initial_noise: Initial noisy sample tensor ``(batch, ...)``.
            key: Single JAX PRNG key (validated via ``substrax.rng.require_key``).
            conditioning: Optional conditioning passed to ``inference_fn``.

        Returns:
            Tuple ``(final_step, trajectory)`` where ``trajectory`` is ``None`` when
            ``store_trajectory=False``.
        """
        key = require_key(key)
        all_infos = self.time_schedule.all_step_infos(key, self.num_steps, initial_noise)
        first_info = _index_pytree(all_infos, 0)
        first_step = self.stepper.initialize(initial_noise, first_info)

        terminal_info = StepInfo(
            step=jnp.asarray(self.num_steps, dtype=jnp.int32),
            time=all_infos.next_time[-1],
            next_time=all_infos.next_time[-1],
            key=all_infos.key[-1] if all_infos.key is not None else None,
            total_steps=all_infos.total_steps[-1] if all_infos.total_steps is not None else None,
        )

        def _make_eval_fn(step: DiffusionStep) -> Callable[[jax.Array, jax.Array], jax.Array]:
            cond = (
                self.update_conditioning_fn(conditioning, step)
                if self.update_conditioning_fn is not None
                else conditioning
            )
            return lambda x, t: inference_fn(x, t, conditioning=cond)

        if self.num_steps == 1:
            last_step = _run_stepper_transition(
                self.stepper, _make_eval_fn(first_step), first_step, terminal_info, is_final=True
            )
            trajectory = (
                _concat_trajectory(first_step, None, last_step) if self.store_trajectory else None
            )
            return last_step, trajectory

        next_infos = jax.tree.map(lambda leaf: leaf[1:], all_infos)

        def scan_body(
            carry: DiffusionStep,
            next_info: StepInfo,
        ) -> tuple[DiffusionStep, DiffusionStep | None]:
            updated = _run_stepper_transition(
                self.stepper, _make_eval_fn(carry), carry, next_info, is_final=False
            )
            return updated, (updated if self.store_trajectory else None)

        before_last, intermediates = jax.lax.scan(scan_body, first_step, next_infos)
        last_step = _run_stepper_transition(
            self.stepper, _make_eval_fn(before_last), before_last, terminal_info, is_final=True
        )
        trajectory = (
            _concat_trajectory(first_step, intermediates, last_step)
            if self.store_trajectory
            else None
        )
        return last_step, trajectory


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DiffusionSamplerWithEarlyStopping:
    """Reverse-diffusion sampler using ``jax.lax.while_loop`` for per-sample early stopping.

    Follows ``google/hackable_diffusion`` ``DiffusionSamplerWithEarlyStopping``
    (commit ``d8b5ca4``): freezes converged batch elements while remaining elements
    continue up to ``num_steps``.
    """

    time_schedule: TimeSchedule
    stepper: SamplerStep
    num_steps: int
    early_stopping_fn: EarlyStoppingFn
    update_conditioning_fn: UpdateConditioningFn | None = None

    def __post_init__(self) -> None:
        """Validate step count."""
        validate_positive_int(self.num_steps, "num_steps")

    def __call__(
        self,
        inference_fn: InferenceFn,
        initial_noise: jax.Array,
        *,
        key: jax.Array,
        conditioning: Any | None = None,
    ) -> DiffusionStep:
        """Run reverse sampling with early stopping and return the final :class:`DiffusionStep`."""
        key = require_key(key)
        all_infos = self.time_schedule.all_step_infos(key, self.num_steps, initial_noise)
        first_info = _index_pytree(all_infos, 0)
        first_step = self.stepper.initialize(initial_noise, first_info)

        batch_size = initial_noise.shape[0]
        done_init = jnp.zeros((batch_size,), dtype=jnp.bool_)
        num_intermediate = self.num_steps - 1

        def _make_eval_fn(step: DiffusionStep) -> Callable[[jax.Array, jax.Array], jax.Array]:
            cond = (
                self.update_conditioning_fn(conditioning, step)
                if self.update_conditioning_fn is not None
                else conditioning
            )
            return lambda x, t: inference_fn(x, t, conditioning=cond)

        def cond_fn(carry: tuple[DiffusionStep, jax.Array, jax.Array]) -> jax.Array:
            _, step_idx, done = carry
            return (step_idx < num_intermediate) & (~jnp.all(done))

        def body_fn(
            carry: tuple[DiffusionStep, jax.Array, jax.Array],
        ) -> tuple[DiffusionStep, jax.Array, jax.Array]:
            step_carry, step_idx, done = carry
            next_info = _index_pytree(all_infos, step_idx + 1)
            next_step = _run_stepper_transition(
                self.stepper, _make_eval_fn(step_carry), step_carry, next_info, is_final=False
            )
            new_done = done | self.early_stopping_fn(step_idx, next_step, step_carry)
            frozen = _freeze_done_step(next_step, step_carry, done)
            return frozen, step_idx + jnp.int32(1), new_done

        before_last, steps_executed, done = jax.lax.while_loop(
            cond_fn, body_fn, (first_step, jnp.int32(0), done_init)
        )

        terminal_info = StepInfo(
            step=steps_executed + jnp.int32(1),
            time=all_infos.next_time[-1],
            next_time=all_infos.next_time[-1],
            key=all_infos.key[-1] if all_infos.key is not None else None,
            total_steps=all_infos.total_steps[-1] if all_infos.total_steps is not None else None,
        )
        final_raw = _run_stepper_transition(
            self.stepper, _make_eval_fn(before_last), before_last, terminal_info, is_final=True
        )
        final_step = _freeze_done_step(final_raw, before_last, done)
        return dataclasses.replace(
            final_step,
            step_info=dataclasses.replace(final_step.step_info, step=steps_executed + jnp.int32(1)),
        )


# --------------------------------------------------------------------------------------
# Config-driven sampler builder (wires DiffusionInferenceConfig)
# --------------------------------------------------------------------------------------


def _build_continuous_sampler_components(
    name: str,
    config: DiffusionInferenceConfig,
    *,
    prediction_type: SigmaPredictionType,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None,
    eta: float,
) -> tuple[TimeSchedule, SamplerStep, int]:
    """Build ``(schedule, stepper, num_steps)`` for continuous-time / sigma-space samplers."""
    if name in ("euler", "edm_euler"):
        return (
            KarrasTimeSchedule(),
            EDMEulerStep(
                prediction_type=prediction_type,
                x0_projection=x0_projection,
            ),
            config.timesteps,
        )
    if name in ("heun", "edm_heun"):
        return (
            KarrasTimeSchedule(num_substeps=2),
            EDMHeunStep(
                prediction_type=prediction_type,
                x0_projection=x0_projection,
            ),
            2 * config.timesteps - 1,
        )
    if name == "euler_ancestral":
        if eta <= 0.0:
            raise ValueError(
                f"euler_ancestral requires positive eta > 0, got {eta}; use 'euler' for "
                "deterministic sampling"
            )
        return (
            KarrasTimeSchedule(),
            EulerAncestralStep(
                eta=eta,
                s_noise=config.temperature,
                prediction_type=prediction_type,
                x0_projection=x0_projection,
            ),
            config.timesteps,
        )
    if name == "flow_euler":
        return (
            ContinuousTimeSchedule(),
            FlowEulerStep(x0_projection=x0_projection),
            config.timesteps,
        )
    raise ValueError(
        f"Unsupported diffusion sampler {config.sampler!r}; expected one of "
        "'ddpm', 'ddim', 'dpmpp_2m', 'euler', 'heun', 'euler_ancestral', or 'flow_euler'"
    )


def build_diffusion_sampler(  # noqa: PLR0913 - distinct sampler construction parameters
    config: DiffusionInferenceConfig,
    noise_schedule: NoiseSchedule | None = None,
    *,
    prediction_type: DiscretePredictionType = "epsilon",
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    eta: float = 0.0,
    spacing: TimestepSpacing = "leading",
) -> DiffusionSampler:
    """Construct a :class:`DiffusionSampler` from a :class:`DiffusionInferenceConfig`.

    Wires ``config.sampler``, ``config.timesteps``, ``config.temperature``, and
    ``config.save_intermediate_steps`` into the shared sampler architecture.

    Args:
        config: Inference configuration specifying sampler family, step count,
            temperature, and trajectory storage.
        noise_schedule: Discrete :class:`NoiseSchedule` (required for ``"ddpm"``,
            ``"ddim"``, and discrete ``"dpmpp_2m"``).
        prediction_type: Model parameterization.
        x0_projection: Optional clean-estimate projection.
        eta: Stochasticity parameter for ``"ddim"`` or ``"euler_ancestral"``.
        spacing: Discrete timestep spacing rule.

    Returns:
        Configured :class:`DiffusionSampler`.

    Raises:
        ValueError: If ``config.sampler`` is unknown or ``noise_schedule`` is missing
            for a discrete-schedule sampler.
    """
    name = config.sampler.lower()
    sampler_num_steps = config.timesteps
    if name in ("ddpm", "ddim"):
        if noise_schedule is None:
            raise ValueError(f"sampler={config.sampler!r} requires a NoiseSchedule")
        schedule: TimeSchedule = DiscreteTimeSchedule(
            num_train_timesteps=noise_schedule.num_timesteps,
            spacing=spacing,
        )
        stepper: SamplerStep = (
            DDPMStep(
                noise_schedule=noise_schedule,
                prediction_type=prediction_type,
                x0_projection=x0_projection,
                temperature=config.temperature,
            )
            if name == "ddpm"
            else DDIMStep(
                noise_schedule=noise_schedule,
                eta=eta,
                prediction_type=prediction_type,
                x0_projection=x0_projection,
                temperature=config.temperature,
            )
        )
    elif name == "dpmpp_2m":
        schedule = (
            DiscreteTimeSchedule(
                num_train_timesteps=noise_schedule.num_timesteps,
                spacing=spacing,
            )
            if noise_schedule is not None
            else KarrasTimeSchedule()
        )
        stepper = DPMSolver2MStep(
            noise_schedule=noise_schedule,
            prediction_type=prediction_type,
            x0_projection=x0_projection,
        )
    else:
        schedule, stepper, sampler_num_steps = _build_continuous_sampler_components(
            name,
            config,
            prediction_type=prediction_type,
            x0_projection=x0_projection,
            eta=eta,
        )

    return DiffusionSampler(
        time_schedule=schedule,
        stepper=stepper,
        num_steps=sampler_num_steps,
        store_trajectory=config.save_intermediate_steps,
    )
