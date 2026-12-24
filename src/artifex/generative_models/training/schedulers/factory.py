"""Learning rate schedules built from ``SchedulerConfig``."""

import dataclasses
from collections.abc import Callable
from functools import lru_cache

import jax.numpy as jnp
import optax
from jax.typing import ArrayLike

from artifex.generative_models.core.configuration import SchedulerConfig
from artifex.generative_models.core.configuration.scheduler_config import SCHEDULE_HORIZON_FIELDS


def _horizon(config: SchedulerConfig) -> int:
    """Read the step of the run at which the schedule ends.

    Args:
        config: Configuration of a schedule that ends.

    Returns:
        The step, counted from the start of the run.

    Raises:
        ValueError: If the configuration does not set it.
    """
    field = SCHEDULE_HORIZON_FIELDS[config.scheduler_type]
    horizon = getattr(config, field)
    if horizon is None:
        raise ValueError(f"{field} must be specified for {config.scheduler_type} scheduler")
    return horizon


def _no_less_than(schedule: optax.Schedule, lowest: float) -> optax.Schedule:
    """Stop a falling schedule at its lowest rate.

    ``optax.exponential_decay`` has an ``end_value`` for this, but reads it as an upper bound
    when the decay rate is 1.
    """

    def bounded(count: ArrayLike) -> ArrayLike:
        return jnp.maximum(schedule(count), lowest)

    return bounded


def _constant(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """The base rate at every step."""
    del config
    return optax.constant_schedule(base_lr)


def _linear(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """A straight line down to the lowest rate."""
    return optax.linear_schedule(
        init_value=base_lr,
        end_value=base_lr * config.min_lr_ratio,
        transition_steps=_horizon(config) - config.warmup_steps,
    )


def _polynomial(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """The remaining fraction of the run, raised to ``power``."""
    return optax.polynomial_schedule(
        init_value=base_lr,
        end_value=base_lr * config.min_lr_ratio,
        power=config.power,
        transition_steps=_horizon(config) - config.warmup_steps,
    )


def _cosine(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """Half a cosine period down to the lowest rate."""
    return optax.cosine_decay_schedule(
        init_value=base_lr,
        decay_steps=_horizon(config) - config.warmup_steps,
        alpha=config.min_lr_ratio,
    )


def _exponential(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """``decay_rate`` raised to the number of ``decay_steps`` passed, whole or not."""
    decay = optax.exponential_decay(
        init_value=base_lr,
        transition_steps=config.decay_steps,
        decay_rate=config.decay_rate,
    )
    return _no_less_than(decay, base_lr * config.min_lr_ratio)


def _step(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """A drop by ``gamma`` every ``step_size`` steps."""
    decay = optax.exponential_decay(
        init_value=base_lr,
        transition_steps=config.step_size,
        decay_rate=config.gamma,
        staircase=True,
    )
    return _no_less_than(decay, base_lr * config.min_lr_ratio)


def _multistep(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """A drop by ``gamma`` at each milestone, counted from the start of the run.

    Args:
        config: Scheduler configuration.
        base_lr: Highest learning rate.

    Returns:
        A function from the step count to the learning rate.

    Raises:
        ValueError: If the configuration has no milestones.
    """
    if not config.milestones:
        raise ValueError("milestones must be specified for multistep scheduler")
    decay = optax.piecewise_constant_schedule(
        init_value=base_lr,
        boundaries_and_scales={
            milestone - config.warmup_steps: config.gamma for milestone in config.milestones
        },
    )
    return _no_less_than(decay, base_lr * config.min_lr_ratio)


def _cyclic(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """The triangular policy of Smith (2017), https://arxiv.org/abs/1506.01186.

    Args:
        config: Scheduler configuration.
        base_lr: Highest learning rate.

    Returns:
        A function from the step count to the learning rate.

    Raises:
        ValueError: If the configuration has no cycle length.
    """
    if config.cycle_length is None:
        raise ValueError("cycle_length must be specified for cyclic scheduler")
    cycle_length = config.cycle_length
    lowest = base_lr * config.min_lr_ratio

    def schedule(count: ArrayLike) -> ArrayLike:
        position = jnp.asarray(count) % cycle_length / cycle_length
        return lowest + (base_lr - lowest) * (1.0 - jnp.abs(2.0 * position - 1.0))

    return schedule


def _one_cycle(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """A linear rise (30% of the run), a cosine fall (60%) and a last linear fall."""
    total_steps = _horizon(config)
    rise = int(0.3 * total_steps)
    fall = int(0.6 * total_steps)
    lowest = base_lr * config.min_lr_ratio
    return optax.join_schedules(
        schedules=[
            optax.linear_schedule(lowest, base_lr, rise),
            optax.cosine_decay_schedule(base_lr, fall, alpha=config.min_lr_ratio),
            optax.linear_schedule(lowest, 0.1 * lowest, total_steps - rise - fall),
        ],
        boundaries=[rise, rise + fall],
    )


_BUILDERS: dict[str, Callable[[SchedulerConfig, float], optax.Schedule]] = {
    "constant": _constant,
    "none": _constant,
    "linear": _linear,
    "cosine": _cosine,
    "exponential": _exponential,
    "polynomial": _polynomial,
    "step": _step,
    "multistep": _multistep,
    "cyclic": _cyclic,
    "one_cycle": _one_cycle,
}


@lru_cache(maxsize=64)
def _cached_scheduler(config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """Build and cache a stateless ``optax.Schedule`` by its canonical specification."""
    schedule = _BUILDERS[config.scheduler_type](config, base_lr)
    warmup_steps = config.warmup_steps
    if warmup_steps == 0:
        return schedule
    warmup = optax.linear_schedule(0.0, base_lr, warmup_steps)
    return optax.join_schedules([warmup, schedule], boundaries=[warmup_steps])


def create_scheduler(scheduler_config: SchedulerConfig, base_lr: float) -> optax.Schedule:
    """Create the learning rate schedule of a configuration.

    With ``warmup_steps``, the rate first rises linearly from zero to ``base_lr`` and the
    configured schedule starts after it. ``total_steps``, ``cycle_length`` of the cosine schedule
    and ``milestones`` count from the start of the run, so they include the warmup. Schedules are
    stateless functions of the step count and are cached by their numerical fields so trainers with
    identical schedules share one callable identity under ``nnx.jit``.

    Args:
        scheduler_config: Scheduler configuration.
        base_lr: Highest learning rate.

    Returns:
        A function from the step count to the learning rate.
    """
    canonical = dataclasses.replace(
        scheduler_config, name="cached_schedule", description="", tags=()
    )
    return _cached_scheduler(canonical, float(base_lr))
