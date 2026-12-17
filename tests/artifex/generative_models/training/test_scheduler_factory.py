"""The learning rates that ``create_scheduler`` returns, eagerly and inside a compiled step."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import SchedulerConfig
from artifex.generative_models.core.configuration.scheduler_config import SCHEDULER_TYPES
from artifex.generative_models.training import create_scheduler


BASE_LR = 1e-3
WARMUP = 10

# The settings of each type, and its learning rate as a multiple of the base rate.
SETTINGS: dict[str, dict] = {
    "constant": {},
    "none": {},
    "linear": {"total_steps": 100},
    "cosine": {"cycle_length": 100},
    "exponential": {"decay_steps": 10, "decay_rate": 0.9},
    "polynomial": {"total_steps": 100, "power": 2.0},
    "step": {"step_size": 10, "gamma": 0.5},
    "multistep": {"milestones": (30, 60), "gamma": 0.5},
    "cyclic": {"cycle_length": 20},
    "one_cycle": {"total_steps": 100},
}
RISES_BY_ITSELF = ("cyclic", "one_cycle")
DECAYS = tuple(name for name in SETTINGS if name not in RISES_BY_ITSELF)


def _schedule(scheduler_type: str, **settings) -> Callable:
    """The schedule of a type with its test settings, changed by ``settings``."""
    config = SchedulerConfig(
        name=scheduler_type,
        scheduler_type=scheduler_type,
        **{**SETTINGS[scheduler_type], **settings},
    )
    return create_scheduler(config, base_lr=BASE_LR)


def test_every_type_has_test_settings() -> None:
    """A new type cannot go untested."""
    assert set(SETTINGS) == set(SCHEDULER_TYPES)


@pytest.mark.parametrize("scheduler_type", SETTINGS)
def test_a_schedule_compiles(scheduler_type: str) -> None:
    """A compiled step reads the rate from a traced step count."""
    schedule = _schedule(scheduler_type)
    steps = jnp.arange(0, 120, 7)

    compiled = jax.jit(jax.vmap(schedule))(steps)

    eager = np.array([float(jnp.asarray(schedule(int(step)))) for step in steps])
    assert_forward_error(compiled, eager, condition=120.0, what=f"{scheduler_type} rates")


def test_cyclic_rates_form_a_triangle() -> None:
    """The rate rises for half a cycle, falls for the other half and starts again."""
    schedule = _schedule("cyclic", min_lr_ratio=0.1)
    rates = jax.vmap(schedule)(jnp.array([0, 5, 10, 15, 20, 30]))
    expected = BASE_LR * np.array([0.1, 0.55, 1.0, 0.55, 0.1, 1.0])
    assert_forward_error(rates, expected, condition=10.0, what="cyclic rates")


@pytest.mark.parametrize("drops", [1, 19, 20, 40])
def test_step_rates_keep_falling(drops: int) -> None:
    """Every ``step_size`` steps the rate is multiplied by ``gamma``, however long the run."""
    schedule = _schedule("step")
    rates = jnp.stack([schedule(10 * drops - 1), schedule(10 * drops)])
    expected = BASE_LR * np.array([0.5 ** (drops - 1), 0.5**drops])
    assert_forward_error(rates, expected, condition=float(drops), what="step rates")


def test_polynomial_rates_use_the_power() -> None:
    """Halfway through, the remaining fraction is raised to ``power``."""
    schedule = _schedule("polynomial", min_lr_ratio=0.2)
    expected = BASE_LR * np.array([0.2 + 0.8 * 0.5**2, 0.2])
    rates = jnp.stack([schedule(50), schedule(100)])
    assert_forward_error(rates, expected, condition=5.0, what="polynomial rates")


@pytest.mark.parametrize("scheduler_type", DECAYS)
def test_warmup_comes_first(scheduler_type: str) -> None:
    """The rate rises linearly from zero to the base rate, and only then falls."""
    schedule = _schedule(scheduler_type, warmup_steps=WARMUP)
    rates = jax.vmap(schedule)(jnp.array([0, WARMUP // 2, WARMUP]))
    assert_forward_error(
        rates, BASE_LR * np.array([0.0, 0.5, 1.0]), condition=2.0, what="warm-up rates"
    )


@pytest.mark.parametrize(
    ("scheduler_type", "step"), [("linear", 100), ("polynomial", 100), ("cosine", 100)]
)
def test_the_horizon_counts_the_warmup(scheduler_type: str, step: int) -> None:
    """The decay ends at the configured step of the run, warm-up included."""
    schedule = _schedule(scheduler_type, warmup_steps=WARMUP, min_lr_ratio=0.1)
    assert float(schedule(step - 1)) > float(schedule(step))
    rate = jnp.asarray(schedule(step))
    assert_forward_error(rate, np.array(0.1 * BASE_LR), condition=10.0, what="final rate")


def test_milestones_count_from_the_start_of_the_run() -> None:
    """A warm-up does not move the milestones."""
    schedule = _schedule("multistep", warmup_steps=WARMUP)
    rates = jax.vmap(schedule)(jnp.array([29, 30, 59, 60]))
    expected = BASE_LR * np.array([1.0, 0.5, 0.5, 0.25])
    assert_forward_error(rates, expected, condition=2.0, what="multistep rates")


@pytest.mark.parametrize("scheduler_type", ["exponential", "step", "multistep"])
def test_the_rate_stops_at_the_minimum(scheduler_type: str) -> None:
    """``min_lr_ratio`` bounds the decays that have no last step."""
    schedule = _schedule(scheduler_type, min_lr_ratio=0.3)
    rate = jnp.asarray(schedule(10_000))
    assert_forward_error(rate, np.array(0.3 * BASE_LR), condition=2.0, what="lowest rate")


@pytest.mark.parametrize(
    ("scheduler_type", "factor"), [("exponential", "decay_rate"), ("step", "gamma")]
)
def test_a_factor_of_one_keeps_the_rate(scheduler_type: str, factor: str) -> None:
    """The minimum bounds the rate from below, also when nothing decays."""
    schedule = _schedule(scheduler_type, min_lr_ratio=0.3, **{factor: 1.0})
    rate = jnp.asarray(schedule(1_000))
    assert_forward_error(rate, np.array(BASE_LR), condition=1.0, what="constant rate")


@pytest.mark.parametrize("scheduler_type", RISES_BY_ITSELF)
def test_a_second_warmup_is_refused(scheduler_type: str) -> None:
    """A schedule that starts low and rises does not take ``warmup_steps`` too."""
    with pytest.raises(ValueError, match="warmup_steps"):
        _schedule(scheduler_type, warmup_steps=WARMUP)


def test_a_milestone_in_the_warmup_is_refused() -> None:
    """The rate cannot drop while it is still rising."""
    with pytest.raises(ValueError, match="milestones"):
        _schedule("multistep", warmup_steps=30)


@pytest.mark.parametrize(
    ("scheduler_type", "field"),
    [("linear", "total_steps"), ("polynomial", "total_steps"), ("cosine", "cycle_length")],
)
def test_a_run_no_longer_than_its_warmup_is_refused(scheduler_type: str, field: str) -> None:
    """The error names both settings."""
    with pytest.raises(ValueError, match=f"{field}.*warmup_steps"):
        _schedule(scheduler_type, warmup_steps=100)


def test_a_power_is_positive() -> None:
    """A power of zero would keep the rate constant and then drop it."""
    with pytest.raises(ValueError, match="power"):
        _schedule("polynomial", power=0.0)
