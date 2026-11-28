"""A run reports blackjax's step information when it is asked to.

``return_info=True`` returns ``(positions, info)``: ``info`` is the kernel's own info for the
sampling steps (burn-in is not reported), stacked on a leading axis of length ``n_samples``
and, with thinning, a second axis of length ``thinning``, so thinning hides no step.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.random_walk import normal_random_walk
from blackjax.util import run_inference_algorithm

from artifex.generative_models.core.sampling import (
    hmc_sampling,
    mala_sampling,
    mcmc_sampling,
    nuts_sampling,
)


START = jnp.array([0.5, -0.25])


def unit_log_density(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(x**2)


RUNS: dict[str, Callable[..., Any]] = {
    "hmc": lambda **options: hmc_sampling(
        unit_log_density, START, 5, n_burnin=2, step_size=0.3, num_integration_steps=3, **options
    ),
    "nuts": lambda **options: nuts_sampling(
        unit_log_density, START, 5, n_burnin=2, step_size=0.3, **options
    ),
    "mala": lambda **options: mala_sampling(
        unit_log_density, START, 5, n_burnin=2, step_size=0.3, **options
    ),
    "random walk": lambda **options: mcmc_sampling(
        unit_log_density, START, 5, n_burnin=2, step_size=0.3, **options
    ),
}


@pytest.mark.parametrize("name", RUNS)
@pytest.mark.parametrize("thinning", [1, 3])
def test_the_info_has_one_entry_per_sampling_step(name: str, thinning: int) -> None:
    positions, info = RUNS[name](key=jax.random.key(0), thinning=thinning, return_info=True)
    steps = (5,) if thinning == 1 else (5, thinning)

    assert positions.shape == (5, 2)
    assert info.acceptance_rate.shape == steps
    assert bool(jnp.all(jnp.isfinite(info.acceptance_rate)))
    for leaf in jax.tree.leaves(info):
        assert leaf.shape[: len(steps)] == steps


ALGORITHMS = {
    "hmc": blackjax.hmc(unit_log_density, 0.3, jnp.ones(2), 3),
    "nuts": blackjax.nuts(unit_log_density, 0.3, jnp.ones(2)),
    "mala": blackjax.mala(unit_log_density, 0.3),
    "random walk": normal_random_walk(unit_log_density, jnp.asarray(0.3)),
}


@pytest.mark.parametrize("name", RUNS)
def test_the_info_is_the_one_blackjax_s_runner_returns_for_the_sampling_steps(name: str) -> None:
    """Compared exactly, leaf by leaf, so no property of blackjax's own numbers is assumed."""
    key = jax.random.key(2)
    _, info = RUNS[name](key=key, return_info=True)

    algorithm = ALGORITHMS[name]
    key_init, key_burn_in, key_sampling = jax.random.split(key, 3)
    state, _ = run_inference_algorithm(
        key_burn_in, algorithm, 2, initial_state=algorithm.init(START, key_init)
    )
    _, (_, expected) = run_inference_algorithm(key_sampling, algorithm, 5, initial_state=state)

    assert jax.tree.structure(info) == jax.tree.structure(expected)
    for got, want in zip(jax.tree.leaves(info), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("name", RUNS)
@pytest.mark.parametrize("thinning", [1, 3])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
def test_asking_for_the_info_does_not_change_the_positions(
    name: str, thinning: int, compiled: bool
) -> None:
    def without(key: jax.Array) -> jax.Array:
        return RUNS[name](key=key, thinning=thinning)

    def with_info(key: jax.Array) -> jax.Array:
        return RUNS[name](key=key, thinning=thinning, return_info=True)[0]

    if compiled:
        without, with_info = jax.jit(without), jax.jit(with_info)
    key = jax.random.key(3)
    np.testing.assert_array_equal(np.asarray(with_info(key)), np.asarray(without(key)))


def test_the_info_maps_over_keys() -> None:
    keys = jax.random.split(jax.random.key(1), 4)
    positions, info = jax.jit(jax.vmap(lambda key: RUNS["nuts"](key=key, return_info=True)))(keys)
    assert positions.shape == (4, 5, 2)
    assert info.is_divergent.shape == (4, 5)


def narrow_log_density(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum((x / 0.01) ** 2)


def test_nuts_reports_divergences_at_a_step_far_too_large_and_none_at_a_small_one() -> None:
    """The reason to return the info: a divergent chain is otherwise indistinguishable."""
    start = jnp.array([0.01, -0.01])

    def divergences(step_size: float) -> int:
        _, info = nuts_sampling(
            narrow_log_density,
            start,
            50,
            key=jax.random.key(0),
            step_size=step_size,
            n_burnin=0,
            return_info=True,
        )
        return int(info.is_divergent.sum())

    assert divergences(0.005) == 0
    assert divergences(5.0) > 0


def test_the_random_walk_reports_which_steps_were_accepted() -> None:
    positions, info = mcmc_sampling(
        unit_log_density,
        jnp.zeros(3),
        200,
        key=jax.random.key(4),
        n_burnin=0,
        step_size=1.5,
        return_info=True,
    )
    moved = np.asarray((positions[1:] != positions[:-1]).all(axis=1))
    np.testing.assert_array_equal(np.asarray(info.is_accepted[1:]), moved)
    assert 0 < int(info.is_accepted.sum()) < 200
