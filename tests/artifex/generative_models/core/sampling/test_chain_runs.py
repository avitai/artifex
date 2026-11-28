"""The run functions draw a chain with blackjax's runner, and the draws follow the target.

Three kinds of test:

* **The key scheme and the loop.** One key is split once into a key for the algorithm's
  ``init``, a burn-in key and a sampling key (blackjax's quickstart; TFP
  ``sample_chain_with_burnin``); each phase is one call of
  ``blackjax.util.run_inference_algorithm``, which derives every step's key from that phase's key
  in one split (jax's "keep the key tree wide"); thinning is ``blackjax.util.thin_algorithm``,
  which keeps the last state of each block. The run functions are compared with that composition
  written out, and the runner is driven with a counting algorithm to pin the step counts.
* **Transformations.** ``jax.jit``, ``jax.vmap`` over keys and ``jax.grad`` through a run.
* **The law of the draws.** A chain started from an exact draw of the target stays distributed
  as the target after any number of steps of a kernel that leaves it invariant, burn-in and
  thinning included, so one draw per chain over many independent chains is an independent
  sample of the target. It is compared with the target's CDF by the
  Dvoretzky-Kiefer-Wolfowitz inequality, as TensorFlow Probability tests its kernels
  (``mcmc/nuts_test.py``, ``assert_univariate_target_conservation``; the method is Gandy and
  Scott 2021, "Unit testing for MCMC and other Monte Carlo methods").

  The test sees the marginal law only: a chain that never moves passes it, so each case also
  asserts that most chains moved. With ``CHAINS`` chains it resolves a sup-distance of
  ``2 * BOUND``; the controls are defects well inside that. Each comparison fails a correct
  sampler with probability ``law.FAILURE_RATE`` under another key; the file makes
  ``len(KERNELS) + 1`` such comparisons.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.base import SamplingAlgorithm
from blackjax.mcmc.random_walk import normal_random_walk
from blackjax.util import run_inference_algorithm, thin_algorithm
from scipy import stats
from substrax.testing import by_package, counted_calls, per_iteration
from substrax.testing.compiles import expect_compiles
from substrax.testing.jax_calls import JAX_CALL_WEIGHTS

from artifex.generative_models.core.sampling._chain import (
    ChainLength,
    identity_inverse_mass_matrix,
    run_chain,
)
from artifex.generative_models.core.sampling.blackjax_samplers import (
    hmc_sampling,
    mala_sampling,
    nuts_sampling,
)
from artifex.generative_models.core.sampling.mcmc import mcmc_sampling
from tests.artifex.generative_models.core.sampling.law import dkw_bound, sup_distance


CHAINS = 20_000
BOUND = dkw_bound(CHAINS)

MEAN, SCALE = 1.0, 2.0


def log_density(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(((x - MEAN) / SCALE) ** 2)


def unit_log_density(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(x**2)


# --------------------------------------------------------------------------------------
# The runner's step counts, with an algorithm whose state counts its own steps
# --------------------------------------------------------------------------------------


class CountState(NamedTuple):
    position: jax.Array


def _counting_algorithm() -> SamplingAlgorithm:
    """A kernel whose position is the number of steps taken so far."""

    def init(position: jax.Array, rng_key: jax.Array | None = None) -> CountState:
        del rng_key
        return CountState(position)

    def step(rng_key: jax.Array, state: CountState) -> tuple[CountState, None]:
        del rng_key
        return CountState(state.position + 1), None

    return SamplingAlgorithm(init, step)


ChainRun = Callable[[jax.Array, jax.Array], jax.Array]


def _eagerly(run: ChainRun, start: jax.Array, key: jax.Array) -> jax.Array:
    return run(start, key)


def _compiled(run: ChainRun, start: jax.Array, key: jax.Array) -> jax.Array:
    return jax.jit(run)(start, key)


def _first_of_a_mapped_batch(run: ChainRun, start: jax.Array, key: jax.Array) -> jax.Array:
    keys = jnp.stack([key, jax.random.fold_in(key, 1)])
    return jax.vmap(run, in_axes=(None, 0))(start, keys)[0]


CALLS = {"eager": _eagerly, "jit": _compiled, "vmap": _first_of_a_mapped_batch}
"""The step counts and the keys are integers, so they are compared exactly under each call.

Positions of a real kernel are not compared across compilations: an accept-reject decision is
discontinuous in rounded values, so no rounding bound holds between two compilations of one
chain. What a compiled or mapped run must share with an eager one is its structure, which
these tests pin; the law of its draws is tested below through ``jax.jit(jax.vmap(...))``.
"""


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize(
    ("n_samples", "n_burnin", "thinning", "expected"),
    [
        (4, 0, 1, [1, 2, 3, 4]),
        (4, 2, 1, [3, 4, 5, 6]),
        (4, 0, 3, [3, 6, 9, 12]),
        (4, 2, 3, [5, 8, 11, 14]),
    ],
)
def test_burn_in_steps_are_dropped_and_thinning_keeps_the_last_of_each_block(
    n_samples: int, n_burnin: int, thinning: int, expected: list[int], call: str
) -> None:
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)

    def run(start: jax.Array, key: jax.Array) -> jax.Array:
        return run_chain(_counting_algorithm(), start, length, key=key)

    positions = CALLS[call](run, jnp.array(0), jax.random.key(0))
    assert np.asarray(positions).tolist() == expected


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ({"n_samples": 0}, "n_samples must be at least 1"),
        ({"n_samples": 3, "n_burnin": -1}, "n_burnin must not be negative"),
        ({"n_samples": 3, "thinning": 0}, "thinning must be at least 1"),
    ],
)
def test_a_length_no_chain_can_have_is_refused(counts: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ChainLength(**counts)


class KeyState(NamedTuple):
    position: jax.Array


def _key_recording_algorithm() -> SamplingAlgorithm:
    """A kernel whose position is the data of the key its last step was given."""

    def init(position: jax.Array, rng_key: jax.Array | None = None) -> KeyState:
        del rng_key
        return KeyState(position)

    def step(rng_key: jax.Array, state: KeyState) -> tuple[KeyState, None]:
        del state
        return KeyState(jax.random.key_data(rng_key)), None

    return SamplingAlgorithm(init, step)


def _rows(keys: jax.Array) -> list[tuple[int, ...]]:
    return [tuple(row) for row in np.asarray(keys).tolist()]


@pytest.mark.parametrize("call", CALLS)
def test_no_key_is_given_to_two_steps_and_the_phases_use_different_keys(call: str) -> None:
    key = jax.random.key(11)
    start = jax.random.key_data(key)
    algorithm = _key_recording_algorithm()

    length = ChainLength(n_samples=6, n_burnin=5)

    def run(start: jax.Array, key: jax.Array) -> jax.Array:
        return run_chain(algorithm, start, length, key=key)

    sampling_keys = _rows(CALLS[call](run, start, key))
    # The keys the documented scheme gives the sampling steps, compared exactly.
    expected = jax.random.split(jax.random.split(key, 3)[2], 6)
    assert sampling_keys == _rows(jax.random.key_data(expected))
    # The burn-in keys are not returned, so they are read from the phase run on its own key.
    key_init, key_burn_in, _ = jax.random.split(key, 3)
    _, burn_in = run_inference_algorithm(
        key_burn_in,
        algorithm,
        5,
        initial_state=algorithm.init(start, key_init),
        transform=lambda s, i: s,
    )
    burn_in_keys = _rows(burn_in.position)

    assert len(set(sampling_keys)) == 6
    assert len(set(burn_in_keys)) == 5
    assert not set(sampling_keys) & set(burn_in_keys)
    assert tuple(np.asarray(start).tolist()) not in set(sampling_keys) | set(burn_in_keys)


# --------------------------------------------------------------------------------------
# The run functions are blackjax's runner over blackjax's kernels
# --------------------------------------------------------------------------------------


def _reference_run(
    algorithm: SamplingAlgorithm,
    start: jax.Array,
    key: jax.Array,
    n_samples: int,
    n_burnin: int,
    thinning: int,
) -> jax.Array:
    """The composition the run functions document, written with blackjax's own functions."""
    key_init, key_burn_in, key_sampling = jax.random.split(key, 3)
    state = algorithm.init(start, key_init)
    if n_burnin > 0:
        state, _ = run_inference_algorithm(
            key_burn_in, algorithm, n_burnin, initial_state=state, transform=lambda s, i: None
        )
    if thinning > 1:
        algorithm = thin_algorithm(algorithm, thinning, info_transform=lambda info: None)
    _, positions = run_inference_algorithm(
        key_sampling,
        algorithm,
        n_samples,
        initial_state=state,
        transform=lambda s, i: s.position,
    )
    return positions


Runner = Callable[[jax.Array, jax.Array], jax.Array]
START = jnp.array([0.5, -0.25])
RUN = {"n_samples": 6, "n_burnin": 3, "thinning": 2}

RUN_FUNCTIONS: dict[str, tuple[Runner, SamplingAlgorithm]] = {
    "hmc": (
        lambda key, start: hmc_sampling(
            unit_log_density, start, key=key, step_size=0.3, num_integration_steps=5, **RUN
        ),
        blackjax.hmc(unit_log_density, 0.3, jnp.ones(2), 5),
    ),
    "nuts": (
        lambda key, start: nuts_sampling(unit_log_density, start, key=key, step_size=0.3, **RUN),
        blackjax.nuts(unit_log_density, 0.3, jnp.ones(2)),
    ),
    "mala": (
        lambda key, start: mala_sampling(unit_log_density, start, key=key, step_size=0.3, **RUN),
        blackjax.mala(unit_log_density, 0.3),
    ),
    "random walk": (
        lambda key, start: mcmc_sampling(unit_log_density, start, key=key, step_size=0.3, **RUN),
        normal_random_walk(unit_log_density, jnp.asarray(0.3)),
    ),
}


@pytest.mark.parametrize("name", RUN_FUNCTIONS)
def test_a_run_function_is_blackjax_run_from_the_given_start(name: str) -> None:
    run, algorithm = RUN_FUNCTIONS[name]
    key = jax.random.key(3)
    expected = _reference_run(algorithm, START, key, **RUN)
    np.testing.assert_array_equal(np.asarray(run(key, START)), np.asarray(expected))


@pytest.mark.parametrize("name", RUN_FUNCTIONS)
def test_the_same_key_repeats_a_run_and_another_key_changes_it(name: str) -> None:
    run, _ = RUN_FUNCTIONS[name]
    first = run(jax.random.key(1), START)
    assert jnp.array_equal(first, run(jax.random.key(1), START))
    assert not jnp.array_equal(first, run(jax.random.key(2), START))


@pytest.mark.parametrize("name", RUN_FUNCTIONS)
def test_a_run_compiles_and_maps_over_keys(name: str) -> None:
    """One compiled run repeats itself for a key, and a mapped run has a chain per key."""
    run, _ = RUN_FUNCTIONS[name]
    keys = jax.random.split(jax.random.key(5), 3)
    compiled = jax.jit(run)

    first = compiled(keys[0], START)
    assert first.shape == (6, 2)
    assert bool(jnp.all(jnp.isfinite(first)))
    np.testing.assert_array_equal(np.asarray(compiled(keys[0], START)), np.asarray(first))
    assert not jnp.array_equal(compiled(keys[1], START), first)

    mapped = jax.jit(jax.vmap(run, in_axes=(0, None)))(keys, START)
    assert mapped.shape == (3, 6, 2)
    assert bool(jnp.all(jnp.isfinite(mapped)))
    assert not jnp.array_equal(mapped[0], mapped[1])
    assert not jnp.array_equal(mapped[1], mapped[2])


LENGTH_RUNS: dict[str, Callable[[jax.Array, int], jax.Array]] = {
    "hmc": lambda key, n: hmc_sampling(unit_log_density, START, n, key=key, n_burnin=2),
    "nuts": lambda key, n: nuts_sampling(
        unit_log_density, START, n, key=key, n_burnin=2, step_size=0.3
    ),
    "mala": lambda key, n: mala_sampling(unit_log_density, START, n, key=key, n_burnin=2),
    "random walk": lambda key, n: mcmc_sampling(unit_log_density, START, n, key=key, n_burnin=2),
}


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "first call under jit"])
@pytest.mark.parametrize("name", LENGTH_RUNS)
def test_a_longer_run_adds_no_python_work_per_step(name: str, compiled: bool) -> None:
    """The loop is a ``lax.scan``: a step adds no dispatch from Python and no kernel call.

    Counted with substrax: the calls of jit-compiled functions from Python and the Python
    functions started in blackjax, as the slope between a short and a long run. A Python loop
    over a compiled step adds dispatches per step, eagerly and when traced.
    """
    run = LENGTH_RUNS[name]

    def count(n_samples: int) -> dict[str, int]:
        call = (
            jax.jit(lambda key: run(key, n_samples))
            if compiled
            else (lambda key: run(key, n_samples))
        )
        with counted_calls(by_package("blackjax"), weights=JAX_CALL_WEIGHTS) as counts:
            jax.block_until_ready(call(jax.random.key(0)))
        return {name: counts[name] for name in ("jit_dispatch", "blackjax")}

    # An eager ``lax.scan`` is compiled once per length, and that compilation runs Python code:
    # both lengths are run once first, so neither counted pass pays for it.
    count(4)
    count(12)
    assert per_iteration(count, short=4, long=12) == {}


@pytest.mark.parametrize("name", RUN_FUNCTIONS)
def test_a_compiled_run_is_compiled_once_for_every_key(name: str) -> None:
    run, _ = RUN_FUNCTIONS[name]
    compiled = jax.jit(run)
    jax.block_until_ready(compiled(jax.random.key(0), START))
    with expect_compiles(0):
        jax.block_until_ready(compiled(jax.random.key(1), START))


def test_a_gradient_passes_through_a_run() -> None:
    def mean_draw(shift: jax.Array) -> jax.Array:
        target = lambda x: -0.5 * jnp.sum((x - shift) ** 2)
        return hmc_sampling(
            target, START, 20, key=jax.random.key(0), n_burnin=5, step_size=0.3
        ).mean()

    gradient = jax.grad(mean_draw)(jnp.array(1.0))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) > 0.0


def test_a_scalar_start_runs_under_jit_and_returns_scalars() -> None:
    target = lambda x: -0.5 * x**2
    run = jax.jit(
        lambda key: hmc_sampling(target, jnp.array(0.0), 5, key=key, n_burnin=2, step_size=0.3)
    )
    assert run(jax.random.key(0)).shape == (5,)
    nuts = nuts_sampling(
        target, jnp.array(0.0), 5, key=jax.random.key(0), n_burnin=2, step_size=0.3
    )
    assert nuts.shape == (5,)


def test_a_matrix_start_returns_matrices() -> None:
    samples = hmc_sampling(
        unit_log_density, jnp.zeros((3, 4)), 5, key=jax.random.key(0), n_burnin=2, step_size=0.3
    )
    assert samples.shape == (5, 3, 4)


@pytest.mark.parametrize(
    ("position", "size"),
    [
        (jnp.array(0.0), 1),
        (jnp.zeros(3), 3),
        (jnp.zeros((2, 3)), 6),
        ({"a": jnp.zeros(2), "b": jnp.zeros((2, 3))}, 8),
        ((jnp.zeros(2), jnp.zeros(3)), 5),
        ({"a": {"b": jnp.zeros(4)}}, 4),
    ],
)
def test_the_default_metric_is_the_identity_on_the_flattened_position(
    position: object, size: int
) -> None:
    matrix = identity_inverse_mass_matrix(position)
    np.testing.assert_array_equal(np.asarray(matrix), np.ones(size))


def test_the_random_walk_starts_from_the_given_state() -> None:
    """With a proposal of zero width the chain cannot leave its start."""
    start = jnp.array([0.25, -1.5])
    samples = mcmc_sampling(
        unit_log_density, start, 3, key=jax.random.key(0), n_burnin=0, step_size=0.0
    )
    np.testing.assert_array_equal(np.asarray(samples), np.tile(np.asarray(start), (3, 1)))


def test_the_random_walk_accepts_or_rejects_a_whole_state() -> None:
    samples = mcmc_sampling(
        unit_log_density, jnp.zeros(3), 200, key=jax.random.key(4), n_burnin=0, step_size=1.5
    )
    changed = np.asarray(samples[1:] != samples[:-1])
    assert np.all(changed.all(axis=1) | ~changed.any(axis=1))
    assert 0 < changed.all(axis=1).sum() < len(changed)  # some steps accepted, some rejected


# --------------------------------------------------------------------------------------
# The law of the draws
# --------------------------------------------------------------------------------------

LAW_RUN = {"n_samples": 3, "n_burnin": 2, "thinning": 2}

KERNELS: dict[str, Callable[[Callable, jax.Array, jax.Array], jax.Array]] = {
    "hmc": lambda target, key, start: hmc_sampling(
        target, start, key=key, step_size=0.8, num_integration_steps=5, **LAW_RUN
    ),
    "nuts": lambda target, key, start: nuts_sampling(
        target, start, key=key, step_size=0.8, **LAW_RUN
    ),
    "mala": lambda target, key, start: mala_sampling(
        target, start, key=key, step_size=0.8, **LAW_RUN
    ),
    "random walk": lambda target, key, start: mcmc_sampling(
        target, start, key=key, step_size=1.5, **LAW_RUN
    ),
}


def _exact_starts(seed: int) -> tuple[jax.Array, jax.Array]:
    key_start, key_run = jax.random.split(jax.random.key(seed))
    starts = MEAN + SCALE * jax.random.normal(key_start, (CHAINS, 1))
    return starts, jax.random.split(key_run, CHAINS)


def _sup_distance(draws: jax.Array) -> float:
    return sup_distance(np.asarray(draws[:, 0]), stats.norm(MEAN, SCALE).cdf)


def _last_draws(name: str, target: Callable, keys: jax.Array, starts: jax.Array) -> jax.Array:
    kernel = KERNELS[name]
    return jax.jit(jax.vmap(lambda key, start: kernel(target, key, start)))(keys, starts)[:, -1]


@pytest.mark.parametrize("name", KERNELS)
def test_a_chain_started_in_the_target_stays_in_the_target(name: str) -> None:
    starts, keys = _exact_starts(seed=7)
    draws = _last_draws(name, log_density, keys, starts)
    assert _sup_distance(draws) < BOUND
    assert float(jnp.mean(draws != starts)) > 0.5  # the marginal test cannot see a frozen chain


def test_the_first_returned_draw_is_in_the_target_too() -> None:
    starts, keys = _exact_starts(seed=7)
    kernel = KERNELS["hmc"]
    first = jax.jit(jax.vmap(lambda key, start: kernel(log_density, key, start)))(keys, starts)
    assert _sup_distance(first[:, 0]) < BOUND


@pytest.mark.parametrize("name", ["hmc", "mala"])
def test_a_kernel_for_a_density_half_again_too_wide_is_rejected(name: str) -> None:
    """Control: starts from N(MEAN, SCALE), kernel targeting N(MEAN, 1.5 * SCALE)."""
    wide = lambda x: -0.5 * jnp.sum(((x - MEAN) / (1.5 * SCALE)) ** 2)
    starts, keys = _exact_starts(seed=7)
    assert _sup_distance(_last_draws(name, wide, keys, starts)) > 2 * BOUND


def test_chains_that_share_one_key_are_rejected() -> None:
    """Control: independence across chains needs one key per chain."""
    starts, keys = _exact_starts(seed=7)
    shared = jnp.broadcast_to(keys[0], keys.shape)
    assert _sup_distance(_last_draws("random walk", log_density, shared, starts)) > 2 * BOUND


def test_a_chain_given_one_key_for_every_step_is_rejected() -> None:
    """Control: the planted defect the key scheme exists to prevent."""
    kernel = normal_random_walk(log_density, jnp.asarray(1.5))

    def reusing_step(rng_key: jax.Array, state: NamedTuple) -> tuple[NamedTuple, None]:
        del rng_key
        new_state, _ = kernel.step(jax.random.key(0), state)
        return new_state, None

    broken = SamplingAlgorithm(kernel.init, reusing_step)
    starts, keys = _exact_starts(seed=7)
    length = ChainLength(n_samples=1, n_burnin=7)
    draws = jax.jit(jax.vmap(lambda key, start: run_chain(broken, start, length, key=key)))(
        keys, starts
    )[:, -1]
    assert _sup_distance(draws) > 2 * BOUND
