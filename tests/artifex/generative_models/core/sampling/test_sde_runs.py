"""``sde_sampling`` integrates a fixed grid in one scan, with one key per step.

A fixed-step solver may draw independent Brownian increments (Kidger et al. 2021, "Efficient and
accurate gradients for neural SDEs"); each step's key comes from the run's key in one split, and
the time of step ``i`` is ``t_start + i * dt``. The run is compared with that loop written out,
and its law with the scheme's own: for ``dX = -theta X dt + sigma dW`` from a fixed start,
Euler-Maruyama gives exactly ``X_n ~ N(a^n x_0, sigma^2 h (1 - a^(2n)) / (1 - a^2))`` with
``a = 1 - theta h`` (a linear Gaussian recursion; valid for ``theta h`` not in ``{0, 2}``), so
the comparison needs no discretisation tolerance.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from substrax.testing import by_package, counted_calls, per_iteration
from substrax.testing.compiles import expect_compiles
from substrax.testing.jax_calls import JAX_CALL_WEIGHTS

from artifex.generative_models.core.sampling.sde import (
    euler_maruyama_step,
    milstein_step,
    sde_sampling,
)
from tests.artifex.generative_models.core.sampling.law import dkw_bound, sup_distance


START = jnp.array([1.0, -0.5])
SPAN = (0.25, 1.0)


def drift(x: jax.Array, t: jax.Array) -> jax.Array:
    return -x * (1.0 + t)


def diffusion(x: jax.Array, t: jax.Array) -> jax.Array:
    return 0.3 * (1.0 + jnp.abs(x)) * (2.0 - t)


def diffusion_gradient(x: jax.Array, t: jax.Array) -> jax.Array:
    return 0.3 * jnp.sign(x) * (2.0 - t)


ROUNDING_STEPS = 8
"""Float32 operations in one step of either scheme, with room for the scheme's own terms.

A compiled scan and the same steps run one by one round differently, so the comparison allows
this many units of float32 rounding per step on the size of the path, summed over the steps.
"""


def _reference(key: jax.Array, n_steps: int, step: Callable[..., jax.Array]) -> jax.Array:
    """The documented loop: one key per step from one split, time from the step's index."""
    t_start, t_end = SPAN
    dt = (t_end - t_start) / n_steps
    keys = jax.random.split(key, n_steps)
    states = [START]
    for index in range(n_steps):
        time = t_start + jnp.asarray(index) * dt
        states.append(step(states[-1], time, dt, keys[index]))
    return jnp.stack(states)


def _euler_maruyama(x: jax.Array, t: jax.Array, dt: float, key: jax.Array) -> jax.Array:
    return euler_maruyama_step(x, t, dt, drift, diffusion, key=key)


def _milstein(x: jax.Array, t: jax.Array, dt: float, key: jax.Array) -> jax.Array:
    return milstein_step(x, t, dt, drift, diffusion, key=key)


def _milstein_with_derivative(x: jax.Array, t: jax.Array, dt: float, key: jax.Array) -> jax.Array:
    return milstein_step(x, t, dt, drift, diffusion, diffusion_gradient, key=key)


@pytest.mark.parametrize(
    ("method", "step", "gradient"),
    [
        ("euler_maruyama", _euler_maruyama, None),
        ("milstein", _milstein, None),
        ("milstein", _milstein_with_derivative, diffusion_gradient),
    ],
)
def test_a_run_is_the_step_applied_on_the_grid_with_one_key_per_step(
    method: str, step: Callable[..., jax.Array], gradient: Callable[..., jax.Array] | None
) -> None:
    key = jax.random.key(2)
    n_steps = 7
    expected = np.asarray(_reference(key, n_steps, step), dtype=np.float64)
    options = {"n_steps": n_steps, "method": method, "diffusion_grad_fn": gradient}

    final = sde_sampling(drift, diffusion, START, SPAN, key=key, **options)
    path, times = sde_sampling(
        drift, diffusion, START, SPAN, key=key, return_trajectory=True, **options
    )

    bound = (
        n_steps
        * ROUNDING_STEPS
        * float(np.finfo(np.float32).eps)
        * max(1.0, np.abs(expected).max())
    )
    assert path.shape == (n_steps + 1, 2)
    np.testing.assert_array_equal(np.asarray(path[0]), np.asarray(START))
    assert np.abs(np.asarray(path, np.float64) - expected).max() <= bound
    np.testing.assert_array_equal(np.asarray(final), np.asarray(path[-1]))
    np.testing.assert_allclose(
        np.asarray(times), np.linspace(SPAN[0], SPAN[1], n_steps + 1), rtol=1e-6
    )


def test_a_run_with_another_keys_noise_is_outside_the_rounding_bound() -> None:
    """Control: the bound above tells one key scheme from another."""
    n_steps = 7
    expected = np.asarray(_reference(jax.random.key(2), n_steps, _euler_maruyama), np.float64)
    other = sde_sampling(
        drift,
        diffusion,
        START,
        SPAN,
        key=jax.random.key(3),
        n_steps=n_steps,
        return_trajectory=True,
    )[0]
    bound = (
        n_steps
        * ROUNDING_STEPS
        * float(np.finfo(np.float32).eps)
        * max(1.0, np.abs(expected).max())
    )
    assert np.abs(np.asarray(other, np.float64) - expected).max() > 1e4 * bound


def test_the_same_key_repeats_a_run_and_another_key_changes_it() -> None:
    def run(seed: int) -> jax.Array:
        return sde_sampling(drift, diffusion, START, SPAN, key=jax.random.key(seed), n_steps=5)

    assert jnp.array_equal(run(1), run(1))
    assert not jnp.array_equal(run(1), run(2))


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown method"):
        sde_sampling(drift, diffusion, START, SPAN, key=jax.random.key(0), method="heun")  # pyright: ignore[reportArgumentType]


def test_a_run_compiles_maps_over_keys_and_differentiates() -> None:
    def run(key: jax.Array) -> jax.Array:
        return sde_sampling(drift, diffusion, START, SPAN, key=key, n_steps=6)

    key = jax.random.key(4)
    keys = jax.random.split(key, 3)
    eager = run(key)
    bound = (
        6 * ROUNDING_STEPS * float(np.finfo(np.float32).eps) * max(1.0, float(jnp.abs(eager).max()))
    )
    assert float(jnp.abs(jax.jit(run)(key) - eager).max()) <= bound
    mapped = jax.vmap(run)(keys)
    assert mapped.shape == (3, 2)
    assert float(jnp.abs(mapped[0] - run(keys[0])).max()) <= bound

    def final_sum(rate: jax.Array) -> jax.Array:
        return sde_sampling(
            lambda x, t: -rate * x, diffusion, START, SPAN, key=key, n_steps=6
        ).sum()

    assert bool(jnp.isfinite(jax.grad(final_sum)(jnp.array(1.0))))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "first call under jit"])
def test_a_longer_run_adds_no_python_work_per_step(compiled: bool) -> None:
    """The loop is a ``lax.scan``: a step adds no dispatch of a compiled function from Python."""

    def count(n_steps: int) -> dict[str, int]:
        def run(key: jax.Array) -> jax.Array:
            return sde_sampling(drift, diffusion, START, SPAN, key=key, n_steps=n_steps)

        call = jax.jit(run) if compiled else run
        with counted_calls(by_package("artifex"), weights=JAX_CALL_WEIGHTS) as counts:
            jax.block_until_ready(call(jax.random.key(0)))
        return {name: counts[name] for name in ("jit_dispatch", "artifex")}

    # An eager ``lax.scan`` is compiled once per length; both lengths are run once first.
    count(4)
    count(12)
    assert per_iteration(count, short=4, long=12) == {}


def test_a_compiled_run_is_compiled_once_for_every_key() -> None:
    compiled = jax.jit(lambda key: sde_sampling(drift, diffusion, START, SPAN, key=key, n_steps=6))
    jax.block_until_ready(compiled(jax.random.key(0)))
    with expect_compiles(0):
        jax.block_until_ready(compiled(jax.random.key(1)))


# --------------------------------------------------------------------------------------
# The law of Euler-Maruyama on an Ornstein-Uhlenbeck process
# --------------------------------------------------------------------------------------

PATHS = 20_000
THETA, SIGMA, STEP, STEPS, X0 = 1.0, 0.7, 0.01, 100, 1.0


def _final_states() -> np.ndarray:
    keys = jax.random.split(jax.random.key(7), PATHS)

    def run(key: jax.Array) -> jax.Array:
        return sde_sampling(
            lambda x, t: -THETA * x,
            lambda x, t: SIGMA * jnp.ones_like(x),
            jnp.array([X0]),
            (0.0, STEPS * STEP),
            key=key,
            n_steps=STEPS,
        )

    return np.asarray(jax.jit(jax.vmap(run))(keys)[:, 0])


def _scheme_law(scale: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    contraction = 1.0 - THETA * STEP
    assert THETA * STEP not in (0.0, 2.0)
    mean = contraction**STEPS * X0
    variance = SIGMA**2 * STEP * (1 - contraction ** (2 * STEPS)) / (1 - contraction**2)
    return stats.norm(mean, scale * math.sqrt(variance)).cdf


def test_euler_maruyama_paths_follow_the_schemes_own_law() -> None:
    assert sup_distance(_final_states(), _scheme_law()) < dkw_bound(PATHS)


def test_a_law_a_fifth_too_wide_is_rejected() -> None:
    """Control: the comparison resolves a standard deviation 1.2 times off."""
    assert sup_distance(_final_states(), _scheme_law(scale=1.2)) > 2 * dkw_bound(PATHS)
