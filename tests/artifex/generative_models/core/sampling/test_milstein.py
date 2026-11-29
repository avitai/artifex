"""The Milstein step's correction uses the exact derivative of the diffusion.

The step is the Ito form for diagonal (commutative) noise,

    x + f dt + g dW + 0.5 * g * dg/dx * (dW**2 - dt),

as diffrax's ``ItoMilstein`` (``diffrax/_solver/milstein.py``). When no derivative is passed
the step takes ``g * dg/dx`` as a Jacobian-vector product of the diffusion with itself, which
equals the per-coordinate product whenever each coordinate's diffusion depends on that
coordinate alone.

* The step with no derivative passed is compared with the step written in float64 from the
  diffusion's closed-form derivative, at the float32 limit for the step's condition and at
  several magnitudes of the state (a forward difference with a fixed step loses the derivative
  there).
* The scheme converges strongly at order 1 on geometric Brownian motion, whose exact solution
  on the same Brownian path is known; Euler-Maruyama, at order 1/2, is the control. A measured
  order must be nearer its scheme's theoretical order than the other scheme's (within 0.25),
  over the whole range of resolutions and between every pair of them, and the finest error
  must stand well above float32 rounding.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.validation.convergence import check_convergence
from substrax.testing.accuracy import (
    assert_forward_error,
    forward_error_ratio,
    THRESHOLD,
    unit_roundoff,
)

from artifex.generative_models.core.sampling import milstein_step, sde_sampling


def drift(x: jax.Array, t: jax.Array | float) -> jax.Array:
    del t
    return -0.5 * x


class Step(NamedTuple):
    """One Ito-Milstein step in float64 from its closed-form terms, and its condition."""

    value: np.ndarray
    condition: float


def _reference_step(
    state: jax.Array,
    key: jax.Array,
    dt: float,
    diffusion: np.ndarray,
    derivative: np.ndarray,
    *,
    corrected: bool = True,
) -> Step:
    """The step for drift ``-x / 2`` with the diffusion and its derivative given in float64.

    The increment is ``sqrt(dt)`` times the standard normal the step draws from ``key``. The
    step is a sum of four terms, so its condition is the summed magnitudes of the terms over
    the size of the result (Higham, *Accuracy and Stability of Numerical Algorithms*, section
    4.2). Nothing here calls ``jax.jvp`` or the function under test.
    """
    x = np.asarray(state, np.float64)
    increment = math.sqrt(dt) * np.asarray(jax.random.normal(key, state.shape), np.float64)
    terms = [x, -0.5 * x * dt, diffusion * increment]
    if corrected:
        terms.append(0.5 * diffusion * derivative * (increment**2 - dt))
    value = sum(terms)
    magnitude = sum(float(np.abs(term).sum()) for term in terms)
    condition = magnitude / float(np.abs(value).sum())
    # At least 1 by the triangle inequality; a float64 rounding below it is clamped, and
    # anything further below is a defect in this reference.
    assert condition > 1.0 - THRESHOLD * unit_roundoff(np.float64), condition
    return Step(value, max(1.0, condition))


def linear_diffusion(x: jax.Array, t: jax.Array | float) -> jax.Array:
    del t
    return 0.5 * x


@pytest.mark.parametrize("magnitude", [1.0, 10.0, 100.0])
def test_a_linear_diffusion_gets_its_exact_derivative_at_every_magnitude(magnitude: float) -> None:
    state = jnp.array([magnitude, -2.0 * magnitude], dtype=jnp.float32)
    key = jax.random.key(0)
    x = np.asarray(state, np.float64)
    reference = _reference_step(state, key, 0.1, 0.5 * x, 0.5 * np.ones_like(x))

    computed = milstein_step(state, 0.0, 0.1, drift, linear_diffusion, key=key)
    assert_forward_error(
        computed, reference.value, condition=reference.condition, what="the Milstein step"
    )


def test_a_nonlinear_time_dependent_diffusion_gets_its_exact_derivative() -> None:
    state = jnp.array([0.3, -1.7, 40.0], dtype=jnp.float32)
    key = jax.random.key(1)
    time = 0.25

    def diffusion(x: jax.Array, t: jax.Array | float) -> jax.Array:
        return (1.0 + t) * (1.5 + jnp.sin(x))

    x = np.asarray(state, np.float64)
    reference = _reference_step(
        state, key, 0.1, (1.0 + time) * (1.5 + np.sin(x)), (1.0 + time) * np.cos(x)
    )

    computed = milstein_step(state, time, 0.1, drift, diffusion, key=key)
    assert_forward_error(
        computed, reference.value, condition=reference.condition, what="the Milstein step"
    )


def test_a_step_without_the_correction_fails_the_comparison() -> None:
    """Control: the comparisons above refuse the Euler-Maruyama step."""
    state = jnp.array([100.0, -200.0], dtype=jnp.float32)
    key = jax.random.key(0)
    x = np.asarray(state, np.float64)
    reference = _reference_step(state, key, 0.1, 0.5 * x, 0.5 * np.ones_like(x))

    without = milstein_step(state, 0.0, 0.1, drift, linear_diffusion, lambda x, t: 0.0 * x, key=key)
    ratio = forward_error_ratio(without, reference.value, condition=reference.condition)
    assert ratio > THRESHOLD


def test_the_default_derivative_passes_through_jit_vmap_and_grad() -> None:
    def step(state: jax.Array, key: jax.Array) -> jax.Array:
        return milstein_step(state, 0.0, 0.1, drift, linear_diffusion, key=key)

    states = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    keys = jax.random.split(jax.random.key(2), 2)
    mapped = jax.jit(jax.vmap(step))(states, keys)
    assert mapped.shape == (2, 2)
    # Each row of the compiled, mapped step against the float64 step, as the unbatched call is.
    for row in range(2):
        x = np.asarray(states[row], np.float64)
        reference = _reference_step(states[row], keys[row], 0.1, 0.5 * x, 0.5 * np.ones_like(x))
        for what, computed in (
            ("a row of the mapped step", mapped[row]),
            ("the unbatched step", step(states[row], keys[row])),
        ):
            assert_forward_error(
                computed, reference.value, condition=reference.condition, what=what
            )
    gradient = jax.grad(lambda s: step(s, keys[0]).sum())(states[0])
    assert bool(jnp.all(jnp.isfinite(gradient)))


# --------------------------------------------------------------------------------------
# Strong order on geometric Brownian motion
# --------------------------------------------------------------------------------------

MU, SIGMA, X0, HORIZON = 0.5, 0.5, 100.0, 1.0
PATHS = 2_000
RESOLUTIONS = (16, 32, 64, 128, 256)


def _mean_endpoint_error(method: str, n_steps: int) -> float:
    """Mean absolute error at the horizon against the exact solution on the same path.

    ``sde_sampling`` gives step ``i`` the key ``split(key, n_steps)[i]`` and draws its
    increment as ``sqrt(dt) * normal(that key)``, so the path's endpoint ``W_T`` is rebuilt
    from the same keys.
    """
    dt = HORIZON / n_steps

    def one_path(key: jax.Array) -> jax.Array:
        numerical = sde_sampling(
            lambda x, t: MU * x,
            lambda x, t: SIGMA * x,
            jnp.array([X0], dtype=jnp.float32),
            (0.0, HORIZON),
            key=key,
            n_steps=n_steps,
            method=method,  # pyright: ignore[reportArgumentType]
        )
        increments = jax.vmap(lambda k: jax.random.normal(k, (1,)))(jax.random.split(key, n_steps))
        w_end = math.sqrt(dt) * increments.sum()
        exact = X0 * jnp.exp((MU - 0.5 * SIGMA**2) * HORIZON + SIGMA * w_end)
        return jnp.abs(numerical[0] - exact)

    keys = jax.random.split(jax.random.key(7), PATHS)
    return float(jax.jit(jax.vmap(one_path))(keys).mean())


THEORETICAL_ORDERS = {"euler_maruyama": 0.5, "milstein": 1.0}
DECISION_HALF_WIDTH = 0.25
"""Half the distance between the two theoretical orders: a measured order within it is nearer
its own scheme's order than the other's."""


def _orders(method: str) -> tuple[list[float], float, list[float]]:
    """The errors, the order over the whole range and the order between each pair."""
    errors = [_mean_endpoint_error(method, n) for n in RESOLUTIONS]
    # The step halves between resolutions, so the mean log-reduction per refinement, which is
    # what calibrax reports as the rate, is order * log(2).
    rate = check_convergence({method: errors}, tolerances=()).rates[method]
    pairwise = [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    return errors, rate / math.log(2.0), pairwise


@pytest.mark.parametrize("method", THEORETICAL_ORDERS)
def test_a_scheme_converges_strongly_at_its_own_order_and_not_the_other_s(method: str) -> None:
    errors, order, pairwise = _orders(method)
    expected = THEORETICAL_ORDERS[method]

    # Above the float32 rounding floor: the endpoint is of size X0 * exp(MU) at most in the
    # mean, and each of the n steps contributes up to half a unit of rounding on it.
    floor = X0 * math.exp(MU) * unit_roundoff(np.float32) * RESOLUTIONS[-1]
    assert errors[-1] > 10.0 * floor

    assert abs(order - expected) < DECISION_HALF_WIDTH
    # Every refinement on its own decides the same way, so the range is asymptotic throughout.
    assert all(abs(rate - expected) < DECISION_HALF_WIDTH for rate in pairwise)
