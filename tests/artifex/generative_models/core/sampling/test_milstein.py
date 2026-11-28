"""The Milstein step's correction uses the exact derivative of the diffusion.

The step is the Ito form for diagonal (commutative) noise,

    x + f dt + g dW + 0.5 * g * dg/dx * (dW**2 - dt),

as diffrax's ``ItoMilstein`` (``diffrax/_solver/milstein.py``). When no derivative is passed
the step takes ``g * dg/dx`` as a Jacobian-vector product of the diffusion with itself, which
equals the per-coordinate product whenever each coordinate's diffusion depends on that
coordinate alone.

* The step with no derivative passed equals the step with the exact derivative passed, at
  several magnitudes of the state in float32 (a forward difference with a fixed step loses the
  derivative there).
* The scheme converges strongly at order 1 on geometric Brownian motion, whose exact solution
  on the same Brownian path is known; Euler-Maruyama, at order 1/2, is the control. A measured
  order must be nearer its scheme's theoretical order than the other scheme's (within 0.25),
  over the whole range of resolutions and between every pair of them, and the finest error
  must stand well above float32 rounding.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.validation.convergence import check_convergence

from artifex.generative_models.core.sampling import milstein_step, sde_sampling


ROUNDING_STEPS = 16
"""Float32 operations in one Milstein step, with room for the diffusion's own."""


def _bound(reference: jax.Array) -> float:
    scale = max(1.0, float(jnp.abs(reference).max()))
    return ROUNDING_STEPS * float(np.finfo(np.float32).eps) * scale


def drift(x: jax.Array, t: jax.Array | float) -> jax.Array:
    del t
    return -0.5 * x


@pytest.mark.parametrize("magnitude", [1.0, 10.0, 100.0])
def test_a_linear_diffusion_gets_its_exact_derivative_at_every_magnitude(magnitude: float) -> None:
    state = jnp.array([magnitude, -2.0 * magnitude], dtype=jnp.float32)
    key = jax.random.key(0)

    def diffusion(x: jax.Array, t: jax.Array | float) -> jax.Array:
        del t
        return 0.5 * x

    expected = milstein_step(
        state, 0.0, 0.1, drift, diffusion, lambda x, t: 0.5 * jnp.ones_like(x), key=key
    )
    computed = milstein_step(state, 0.0, 0.1, drift, diffusion, key=key)
    assert float(jnp.abs(computed - expected).max()) <= _bound(expected)


def test_a_nonlinear_time_dependent_diffusion_gets_its_exact_derivative() -> None:
    state = jnp.array([0.3, -1.7, 40.0], dtype=jnp.float32)
    key = jax.random.key(1)

    def diffusion(x: jax.Array, t: jax.Array | float) -> jax.Array:
        return (1.0 + t) * (1.5 + jnp.sin(x))

    def derivative(x: jax.Array, t: jax.Array | float) -> jax.Array:
        return (1.0 + t) * jnp.cos(x)

    expected = milstein_step(state, 0.25, 0.1, drift, diffusion, derivative, key=key)
    computed = milstein_step(state, 0.25, 0.1, drift, diffusion, key=key)
    assert float(jnp.abs(computed - expected).max()) <= _bound(expected)


def test_the_correction_is_not_the_euler_maruyama_step() -> None:
    """Control: the two comparisons above would not pass on a step with no correction."""
    state = jnp.array([100.0, -200.0], dtype=jnp.float32)
    key = jax.random.key(0)

    def diffusion(x: jax.Array, t: jax.Array | float) -> jax.Array:
        del t
        return 0.5 * x

    with_correction = milstein_step(state, 0.0, 0.1, drift, diffusion, key=key)
    without = milstein_step(state, 0.0, 0.1, drift, diffusion, lambda x, t: 0.0 * x, key=key)
    assert float(jnp.abs(with_correction - without).max()) > 1e3 * _bound(with_correction)


def test_the_default_derivative_passes_through_jit_vmap_and_grad() -> None:
    def diffusion(x: jax.Array, t: jax.Array | float) -> jax.Array:
        del t
        return 0.5 * x

    def step(state: jax.Array, key: jax.Array) -> jax.Array:
        return milstein_step(state, 0.0, 0.1, drift, diffusion, key=key)

    states = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    keys = jax.random.split(jax.random.key(2), 2)
    mapped = jax.jit(jax.vmap(step))(states, keys)
    assert mapped.shape == (2, 2)
    np.testing.assert_allclose(
        np.asarray(mapped[1]), np.asarray(step(states[1], keys[1])), rtol=1e-6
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
    floor = X0 * math.exp(MU) * 0.5 * float(np.finfo(np.float32).eps) * RESOLUTIONS[-1]
    assert errors[-1] > 10.0 * floor

    assert abs(order - expected) < DECISION_HALF_WIDTH
    # Every refinement on its own decides the same way, so the range is asymptotic throughout.
    assert all(abs(rate - expected) < DECISION_HALF_WIDTH for rate in pairwise)
