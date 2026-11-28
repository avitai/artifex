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
  on the same Brownian path is known; Euler-Maruyama, at order 1/2, is the control. The window
  around the theoretical order is diffrax's (``test/test_sde1.py``: within 0.4).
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

ORDER_WINDOW = 0.4
"""diffrax's acceptance window around a solver's theoretical strong order."""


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


def _strong_order(method: str) -> float:
    errors = [_mean_endpoint_error(method, n) for n in RESOLUTIONS]
    # The step halves between resolutions, so the mean log-reduction per refinement is
    # order * log(2).
    rate = check_convergence({method: errors}, tolerances=()).rates[method]
    return rate / math.log(2.0)


def test_milstein_converges_strongly_at_order_one() -> None:
    assert abs(_strong_order("milstein") - 1.0) < ORDER_WINDOW


def test_euler_maruyama_converges_at_order_one_half_and_is_told_apart() -> None:
    order = _strong_order("euler_maruyama")
    assert abs(order - 0.5) < ORDER_WINDOW
    assert abs(order - 1.0) > ORDER_WINDOW
