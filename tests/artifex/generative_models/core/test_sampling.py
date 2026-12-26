"""Tests for sampling utilities."""

import inspect

import jax
import jax.numpy as jnp
import pytest

from artifex.generative_models.core.sampling.ode import euler_step, ode_sampling, rk4_step
from artifex.generative_models.core.sampling.sde import (
    euler_maruyama_step,
    milstein_step,
    sde_sampling,
)

# Import test fixtures
from tests.artifex.generative_models.utils.test_fixtures import get_rng_key


class TestODESampling:
    """Test cases for ODE-based sampling."""

    def test_ode_sampling_basic(self):
        """Test basic ODE-based sampling."""
        key = get_rng_key(8)  # Different seed

        # Function defining the vector field (e.g., score function)
        def score_fn(x, t):
            # Simple test score function that pushes toward the origin
            return -x

        # Sample using ODE solver
        n_samples = 100
        t_span = (0.0, 1.0)
        init_noise = jax.random.normal(key, (n_samples, 2))

        samples = ode_sampling(score_fn, init_noise, t_span)

        # Check shape
        assert samples.shape == (n_samples, 2)

        # For this score function,
        # final values should be closer to origin than initial
        init_norm = jnp.linalg.norm(init_noise, axis=1)
        final_norm = jnp.linalg.norm(samples, axis=1)
        assert jnp.mean(final_norm) < jnp.mean(init_norm)

    def test_ode_solver_methods(self):
        """Test ODE-based sampling with different solver methods."""
        key = get_rng_key(9)  # Different seed

        # Function defining the vector field
        def score_fn(x, t):
            return -x

        # Sample using different ODE solvers
        n_samples = 100
        t_span = (0.0, 1.0)
        init_noise = jax.random.normal(key, (n_samples, 2))

        # Try different methods
        rk4_samples = ode_sampling(score_fn, init_noise, t_span, method="rk4")
        euler_samples = ode_sampling(score_fn, init_noise, t_span, method="euler")

        # Check shapes
        assert rk4_samples.shape == (n_samples, 2)
        assert euler_samples.shape == (n_samples, 2)

        # Both should move toward the origin
        init_norm = jnp.linalg.norm(init_noise, axis=1)
        rk4_norm = jnp.linalg.norm(rk4_samples, axis=1)
        euler_norm = jnp.linalg.norm(euler_samples, axis=1)

        assert jnp.mean(rk4_norm) < jnp.mean(init_norm)
        assert jnp.mean(euler_norm) < jnp.mean(init_norm)

        # Different random seeds can lead to different relative performance
        # between the methods, so we'll check they both decrease the norm
        # but not compare them directly


class TestSDESampling:
    """Test cases for SDE-based sampling."""

    def test_sde_sampling_basic(self):
        """Test basic SDE-based sampling."""
        key = get_rng_key(10)  # Different seed

        def drift_fn(x, t):
            # Pull toward origin with strength proportional to distance
            return -x

        def diffusion_fn(x, t):
            # Constant noise level
            return jnp.ones_like(x) * 0.1

        # Sample using SDE solver
        n_samples = 100
        n_steps = 100
        t_span = (0.0, 1.0)
        init_noise = jax.random.normal(key, (n_samples, 2))

        samples = sde_sampling(drift_fn, diffusion_fn, init_noise, t_span, n_steps=n_steps, key=key)

        # Check shape
        assert samples.shape == (n_samples, 2)

        # Should move toward the origin overall due to drift
        init_norm = jnp.linalg.norm(init_noise, axis=1)
        final_norm = jnp.linalg.norm(samples, axis=1)
        assert jnp.mean(final_norm) < jnp.mean(init_norm)

    def test_sde_time_dependent_coefficients(self):
        """Test SDE sampling with time-dependent coefficients."""
        key = get_rng_key(11)  # Different seed

        def drift_fn(x, t):
            # Stronger pull toward origin as t increases
            return -x * (1.0 + t)

        def diffusion_fn(x, t):
            # Decreasing noise level over time
            return jnp.ones_like(x) * (0.2 * (1.0 - t) + 0.01)

        # Sample using SDE solver
        n_samples = 100
        n_steps = 100
        t_span = (0.0, 1.0)
        init_noise = jax.random.normal(key, (n_samples, 2))

        samples = sde_sampling(drift_fn, diffusion_fn, init_noise, t_span, n_steps=n_steps, key=key)

        # Check shape
        assert samples.shape == (n_samples, 2)

        # Should move toward the origin overall due to drift
        init_norm = jnp.linalg.norm(init_noise, axis=1)
        final_norm = jnp.linalg.norm(samples, axis=1)
        assert jnp.mean(final_norm) < jnp.mean(init_norm)

    def test_ode_sampling_exposes_expected_parameters(self):
        """ODE sampling should expose its live parameter set."""
        assert set(inspect.signature(ode_sampling).parameters) == {
            "vector_field_fn",
            "init_state",
            "t_span",
            "method",
            "n_steps",
            "return_trajectory",
        }


class TestSamplingJAXTransformCompatibility:
    """Sampling steps used inside compiled loops should keep transform support."""

    @pytest.mark.parametrize(
        ("name", "step_fn"),
        [
            (
                "euler",
                lambda state: euler_step(
                    state,
                    0.2,
                    0.1,
                    lambda values, time: -0.5 * values + time,
                ),
            ),
            (
                "rk4",
                lambda state: rk4_step(
                    state,
                    0.2,
                    0.1,
                    lambda values, time: -0.5 * values + time,
                ),
            ),
            (
                "ode_sampling",
                lambda state: ode_sampling(
                    lambda values, time: -0.5 * values + time,
                    state,
                    (0.0, 0.4),
                    method="rk4",
                    n_steps=4,
                ),
            ),
        ],
    )
    def test_ode_steps_are_jittable_and_differentiable(self, name, step_fn):
        state = jnp.array([0.25, -0.75], dtype=jnp.float32)

        def scalar_loss(values):
            return jnp.sum(step_fn(values))

        compiled_value = jax.jit(scalar_loss)(state)
        gradients = jax.grad(scalar_loss)(state)

        assert name
        assert compiled_value.shape == ()
        assert jnp.isfinite(compiled_value)
        assert gradients.shape == state.shape
        assert jnp.all(jnp.isfinite(gradients))

    @pytest.mark.parametrize(
        ("name", "step_fn"),
        [
            (
                "euler_maruyama",
                lambda state, key: euler_maruyama_step(
                    state,
                    0.1,
                    0.05,
                    lambda values, time: -values + time,
                    lambda values, _time: jnp.ones_like(values) * 0.2,
                    key=key,
                ),
            ),
            (
                "milstein",
                lambda state, key: milstein_step(
                    state,
                    0.1,
                    0.05,
                    lambda values, time: -values + time,
                    lambda values, _time: jnp.ones_like(values) * 0.2,
                    lambda values, _time: jnp.zeros_like(values),
                    key=key,
                ),
            ),
        ],
    )
    def test_sde_steps_are_jittable_and_differentiable(self, name, step_fn):
        state = jnp.array([0.25, -0.75], dtype=jnp.float32)
        key = get_rng_key(14)

        def scalar_loss(values):
            return jnp.sum(step_fn(values, key))

        compiled_value = jax.jit(scalar_loss)(state)
        gradients = jax.grad(scalar_loss)(state)

        assert name
        assert compiled_value.shape == ()
        assert jnp.isfinite(compiled_value)
        assert gradients.shape == state.shape
        assert jnp.all(jnp.isfinite(gradients))
