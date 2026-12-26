"""Shapes and options of the HMC, NUTS and MALA run functions.

The key and target contract is in ``test_sampling_contract.py``; the loop, the transformations
and the law of the draws are in ``test_chain_runs.py``.
"""

import inspect

import jax
import jax.numpy as jnp

from artifex.generative_models.core.distributions import Mixture, Normal
from artifex.generative_models.core.sampling.blackjax_samplers import (
    hmc_sampling,
    mala_sampling,
    nuts_sampling,
)


# =============================================================================
# Test Utilities
# =============================================================================


def simple_log_prob(x):
    """Simple negative quadratic log probability (standard normal)."""
    return -0.5 * jnp.sum(x**2)


def create_normal_logprob(mean=None, scale=None):
    """Create a normal distribution log probability function.

    Args:
        mean: Mean of the distribution. Default is [0, 0].
        scale: Scale of the distribution. Default is [1, 1].

    Returns:
        A function that computes the log probability of a point.
    """
    if mean is None:
        mean = jnp.array([0.0, 0.0])
    if scale is None:
        scale = jnp.array([1.0, 1.0])

    def log_prob_fn(x):
        dist = Normal(loc=mean, scale=scale)
        return jnp.sum(dist.log_prob(x))

    return log_prob_fn


# =============================================================================
# Test hmc_sampling function
# =============================================================================


class TestHMCSamplingFunction:
    """Test suite for hmc_sampling high-level function."""

    def test_hmc_sampling_basic(self):
        """Test basic HMC sampling."""
        log_prob_fn = create_normal_logprob(mean=jnp.array([0.0]), scale=jnp.array([1.0]))
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = hmc_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=50,
            n_burnin=10,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert samples.shape == (50, 1)
        assert jnp.all(jnp.isfinite(samples))

    def test_hmc_sampling_with_distribution(self):
        """A distribution with independent coordinates is a target as the sum of its log_prob."""
        dist = Normal(loc=jnp.zeros(2), scale=jnp.ones(2))
        init_state = jnp.zeros(2)
        key = jax.random.key(42)

        samples = hmc_sampling(
            lambda x: dist.log_prob(x).sum(),
            init_state,
            key=key,
            n_samples=30,
            n_burnin=10,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert samples.shape == (30, 2)

    def test_hmc_sampling_scalar_init(self):
        """Test HMC sampling with scalar initial state."""

        def scalar_log_prob(x):
            return -0.5 * x**2

        init_state = jnp.array(0.0)
        key = jax.random.key(42)

        samples = hmc_sampling(
            scalar_log_prob,
            init_state,
            key=key,
            n_samples=30,
            n_burnin=10,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert samples.shape == (30,)

    def test_hmc_sampling_with_thinning(self):
        """Test HMC sampling with thinning."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = hmc_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=10,
            step_size=0.1,
            num_integration_steps=5,
            thinning=2,
        )

        assert samples.shape == (20, 1)

    def test_hmc_sampling_no_burnin(self):
        """Test HMC sampling with zero burnin."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = hmc_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=0,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert samples.shape == (20, 1)

    def test_hmc_sampling_custom_mass_matrix(self):
        """Test HMC sampling with custom inverse mass matrix."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0, 0.0])
        key = jax.random.key(42)

        samples = hmc_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=10,
            step_size=0.1,
            num_integration_steps=5,
            inverse_mass_matrix=jnp.array([1.0, 2.0]),
        )

        assert samples.shape == (20, 2)

    def test_hmc_sampling_3d_state(self):
        """Test HMC sampling with 3D state."""

        def multidim_log_prob(x):
            return -0.5 * jnp.sum(x**2)

        # Use a shape where last dim is not the same as first dim
        init_state = jnp.zeros(4)
        key = jax.random.key(42)

        samples = hmc_sampling(
            multidim_log_prob,
            init_state,
            key=key,
            n_samples=10,
            n_burnin=5,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert samples.shape == (10, 4)


# =============================================================================
# Test nuts_sampling function
# =============================================================================


class TestNUTSSamplingFunction:
    """Test suite for nuts_sampling high-level function."""

    def test_nuts_sampling_basic(self):
        """Test basic NUTS sampling."""
        log_prob_fn = create_normal_logprob(mean=jnp.array([0.0]), scale=jnp.array([1.0]))
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = nuts_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=30,
            n_burnin=10,
            step_size=0.1,
        )

        assert samples.shape == (30, 1)
        assert jnp.all(jnp.isfinite(samples))

    def test_nuts_sampling_with_thinning(self):
        """Test NUTS sampling with thinning."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = nuts_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=5,
            step_size=0.1,
            thinning=2,
        )

        assert samples.shape == (20, 1)

    def test_nuts_sampling_no_burnin(self):
        """Test NUTS sampling with zero burnin."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = nuts_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=0,
            step_size=0.1,
        )

        assert samples.shape == (20, 1)

    def test_nuts_sampling_scalar_state(self):
        """Test NUTS sampling with scalar initial state."""

        def scalar_log_prob(x):
            return -0.5 * jnp.sum(x**2)

        init_state = jnp.array(0.0)
        key = jax.random.key(42)

        samples = nuts_sampling(
            scalar_log_prob,
            init_state,
            key=key,
            n_samples=15,
            n_burnin=5,
            step_size=0.1,
        )

        assert samples.shape == (15,)


# =============================================================================
# Test mala_sampling function
# =============================================================================


class TestMALASamplingFunction:
    """Test suite for mala_sampling high-level function."""

    def test_mala_sampling_basic(self):
        """Test basic MALA sampling."""
        log_prob_fn = create_normal_logprob(mean=jnp.array([0.0]), scale=jnp.array([1.0]))
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = mala_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=50,
            n_burnin=20,
            step_size=0.05,
        )

        assert samples.shape == (50, 1)
        assert jnp.all(jnp.isfinite(samples))

    def test_mala_sampling_with_thinning(self):
        """Test MALA sampling with thinning."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = mala_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=10,
            step_size=0.05,
            thinning=3,
        )

        assert samples.shape == (20, 1)

    def test_mala_sampling_no_burnin(self):
        """Test MALA sampling with zero burnin."""
        log_prob_fn = simple_log_prob
        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        samples = mala_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=20,
            n_burnin=0,
            step_size=0.05,
        )

        assert samples.shape == (20, 1)

    def test_mala_sampling_2d(self):
        """Test MALA sampling with 2D state."""
        log_prob_fn = simple_log_prob
        init_state = jnp.zeros(2)
        key = jax.random.key(42)

        samples = mala_sampling(
            log_prob_fn,
            init_state,
            key=key,
            n_samples=30,
            n_burnin=10,
            step_size=0.05,
        )

        assert samples.shape == (30, 2)


# =============================================================================
# Test Mixture Distribution Sampling
# =============================================================================


class TestMixtureSampling:
    """Test suite for sampling from mixture distributions."""

    def test_hmc_mixture_sampling(self):
        """Test HMC sampling from mixture distribution."""
        loc1 = jnp.array([-3.0])
        loc2 = jnp.array([3.0])
        scale1 = jnp.array([1.0])
        scale2 = jnp.array([1.0])
        weights = jnp.array([0.5, 0.5])

        dist1 = Normal(loc=loc1, scale=scale1)
        dist2 = Normal(loc=loc2, scale=scale2)
        mixture = Mixture(components=[dist1, dist2], weights=weights)

        init_state = jnp.array([0.0])
        key = jax.random.key(42)

        # One coordinate, so the sum over coordinates is this mixture's own log-density.
        samples = hmc_sampling(
            lambda x: mixture.log_prob(x).sum(),
            init_state,
            key=key,
            n_samples=100,
            n_burnin=50,
            step_size=0.2,
            num_integration_steps=10,
        )

        assert samples.shape == (100, 1)
        assert jnp.all(jnp.isfinite(samples))

        # For a balanced mixture, the mean should be close to 0 or at one of the modes
        # Due to sampling variance, we just check that samples are finite and in range
        assert jnp.all(jnp.abs(samples) < 10.0)  # Samples should be reasonable


# =============================================================================
# Test Edge Cases
# =============================================================================


class TestPyTreeStateHandling:
    """Test PyTree state handling in high-level sampling functions."""

    def test_hmc_sampling_with_dict_state_1d_values(self):
        """Test HMC sampling with dict state (PyTree) containing 1D arrays."""

        def dict_log_prob(x):
            return -0.5 * (jnp.sum(x["a"] ** 2) + jnp.sum(x["b"] ** 2))

        init_state = {"a": jnp.zeros(2), "b": jnp.zeros(3)}
        key = jax.random.key(42)

        samples = hmc_sampling(
            dict_log_prob,
            init_state,
            key=key,
            n_samples=10,
            n_burnin=5,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert "a" in samples
        assert "b" in samples
        assert samples["a"].shape == (10, 2)
        assert samples["b"].shape == (10, 3)

    def test_hmc_sampling_with_dict_state_multidim_values(self):
        """Test HMC sampling with dict state containing multidim arrays."""

        def dict_log_prob(x):
            return -0.5 * (jnp.sum(x["mat"] ** 2))

        init_state = {"mat": jnp.zeros((2, 3))}
        key = jax.random.key(42)

        samples = hmc_sampling(
            dict_log_prob,
            init_state,
            key=key,
            n_samples=10,
            n_burnin=5,
            step_size=0.1,
            num_integration_steps=5,
        )

        assert "mat" in samples
        assert samples["mat"].shape == (10, 2, 3)

    def test_nuts_sampling_with_dict_state(self):
        """Test NUTS sampling with dict state (PyTree)."""

        def dict_log_prob(x):
            return -0.5 * (jnp.sum(x["a"] ** 2) + jnp.sum(x["b"] ** 2))

        init_state = {"a": jnp.zeros(2), "b": jnp.zeros(3)}
        key = jax.random.key(42)

        samples = nuts_sampling(
            dict_log_prob,
            init_state,
            key=key,
            n_samples=10,
            n_burnin=5,
            step_size=0.1,
        )

        assert "a" in samples
        assert "b" in samples
        assert samples["a"].shape == (10, 2)
        assert samples["b"].shape == (10, 3)


class TestPublicSamplerSignatures:
    """Public BlackJAX helper signatures should match the live control set."""

    def test_hmc_sampling_exposes_expected_parameters(self):
        assert set(inspect.signature(hmc_sampling).parameters) == {
            "log_density_fn",
            "init_state",
            "n_samples",
            "key",
            "n_burnin",
            "step_size",
            "num_integration_steps",
            "inverse_mass_matrix",
            "thinning",
            "return_info",
        }

    def test_nuts_sampling_exposes_expected_parameters(self):
        assert set(inspect.signature(nuts_sampling).parameters) == {
            "log_density_fn",
            "init_state",
            "n_samples",
            "key",
            "step_size",
            "n_burnin",
            "inverse_mass_matrix",
            "thinning",
            "return_info",
        }
