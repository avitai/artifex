"""BlackJAX integration module.

This module provides integration with BlackJAX, a library of samplers
for JAX. It allows using BlackJAX's advanced MCMC samplers with our
distribution framework.
"""

from collections.abc import Callable
from typing import Any, cast, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import key_from

from artifex.generative_models.core.distributions.base import Distribution
from artifex.generative_models.core.sampling._chain import (
    ChainLength,
    identity_inverse_mass_matrix,
    run_chain,
)
from artifex.generative_models.core.sampling.base import SamplingAlgorithm


LogDensityFn = Callable[[Any], jax.Array]


def _extract_key(rng: jax.Array | nnx.Rngs) -> jax.Array:
    """Extract a JAX random key from an explicit sampling owner."""
    return key_from(rng, streams=("sample", "default"), context="BlackJAX sampling")


def _prepare_logdensity_fn(
    log_prob_fn: Callable[[Any], Any] | Distribution,
) -> LogDensityFn:
    """Prepare log density function for BlackJAX.

    Args:
        log_prob_fn: Function that computes the log probability of a state,
            or a Distribution object from which to sample.

    Returns:
        A function that computes the log probability of a state.
    """
    # If log_prob_fn is a Distribution, extract its log_prob method
    if isinstance(log_prob_fn, Distribution):
        # Make sure we return a scalar by summing the log probs if needed
        def scalar_log_prob(x):
            result = jnp.asarray(log_prob_fn.log_prob(x))
            # If the result is not a scalar, sum it
            if result.ndim > 0:
                return jnp.sum(result)
            return result

        return scalar_log_prob

    # If it's a function, wrap it to ensure it returns a scalar
    def ensure_scalar_log_prob(x):
        result = jnp.asarray(log_prob_fn(x))
        # If the result is not a scalar, sum it
        if result.ndim > 0:
            return jnp.sum(result)
        return result

    return ensure_scalar_log_prob


class BlackJAXSamplerState(NamedTuple):
    """State of a BlackJAX sampler."""

    x: jax.Array  # Current position
    sampler_state: Any  # BlackJAX internal state
    key: jax.Array  # Random key


class BlackJAXHMC(SamplingAlgorithm):
    """Hamiltonian Monte Carlo sampler from BlackJAX.

    BlackJAX docs: https://blackjax-devs.github.io/blackjax/
    """

    def __init__(
        self,
        log_prob_fn: Callable,
        step_size: float = 1e-3,
        inverse_mass_matrix: jax.Array | None = None,
        num_integration_steps: int = 10,
    ):
        """Initialize the HMC sampler.

        Args:
          log_prob_fn: Function that returns the log probability of a position.
          step_size: Step size for the leapfrog integrator.
          inverse_mass_matrix: Inverse mass matrix for the HMC sampler.
          num_integration_steps: Number of integration steps for leapfrog.
        """
        self.log_prob_fn = log_prob_fn
        self.step_size = step_size
        self.inverse_mass_matrix = inverse_mass_matrix
        self.num_integration_steps = num_integration_steps
        self._kernel: Any | None = None

    def _scalar_log_prob_fn(self, x):
        """Return scalar log probability by summing over batch dimensions."""
        log_prob = self.log_prob_fn(x)

        # Handle multi-dimensional output by summing
        if hasattr(log_prob, "shape") and len(log_prob.shape) > 0:
            return jnp.sum(log_prob)

        return log_prob

    def init(self, x: jax.Array, key: jax.Array) -> BlackJAXSamplerState:
        """Initialize the sampler state.

        Args:
          x: Initial position.
          key: Random key.

        Returns:
          Initial state.
        """
        # Set up the inverse mass matrix if not provided
        # Note: BlackJAX requires mass matrix to be at least 1D (ndim >= 1)
        if self.inverse_mass_matrix is None:
            if hasattr(x, "shape"):
                if len(x.shape) == 0:
                    # Handle scalar case - BlackJAX requires 1D mass matrix
                    self.inverse_mass_matrix = jnp.array([1.0])
                elif len(x.shape) == 1:
                    # 1D array
                    self.inverse_mass_matrix = jnp.ones(x.shape[0])
                else:
                    # Multi-dimensional array
                    self.inverse_mass_matrix = jnp.ones(x.shape[-1])
            else:
                # Handle scalar case - BlackJAX requires 1D mass matrix
                self.inverse_mass_matrix = jnp.array([1.0])

        # Create the HMC kernel
        logprob_fn = self._scalar_log_prob_fn

        # Note: blackjax.hmc() argument order is:
        # (logdensity_fn, step_size, inverse_mass_matrix, num_integration_steps)
        self._kernel = cast(
            Any,
            blackjax.hmc(
                logprob_fn,
                self.step_size,
                self.inverse_mass_matrix,
                self.num_integration_steps,
            ),
        )

        # Create initial state
        kernel = cast(Any, self._kernel)
        sampler_state = kernel.init(x)

        return BlackJAXSamplerState(x=x, sampler_state=sampler_state, key=key)

    def step(self, state: BlackJAXSamplerState) -> tuple[BlackJAXSamplerState, dict]:
        """Perform one sampling step.

        Args:
          state: Current state.

        Returns:
          New state and auxiliary information.
        """
        key, subkey = jax.random.split(state.key)

        # Ensure the kernel is initialized
        if self._kernel is None:
            # Create the HMC kernel (should typically be initialized in init())
            # Note: BlackJAX requires mass matrix to be at least 1D (ndim >= 1)
            if hasattr(state.x, "shape") and len(state.x.shape) > 0:
                dim = state.x.shape[-1]
                if self.inverse_mass_matrix is None:
                    self.inverse_mass_matrix = jnp.ones(dim)
            else:
                # Handle scalar case - BlackJAX requires 1D mass matrix
                if self.inverse_mass_matrix is None:
                    self.inverse_mass_matrix = jnp.array([1.0])

            logprob_fn = self._scalar_log_prob_fn

            # Note: blackjax.hmc() argument order is:
            # (logdensity_fn, step_size, inverse_mass_matrix, num_integration_steps)
            self._kernel = cast(
                Any,
                blackjax.hmc(
                    logprob_fn,
                    self.step_size,
                    self.inverse_mass_matrix,
                    self.num_integration_steps,
                ),
            )

        # Run one step
        kernel = cast(Any, self._kernel)
        sampler_state, info = kernel.step(subkey, state.sampler_state)

        # Convert info to a dict if it's not already
        info_dict = dict(is_accepted=info.is_accepted)

        new_state = BlackJAXSamplerState(
            x=sampler_state.position, sampler_state=sampler_state, key=key
        )

        return new_state, info_dict


class BlackJAXNUTS(SamplingAlgorithm):
    """No U-Turn Sampler (NUTS) from BlackJAX.

    BlackJAX docs: https://blackjax-devs.github.io/blackjax/
    """

    def __init__(
        self,
        log_prob_fn: Callable,
        step_size: float = 1e-3,
        inverse_mass_matrix: jax.Array | None = None,
    ):
        """Initialize the NUTS sampler.

        Args:
          log_prob_fn: Function that returns the log probability of a position.
          step_size: Step size.
          inverse_mass_matrix: Inverse mass matrix for the HMC sampler.
        """
        self.log_prob_fn = log_prob_fn
        self.step_size = step_size
        self.inverse_mass_matrix = inverse_mass_matrix
        self._kernel: Any | None = None

    def _scalar_log_prob_fn(self, x):
        """Return scalar log probability by summing over batch dimensions."""
        log_prob = self.log_prob_fn(x)

        # Handle multi-dimensional output by summing
        if hasattr(log_prob, "shape") and len(log_prob.shape) > 0:
            return jnp.sum(log_prob)

        return log_prob

    def init(self, x: jax.Array, key: jax.Array) -> BlackJAXSamplerState:
        """Initialize the sampler state.

        Args:
          x: Initial position.
          key: Random key.

        Returns:
          Initial state.
        """
        # Set up the inverse mass matrix if not provided
        # Note: BlackJAX requires mass matrix to be at least 1D (ndim >= 1)
        if self.inverse_mass_matrix is None:
            if hasattr(x, "shape"):
                if len(x.shape) == 0:
                    # Handle scalar case - BlackJAX requires 1D mass matrix
                    self.inverse_mass_matrix = jnp.array([1.0])
                elif len(x.shape) == 1:
                    # 1D array
                    self.inverse_mass_matrix = jnp.ones(x.shape[0])
                else:
                    # Multi-dimensional array
                    self.inverse_mass_matrix = jnp.ones(x.shape[-1])
            else:
                # Handle scalar case - BlackJAX requires 1D mass matrix
                self.inverse_mass_matrix = jnp.array([1.0])

        # Create the NUTS kernel
        logprob_fn = self._scalar_log_prob_fn

        self._kernel = cast(
            Any,
            blackjax.nuts(
                logprob_fn,
                self.step_size,
                self.inverse_mass_matrix,
            ),
        )

        # Create initial state with just the position
        kernel = cast(Any, self._kernel)
        sampler_state = kernel.init(x)

        return BlackJAXSamplerState(x=x, sampler_state=sampler_state, key=key)

    def step(self, state: BlackJAXSamplerState) -> tuple[BlackJAXSamplerState, dict]:
        """Perform one sampling step.

        Args:
          state: Current state.

        Returns:
          New state and auxiliary information.
        """
        key, subkey = jax.random.split(state.key)

        # Run one step
        kernel = cast(Any, self._kernel)
        sampler_state, info = kernel.step(subkey, state.sampler_state)

        # Convert info to a dict if it's not already
        # NUTS uses acceptance_rate instead of is_accepted
        info_dict = dict(
            acceptance_rate=info.acceptance_rate,
            num_trajectory_expansions=info.num_trajectory_expansions,
        )

        new_state = BlackJAXSamplerState(
            x=sampler_state.position, sampler_state=sampler_state, key=key
        )

        return new_state, info_dict


class BlackJAXMALA(SamplingAlgorithm):
    """Metropolis-Adjusted Langevin Algorithm sampler from BlackJAX.

    BlackJAX docs: https://blackjax-devs.github.io/blackjax/
    """

    def __init__(self, log_prob_fn: Callable, step_size: float = 1e-3):
        """Initialize the MALA sampler.

        Args:
            log_prob_fn: Function that returns the log probability of a
                position.
            step_size: Step size for the MALA update.
        """
        self.log_prob_fn = log_prob_fn
        self.step_size = step_size
        self._kernel: Any | None = None

    def _scalar_log_prob_fn(self, x):
        """Return scalar log probability by summing over batch dimensions."""
        log_prob = self.log_prob_fn(x)

        # Handle multi-dimensional output by summing
        if hasattr(log_prob, "shape") and len(log_prob.shape) > 0:
            return jnp.sum(log_prob)

        return log_prob

    def init(self, x: jax.Array, key: jax.Array) -> BlackJAXSamplerState:
        """Initialize the sampler state.

        Args:
          x: Initial position.
          key: Random key.

        Returns:
          Initial state.
        """
        # Create the MALA kernel
        logprob_fn = self._scalar_log_prob_fn

        self._kernel = cast(
            Any,
            blackjax.mala(
                logprob_fn,
                self.step_size,
            ),
        )

        # Create initial state
        kernel = cast(Any, self._kernel)
        sampler_state = kernel.init(x)

        return BlackJAXSamplerState(x=x, sampler_state=sampler_state, key=key)

    def step(self, state: BlackJAXSamplerState) -> tuple[BlackJAXSamplerState, dict]:
        """Perform one sampling step.

        Args:
          state: Current state.

        Returns:
          New state and auxiliary information.
        """
        key, subkey = jax.random.split(state.key)

        # Ensure the kernel is initialized
        if self._kernel is None:
            # Create the MALA kernel (should typically be initialized
            # in init())
            logprob_fn = self._scalar_log_prob_fn
            self._kernel = cast(
                Any,
                blackjax.mala(
                    logprob_fn,
                    self.step_size,
                ),
            )

        # Run one step
        kernel = cast(Any, self._kernel)
        sampler_state, info = kernel.step(subkey, state.sampler_state)

        # Convert info to a dict if it's not already
        info_dict = dict(is_accepted=info.is_accepted)

        new_state = BlackJAXSamplerState(
            x=sampler_state.position, sampler_state=sampler_state, key=key
        )

        return new_state, info_dict


def hmc_sampling(
    log_prob_fn: Callable[[Any], Any] | Distribution,
    init_state: Any,
    key: jax.Array | nnx.Rngs,
    n_samples: int,
    n_burnin: int = 100,
    step_size: float = 0.1,
    num_integration_steps: int = 10,
    inverse_mass_matrix: float | jax.Array | None = None,
    thinning: int = 1,
) -> jax.Array:
    """Sample from a distribution using Hamiltonian Monte Carlo.

    Args:
        log_prob_fn: Function that computes the log probability of a state,
            or a Distribution object from which to sample.
        init_state: Initial state of the chain.
        key: JAX random key or nnx.Rngs object.
        n_samples: Number of samples to draw.
        n_burnin: Number of burn-in steps to discard.
        step_size: Step size for the leapfrog integrator.
        num_integration_steps: Number of integration steps for leapfrog.
        inverse_mass_matrix: Inverse mass matrix. If None, identity is used.
        thinning: Steps per returned sample; the last of each block is kept.

    Returns:
        Array of samples with shape [n_samples, ...].
    """
    if inverse_mass_matrix is None:
        inverse_mass_matrix = identity_inverse_mass_matrix(init_state)
    algorithm = blackjax.hmc(
        _prepare_logdensity_fn(log_prob_fn),
        step_size=step_size,
        inverse_mass_matrix=inverse_mass_matrix,
        num_integration_steps=num_integration_steps,
    )
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=_extract_key(key))


def nuts_sampling(
    log_prob_fn: Callable[[Any], Any] | Distribution,
    init_state: Any,
    key: jax.Array | nnx.Rngs,
    n_samples: int,
    n_burnin: int = 100,
    step_size: float | None = None,
    inverse_mass_matrix: float | jax.Array | None = None,
    thinning: int = 1,
) -> jax.Array:
    """Sample from a distribution using the No-U-Turn Sampler (NUTS).

    Note: This function may require significant memory resources.

    Args:
        log_prob_fn: Function that computes the log probability of a state,
            or a Distribution object from which to sample.
        init_state: Initial state of the chain.
        key: JAX random key or nnx.Rngs object.
        n_samples: Number of samples to draw.
        n_burnin: Number of burn-in steps to discard.
        step_size: Initial step size. If None, it will be set to 1e-3.
        inverse_mass_matrix: Inverse mass matrix. If None, identity is used.
        thinning: Steps per returned sample; the last of each block is kept.

    Returns:
        Array of samples with shape [n_samples, ...].
    """
    if step_size is None:
        step_size = 1e-3
    if inverse_mass_matrix is None:
        inverse_mass_matrix = identity_inverse_mass_matrix(init_state)
    algorithm = blackjax.nuts(
        _prepare_logdensity_fn(log_prob_fn),
        step_size,
        inverse_mass_matrix,
    )
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=_extract_key(key))


def mala_sampling(
    log_prob_fn: Callable[[Any], Any] | Distribution,
    init_state: Any,
    key: jax.Array | nnx.Rngs,
    n_samples: int,
    n_burnin: int = 100,
    step_size: float = 1e-3,
    thinning: int = 1,
) -> jax.Array:
    """Sample from a distribution using Metropolis-Adjusted Langevin Algorithm.

    Args:
        log_prob_fn: Function that computes the log probability of a state,
            or a Distribution object from which to sample.
        init_state: Initial state of the chain.
        key: JAX random key or nnx.Rngs object.
        n_samples: Number of samples to draw.
        n_burnin: Number of burn-in steps to discard.
        step_size: Step size for the gradient update.
        thinning: Steps per returned sample; the last of each block is kept.

    Returns:
        Array of samples with shape [n_samples, ...].
    """
    algorithm = blackjax.mala(_prepare_logdensity_fn(log_prob_fn), step_size=step_size)
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=_extract_key(key))
