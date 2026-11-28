"""MCMC sampling utilities.

This module provides utilities for Markov Chain Monte Carlo (MCMC) sampling.
Specifically, we implement a basic Metropolis-Hastings algorithm for sampling
from distributions defined by their (unnormalized) log probability functions.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from blackjax.mcmc.random_walk import normal_random_walk
from flax import nnx
from substrax.rng import key_from

from artifex.generative_models.core.distributions.base import Distribution
from artifex.generative_models.core.sampling._chain import ChainLength, run_chain


def _require_scalar_joint_log_prob(value: jax.Array) -> jax.Array:
    value = jnp.asarray(value)
    if value.ndim != 0:
        raise ValueError("log_prob_fn must return a scalar joint log probability")
    return value


def metropolis_step(
    key: jax.Array,
    state: jax.Array,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    step_size: float = 0.1,
) -> tuple[jax.Array, jax.Array]:
    """Perform one Metropolis-Hastings transition."""
    key_proposal, key_accept = jax.random.split(key)
    proposal = state + step_size * jax.random.normal(key_proposal, state.shape)

    log_prob_current = _require_scalar_joint_log_prob(log_prob_fn(state))
    log_prob_proposal = _require_scalar_joint_log_prob(log_prob_fn(proposal))

    log_accept_prob = log_prob_proposal - log_prob_current
    accept_prob = jnp.minimum(1.0, jnp.exp(log_accept_prob))

    u = jax.random.uniform(key_accept)
    new_state = jnp.where(u < accept_prob, proposal, state)
    return new_state, accept_prob


def mcmc_sampling(
    log_prob_fn: Callable[[jax.Array], jax.Array] | Distribution,
    init_state: jax.Array,
    key: jax.Array | nnx.Rngs,
    n_samples: int,
    n_burnin: int = 100,
    step_size: float = 0.1,
    thinning: int = 1,
) -> jax.Array:
    """Sample with a Gaussian random-walk Metropolis chain started at ``init_state``.

    The kernel is blackjax's ``normal_random_walk`` with a proposal of
    standard deviation ``step_size`` in every coordinate.
    """
    actual_key = key_from(key, streams=("sample", "default"), context="MCMC sampling")

    if isinstance(log_prob_fn, Distribution):
        distribution = log_prob_fn

        def log_density(x: jax.Array) -> jax.Array:
            return jnp.sum(distribution.log_prob(x))

    else:
        function = log_prob_fn

        def log_density(x: jax.Array) -> jax.Array:
            return _require_scalar_joint_log_prob(function(x))

    algorithm = normal_random_walk(log_density, jnp.asarray(step_size))
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=actual_key)
