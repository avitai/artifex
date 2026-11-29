"""Random-walk Metropolis sampling.

A Gaussian random-walk Metropolis chain for a target given by its scalar log-density, run on
blackjax's kernel with the package's chain runner.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from blackjax.mcmc.random_walk import normal_random_walk
from substrax.rng import require_key

from artifex.generative_models.core.sampling._chain import (
    ChainLength,
    require_scalar_log_density,
    run_chain,
)


def mcmc_sampling(
    log_density_fn: Callable[[jax.Array], jax.Array],
    init_state: jax.Array,
    n_samples: int,
    *,
    key: jax.Array,
    n_burnin: int = 100,
    step_size: float = 0.1,
    thinning: int = 1,
    return_info: bool = False,
) -> Any:
    """Sample a target with a Gaussian random-walk Metropolis chain started at ``init_state``.

    The kernel is blackjax's ``normal_random_walk`` with a proposal of standard deviation
    ``step_size`` in every coordinate; a proposal is accepted or rejected as a whole.

    Args:
        log_density_fn: The scalar log-density of one position.
        init_state: Where the chain starts.
        n_samples: Number of positions returned.
        key: The run's key: one JAX key.
        n_burnin: Steps taken and discarded first.
        step_size: Standard deviation of the proposal.
        thinning: Steps per returned position; the last of each block is kept.
        return_info: Whether to return blackjax's step information for the sampling steps
            with the positions (see ``run_chain``).

    Returns:
        The positions, stacked on a leading axis of length ``n_samples``; with ``return_info``,
        the pair ``(positions, info)``.
    """
    key = require_key(key)
    require_scalar_log_density(log_density_fn, init_state)
    algorithm = normal_random_walk(log_density_fn, jnp.asarray(step_size))
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=key, return_info=return_info)
