"""Hamiltonian, No-U-Turn and Langevin chains on blackjax's kernels.

Each function builds a blackjax sampling algorithm and runs it with the package's chain runner:
one key, split once by purpose, and one ``lax.scan`` per phase. A target is a callable returning
the scalar log-density of one position; several chains are a ``jax.vmap`` over keys and starts.
"""

from collections.abc import Callable
from typing import Any

import blackjax
import jax
from substrax.rng import require_key

from artifex.generative_models.core.sampling._chain import (
    ChainLength,
    identity_inverse_mass_matrix,
    require_scalar_log_density,
    run_chain,
)


LogDensityFn = Callable[[Any], jax.Array]


def hmc_sampling(
    log_density_fn: LogDensityFn,
    init_state: Any,
    n_samples: int,
    *,
    key: jax.Array,
    n_burnin: int = 100,
    step_size: float = 0.1,
    num_integration_steps: int = 10,
    inverse_mass_matrix: float | jax.Array | None = None,
    thinning: int = 1,
    return_info: bool = False,
) -> Any:
    """Sample a target with Hamiltonian Monte Carlo.

    Args:
        log_density_fn: The scalar log-density of one position.
        init_state: Where the chain starts; an array or a pytree of arrays.
        n_samples: Number of positions returned.
        key: The run's key: one JAX key.
        n_burnin: Steps taken and discarded first.
        step_size: Step size of the leapfrog integrator.
        num_integration_steps: Leapfrog steps per proposal.
        inverse_mass_matrix: Inverse mass matrix; the identity when ``None``.
        thinning: Steps per returned position; the last of each block is kept.
        return_info: Whether to return blackjax's step information for the sampling steps
            with the positions (see ``run_chain``).

    Returns:
        The positions, stacked on a leading axis of length ``n_samples``; with ``return_info``,
        the pair ``(positions, info)``.
    """
    key = require_key(key)
    require_scalar_log_density(log_density_fn, init_state)
    if inverse_mass_matrix is None:
        inverse_mass_matrix = identity_inverse_mass_matrix(init_state)
    algorithm = blackjax.hmc(
        log_density_fn,
        step_size=step_size,
        inverse_mass_matrix=inverse_mass_matrix,
        num_integration_steps=num_integration_steps,
    )
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=key, return_info=return_info)


def nuts_sampling(
    log_density_fn: LogDensityFn,
    init_state: Any,
    n_samples: int,
    *,
    key: jax.Array,
    step_size: float,
    n_burnin: int = 100,
    inverse_mass_matrix: float | jax.Array | None = None,
    thinning: int = 1,
    return_info: bool = False,
) -> Any:
    """Sample a target with the No-U-Turn Sampler at a fixed step size.

    The step size is not adapted, so the caller chooses it: no value suits every target.

    Args:
        log_density_fn: The scalar log-density of one position.
        init_state: Where the chain starts; an array or a pytree of arrays.
        n_samples: Number of positions returned.
        key: The run's key: one JAX key.
        step_size: Step size of the leapfrog integrator.
        n_burnin: Steps taken and discarded first.
        inverse_mass_matrix: Inverse mass matrix; the identity when ``None``.
        thinning: Steps per returned position; the last of each block is kept.
        return_info: Whether to return blackjax's step information for the sampling steps
            with the positions (see ``run_chain``).

    Returns:
        The positions, stacked on a leading axis of length ``n_samples``; with ``return_info``,
        the pair ``(positions, info)``.
    """
    key = require_key(key)
    require_scalar_log_density(log_density_fn, init_state)
    if inverse_mass_matrix is None:
        inverse_mass_matrix = identity_inverse_mass_matrix(init_state)
    algorithm = blackjax.nuts(log_density_fn, step_size, inverse_mass_matrix)
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=key, return_info=return_info)


def mala_sampling(
    log_density_fn: LogDensityFn,
    init_state: Any,
    n_samples: int,
    *,
    key: jax.Array,
    n_burnin: int = 100,
    step_size: float = 1e-3,
    thinning: int = 1,
    return_info: bool = False,
) -> Any:
    """Sample a target with the Metropolis-adjusted Langevin algorithm.

    Args:
        log_density_fn: The scalar log-density of one position.
        init_state: Where the chain starts; an array or a pytree of arrays.
        n_samples: Number of positions returned.
        key: The run's key: one JAX key.
        n_burnin: Steps taken and discarded first.
        step_size: Step size of the Langevin proposal.
        thinning: Steps per returned position; the last of each block is kept.
        return_info: Whether to return blackjax's step information for the sampling steps
            with the positions (see ``run_chain``).

    Returns:
        The positions, stacked on a leading axis of length ``n_samples``; with ``return_info``,
        the pair ``(positions, info)``.
    """
    key = require_key(key)
    require_scalar_log_density(log_density_fn, init_state)
    algorithm = blackjax.mala(log_density_fn, step_size=step_size)
    length = ChainLength(n_samples=n_samples, n_burnin=n_burnin, thinning=thinning)
    return run_chain(algorithm, init_state, length, key=key, return_info=return_info)
