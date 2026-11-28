"""Run a Markov chain with blackjax's runner.

One key is split once into a key for the algorithm's ``init``, a burn-in key and a sampling key,
so no two phases share randomness (blackjax's quickstart splits ``warmup_key`` and ``sample_key``
the same way, and its ``InitFn`` takes a key). Each
phase is one call of ``blackjax.util.run_inference_algorithm``, which derives a key for every step
from the phase's key in a single split and scans over them: no key is threaded through the loop,
which is what jax's documentation asks for ("Keep the key tree wide, not deep").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from blackjax.base import SamplingAlgorithm
from blackjax.util import run_inference_algorithm, thin_algorithm
from jax.flatten_util import ravel_pytree


def identity_inverse_mass_matrix(position: Any) -> jax.Array:
    """Return the diagonal of the identity metric for a position of any pytree structure.

    blackjax flattens a position with ``ravel_pytree`` to apply its metric, so the diagonal has
    one entry per element of the flattened position.
    """
    return jnp.ones(ravel_pytree(position)[0].size)


def require_scalar_log_density(log_density_fn: Any, position: Any) -> None:
    """Refuse a target that is not the scalar log-density of one position.

    A target is what blackjax calls ``logdensity_fn``: a callable that takes one position, in the
    space the kernel moves in, and returns its log-density as a floating-point scalar. Several
    chains are a ``jax.vmap`` of the run over keys and starting positions, never a target that
    returns one value per chain. The check reads shapes and dtypes only, so it also runs while
    the caller's function is being traced.

    Args:
        log_density_fn: The target.
        position: A position the chain can start from.

    Raises:
        TypeError: If the target is not callable or the position is not floating-point.
        ValueError: If the target does not return a floating-point scalar.
    """
    if not callable(log_density_fn):
        raise TypeError(
            "a sampling target must be a callable returning the scalar log-density of one "
            f"position, got {type(log_density_fn).__name__}; for a distribution pass a function "
            "of its log_prob, such as `lambda x: dist.log_prob(x).sum()` for independent "
            "coordinates"
        )
    for leaf in jax.tree.leaves(position):
        dtype = jnp.result_type(leaf)
        if not jnp.issubdtype(dtype, jnp.inexact):
            raise TypeError(
                f"a chain moves in a floating-point space, but the starting position holds {dtype}"
            )
    value = jax.eval_shape(log_density_fn, position)
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    if shape != () or dtype is None or not jnp.issubdtype(dtype, jnp.inexact):
        returned = type(value).__name__ if shape is None else f"shape {shape}, dtype {dtype}"
        raise ValueError(
            "a sampling target must return the scalar log-density of one position, but this one "
            f"returns {returned}; reduce over the position's coordinates (for independent ones, "
            "`lambda x: dist.log_prob(x).sum()`) and map the run over keys with jax.vmap for "
            "several chains"
        )


def _no_trace(state: Any, info: Any) -> None:
    del state, info


def _no_info(info: Any) -> None:
    del info


def _position(state: Any, info: Any) -> Any:
    del info
    return state.position


@dataclass(frozen=True, slots=True, kw_only=True)
class ChainLength:
    """How long a chain runs and which of its positions are returned.

    The chain takes ``n_burnin + n_samples * thinning`` steps.

    Attributes:
        n_samples: Number of positions returned; at least 1.
        n_burnin: Steps taken and discarded before the first returned position.
        thinning: Steps per returned position; the last of each block is returned.
    """

    n_samples: int
    n_burnin: int = 0
    thinning: int = 1

    def __post_init__(self) -> None:
        """Refuse a length no chain can have."""
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {self.n_samples}")
        if self.n_burnin < 0:
            raise ValueError(f"n_burnin must not be negative, got {self.n_burnin}")
        if self.thinning < 1:
            raise ValueError(f"thinning must be at least 1, got {self.thinning}")


def run_chain(
    algorithm: SamplingAlgorithm,
    init_position: Any,
    length: ChainLength,
    *,
    key: jax.Array,
) -> Any:
    """Run a chain from ``init_position`` and return the positions ``length`` asks for.

    With ``thinning > 1`` each returned position is the last of a block of ``thinning`` steps
    (``blackjax.util.thin_algorithm``).

    Args:
        algorithm: A blackjax sampling algorithm: ``init(position, key)`` and ``step(key, state)``.
        init_position: Where the chain starts; any pytree the algorithm accepts.
        length: The numbers of returned positions, burn-in steps and steps per position.
        key: The run's key. Two runs with one key are the same run.

    Returns:
        The positions, stacked on a new leading axis of length ``length.n_samples``.
    """
    key_init, key_burn_in, key_sampling = jax.random.split(key, 3)
    state = algorithm.init(init_position, key_init)
    if length.n_burnin > 0:
        state, _ = run_inference_algorithm(
            key_burn_in, algorithm, length.n_burnin, initial_state=state, transform=_no_trace
        )
    if length.thinning > 1:
        algorithm = thin_algorithm(algorithm, length.thinning, info_transform=_no_info)
    _, positions = run_inference_algorithm(
        key_sampling, algorithm, length.n_samples, initial_state=state, transform=_position
    )
    return positions
