"""Shared Gohberg-Koltracht mixed condition number helper for numerical accuracy tests.

Matches ``substrax.testing.accuracy.mixed_condition_number`` (queued in the companion
``substrax`` release wave) so all accuracy assertions share one implementation until
``artifex`` bumps its exact ``substrax`` pin.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np


def mixed_condition_number(fn: Callable[..., Any], *inputs: Any) -> float:
    """Compute Gohberg-Koltracht (1993) infinity-norm mixed condition number in scoped ``float64``."""
    if not inputs:
        raise ValueError("mixed_condition_number needs at least one input pytree")
    if not jax.tree.leaves(inputs):
        raise ValueError("an accuracy ratio needs at least one array, got an empty pytree")
    with jax.enable_x64(True):
        inputs_64 = jax.tree.map(
            lambda leaf: jnp.asarray(np.asarray(leaf, dtype=np.float64), dtype=jnp.float64),
            inputs,
        )
        x_flat, unravel = jax.flatten_util.ravel_pytree(inputs_64)

        def flat_fn(vector: jax.Array) -> jax.Array:
            out_64 = jax.tree.map(
                lambda leaf: jnp.asarray(leaf, dtype=jnp.float64),
                fn(*unravel(vector)),
            )
            y_vec, _ = jax.flatten_util.ravel_pytree(out_64)
            return y_vec

        y_flat = flat_fn(x_flat)
        y_np = np.asarray(y_flat, dtype=np.float64)
        y_norm = float(np.max(np.abs(y_np)))
        if y_norm == 0.0:
            raise ValueError("the mixed condition number is undefined at a zero value")
        diff_fn = jax.jacrev(flat_fn) if y_flat.size < x_flat.size else jax.jacfwd(flat_fn)
        jac_np = np.asarray(diff_fn(x_flat), dtype=np.float64).reshape(y_flat.size, x_flat.size)
        x_np = np.asarray(x_flat, dtype=np.float64)

    numerator = float(np.max(np.abs(jac_np) @ np.abs(x_np)))
    return max(1.0, numerator / y_norm)
