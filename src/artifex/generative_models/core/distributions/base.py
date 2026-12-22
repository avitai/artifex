"""Shared concrete base class for probability distributions.

This module owns the reusable runtime behavior for Artifex distributions.
It is intentionally a concrete distribution foundation, not an abstract
interface layer.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import core as jax_core
from substrax.rng import SAMPLE_STREAM, stream_key


class Distribution(nnx.Module):
    """Base class for all probability distributions."""

    def __init__(self, *, rng_collection: str = SAMPLE_STREAM) -> None:
        """Initialize distribution state and caches.

        A distribution builds its parameters from values, so it takes no key and holds none:
        ``sample`` takes its key at call time, from the stream named here.

        Args:
            rng_collection: The ``nnx.Rngs`` stream ``sample`` draws its key from. A name the
                ``nnx.Rngs`` does not hold draws from its ``default`` stream, flax's fallback,
                so a misspelled name is not refused.
        """
        super().__init__()
        self.rng_collection = rng_collection
        self._dist: Any | None = None

    def _distribution(self) -> Any:
        """Return the concrete runtime distribution for this module."""
        if self._dist is None:
            raise ValueError("Distribution not initialized.")
        return self._dist

    def sample(self, sample_shape: tuple = (), *, rngs: nnx.Rngs) -> jax.Array:
        """Draw samples with the next key of this distribution's stream.

        Anything but an ``nnx.Rngs`` is refused with ``TypeError``
        (``substrax.rng.stream_key``).

        Args:
            sample_shape: Leading shape of the samples.
            rngs: Holds the ``rng_collection`` stream, or a ``default`` one.

        Returns:
            Samples of shape ``sample_shape`` plus the batch and event shapes.
        """
        dist = self._distribution()
        key = stream_key(rngs, self.rng_collection)
        return dist.sample(seed=key, sample_shape=sample_shape)

    def log_prob(self, x: jax.Array) -> jax.Array:
        """Compute log probability for inputs."""
        dist = self._distribution()
        self._check_finite(x, "input")
        self._validate_parameters(dist)
        log_prob_value = dist.log_prob(x)
        self._check_finite(log_prob_value, "log probability")
        return log_prob_value

    def entropy(self) -> jax.Array:
        """Compute distribution entropy."""
        return self._distribution().entropy()

    def kl_divergence(self, other: "Distribution") -> jax.Array:
        """Compute KL divergence against another distribution."""
        return self._distribution().kl_divergence(other._distribution())

    @staticmethod
    def _materialize_leaf(value: Any) -> Any:
        if hasattr(value, "get_value"):
            return value.get_value()
        return value

    @staticmethod
    def _materialize_array(value: Any) -> jax.Array:
        return jnp.asarray(Distribution._materialize_leaf(value))

    @staticmethod
    def _is_concrete_value(value: Any) -> bool:
        """Report whether ``value`` can be read on the host without concretizing a tracer.

        This previously called ``jax.core.is_concrete``, which jax deprecated in 0.10 and
        removed in 0.11. That helper was ``to_concrete_value(x) is not None``, and
        ``to_concrete_value`` returns non-tracers unchanged -- so behind the tracer check
        above it only ever asked whether the value was ``None``.
        """
        return not isinstance(value, jax_core.Tracer) and value is not None

    @classmethod
    def _check_finite(cls, x: jax.Array, name: str = "value") -> jax.Array:
        leaves = jax.tree_util.tree_leaves(x)
        for leaf in leaves:
            materialized = cls._materialize_leaf(leaf)
            if not cls._is_concrete_value(materialized):
                continue
            array = jnp.asarray(materialized)
            if not cls._is_concrete_value(array):
                continue
            concrete_array = np.asarray(jax.device_get(array))
            if not np.isfinite(concrete_array).all():
                raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
        return x

    @classmethod
    def _check_finite_debug(cls, x: jax.Array, name: str = "value") -> jax.Array:
        return cls._check_finite(x, name)

    def _validate_parameters(self, dist: Any | None = None) -> None:
        dist_value = dist
        if dist_value is None:
            try:
                dist_value = self._distribution()
            except ValueError:
                return
        if dist_value is None:
            return

        try:
            if hasattr(dist_value, "loc"):
                self._check_finite(dist_value.loc, "location parameter")
            if hasattr(dist_value, "scale"):
                self._check_finite(dist_value.scale, "scale parameter")
            if hasattr(dist_value, "concentration"):
                self._check_finite(dist_value.concentration, "concentration parameter")
            if hasattr(dist_value, "concentration0"):
                self._check_finite(dist_value.concentration0, "concentration0 parameter")
            if hasattr(dist_value, "concentration1"):
                self._check_finite(dist_value.concentration1, "concentration1 parameter")
            if hasattr(dist_value, "probs"):
                self._check_finite(dist_value.probs, "probability parameter")
        except AttributeError:
            pass

    @staticmethod
    def _efficient_stack(arrays: list[jax.Array], axis: int = 0) -> jax.Array:
        if len(arrays) == 1:
            return jnp.expand_dims(arrays[0], axis=axis)

        expanded_arrays = [jnp.expand_dims(arr, axis=axis) for arr in arrays]
        return jnp.concatenate(expanded_arrays, axis=axis)

    @staticmethod
    def _memory_efficient_vmap(func, in_axes=0, out_axes=0, chunk_size: int | None = None):
        if chunk_size is None:
            return jax.vmap(func, in_axes=in_axes, out_axes=out_axes)

        def chunked_vmap(*args, **kwargs):
            first_arg = args[0] if args else next(iter(kwargs.values()))
            if isinstance(in_axes, int):
                total_size = first_arg.shape[in_axes]
            else:
                axis = in_axes[0] if isinstance(in_axes, (tuple, list)) else in_axes
                total_size = first_arg.shape[axis]

            if total_size <= chunk_size:
                return jax.vmap(func, in_axes=in_axes, out_axes=out_axes)(*args, **kwargs)

            results = []
            for i in range(0, total_size, chunk_size):
                end_idx = min(i + chunk_size, total_size)
                chunk_args = []
                for arg, axis in zip(
                    args, in_axes if isinstance(in_axes, (tuple, list)) else [in_axes] * len(args)
                ):
                    if axis is None:
                        chunk_args.append(arg)
                    else:
                        chunk_args.append(jax.lax.dynamic_slice_in_dim(arg, i, end_idx - i, axis))

                chunk_result = jax.vmap(func, in_axes=in_axes, out_axes=out_axes)(*chunk_args)
                results.append(chunk_result)

            if isinstance(out_axes, int):
                return jnp.concatenate(results, axis=out_axes)

            return tuple(
                jnp.concatenate([result[i] for result in results], axis=axis)
                for i, axis in enumerate(out_axes)
            )

        return chunked_vmap


__all__ = ["Distribution"]
