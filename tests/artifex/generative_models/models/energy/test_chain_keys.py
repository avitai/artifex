"""Random keys of the chains that train an energy model."""

import jax
import jax.numpy as jnp
import numpy as np

from artifex.generative_models.models.energy.mcmc import (
    persistent_contrastive_divergence,
    SampleBuffer,
)


_SIZE = 10_000


def _one_flat_step(noise_scale: float) -> np.ndarray:
    """Run one chain step on a constant energy, so that only the noise moves the samples."""
    _, samples = persistent_contrastive_divergence(
        lambda x: jnp.zeros(x.shape[0]),
        jnp.zeros((1, _SIZE)),
        SampleBuffer((_SIZE,), capacity=1),
        n_mcmc_steps=1,
        noise_scale=noise_scale,
        key=jax.random.key(0),
    )
    return np.asarray(samples[0])


def test_the_noise_is_independent_of_the_start() -> None:
    """The start points and the first noise come from different keys.

    The correlation of two independent samples of size ``n`` has standard deviation
    ``1 / sqrt(n)``; five of them bound it here. One shared key gives a correlation near 1.
    """
    start = _one_flat_step(0.0)
    moved = _one_flat_step(0.01)
    is_unclipped = np.abs(moved) < 1.0

    correlation = np.corrcoef(start[is_unclipped], (moved - start)[is_unclipped])[0, 1]

    assert abs(correlation) < 5.0 / np.sqrt(is_unclipped.sum())


def test_the_fresh_samples_do_not_depend_on_the_fill() -> None:
    """The choice of stored samples and the noise come from different keys."""
    key = jax.random.key(1)
    short, full = (SampleBuffer((3,), capacity=8, reinit_prob=1.0) for _ in range(2))
    short.update_buffer(jnp.zeros((1, 3)))
    full.update_buffer(jnp.zeros((8, 3)))

    np.testing.assert_array_equal(short.sample_initial(4, key=key), full.sample_initial(4, key=key))
