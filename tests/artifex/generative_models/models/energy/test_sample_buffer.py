"""The sample buffer holds its samples in arrays of fixed size, so compiled steps can use it."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import EBM, persistent_contrastive_divergence
from artifex.generative_models.models.energy.mcmc import SampleBuffer


def _numbered(first: int, count: int) -> jax.Array:
    """Return ``count`` samples of shape ``(2,)`` whose entries are their number, above 1."""
    numbers = jnp.arange(first, first + count, dtype=jnp.float32) + 10.0
    return jnp.stack([numbers, numbers], axis=1)


def _stored(buffer: SampleBuffer) -> set[float]:
    """Return the numbers of the samples a buffer holds."""
    filled = np.asarray(buffer.samples[...])[: int(buffer.num_samples), 0]
    return set((filled - 10.0).tolist())


def _ebm(*, capacity: int = 16) -> EBM:
    return EBM(
        EBMConfig(
            name="model",
            input_dim=2,
            energy_network=EnergyNetworkConfig(name="net", hidden_dims=(4,), activation="silu"),
            mcmc=MCMCConfig(name="chains", n_steps=2),
            sample_buffer=SampleBufferConfig(name="buffer", capacity=capacity),
        ),
        rngs=nnx.Rngs(params=0, noise=1, sample=2),
    )


@pytest.mark.parametrize("batch_sizes", [(3, 3, 3, 3), (4, 5), (12,), (2, 12, 1), (5,)])
def test_the_newest_samples_are_kept(batch_sizes: tuple[int, ...]) -> None:
    """A full buffer replaces its oldest samples, and a batch above capacity keeps its last ones."""
    buffer = SampleBuffer((2,), capacity=5)
    total = 0
    for size in batch_sizes:
        buffer.update_buffer(_numbered(total, size))
        total += size

    assert _stored(buffer) == set(range(max(0, total - 5), total))


def test_an_empty_buffer_starts_every_chain_from_noise() -> None:
    """Nothing stored is read before the first update, and after ``clear``."""
    buffer = SampleBuffer((2,), capacity=4, reinit_prob=0.0)
    key = jax.random.key(0)
    before = buffer.sample_initial(64, key=key)

    buffer.update_buffer(_numbered(0, 4))
    buffer.clear()

    assert jnp.unique(before).size == before.size
    assert jnp.all(jnp.abs(before) <= 1.0)
    np.testing.assert_array_equal(buffer.sample_initial(64, key=key), before)


def test_a_partly_filled_buffer_gives_only_stored_samples() -> None:
    """The draw covers the filled part, also when the batch is larger than it."""
    buffer = SampleBuffer((2,), capacity=100, reinit_prob=0.0)
    buffer.update_buffer(_numbered(0, 3))

    starts = np.asarray(buffer.sample_initial(64, key=jax.random.key(0)))

    assert set((starts[:, 0] - 10.0).tolist()) == {0.0, 1.0, 2.0}


def test_the_share_of_fresh_starts_is_the_configured_one() -> None:
    """The count of fresh starts is binomial; five standard deviations bound it."""
    count, probability = 20_000, 0.05
    buffer = SampleBuffer((2,), capacity=8, reinit_prob=probability)
    buffer.update_buffer(_numbered(0, 8))

    starts = buffer.sample_initial(count, key=jax.random.key(0))
    fresh = int((jnp.abs(starts[:, 0]) <= 1.0).sum())

    deviation = np.sqrt(count * probability * (1.0 - probability))
    assert abs(fresh - count * probability) < 5.0 * deviation


def test_every_stored_sample_is_equally_likely() -> None:
    """The draw is uniform; five standard deviations bound each sample's count."""
    count, capacity = 20_000, 8
    buffer = SampleBuffer((2,), capacity=capacity, reinit_prob=0.0)
    buffer.update_buffer(_numbered(0, 11))

    starts = buffer.sample_initial(count, key=jax.random.key(0))
    _, counts = np.unique(np.asarray(starts[:, 0]), return_counts=True)

    deviation = np.sqrt(count / capacity * (1.0 - 1.0 / capacity))
    assert counts.size == capacity
    assert np.all(np.abs(counts - count / capacity) < 5.0 * deviation)


def _round(buffer: SampleBuffer, key: jax.Array) -> jax.Array:
    """Draw starts, store them moved by one, and return them."""
    starts = buffer.sample_initial(3, key=key)
    buffer.update_buffer(starts + 1.0)
    return starts


def _run_eagerly(buffer: SampleBuffer, keys: jax.Array) -> jax.Array:
    return jnp.stack([_round(buffer, key) for key in keys])


def _run_jitted(buffer: SampleBuffer, keys: jax.Array) -> jax.Array:
    step = nnx.jit(_round)
    return jnp.stack([step(buffer, key) for key in keys])


def _run_scanned(buffer: SampleBuffer, keys: jax.Array) -> jax.Array:
    @nnx.scan
    def body(buffer: SampleBuffer, key: jax.Array) -> tuple[SampleBuffer, jax.Array]:
        return buffer, _round(buffer, key)

    return body(buffer, keys)[1]


@pytest.mark.parametrize("run", [_run_jitted, _run_scanned])
def test_a_compiled_run_equals_an_eager_one(
    run: Callable[[SampleBuffer, jax.Array], jax.Array],
) -> None:
    """The buffer keeps the samples a compiled function stores, across the point it wraps."""
    keys = jax.random.split(jax.random.key(0), 6)
    eager, compiled = SampleBuffer((2,), capacity=7), SampleBuffer((2,), capacity=7)

    starts = _run_eagerly(eager, keys)

    np.testing.assert_array_equal(run(compiled, keys), starts)
    np.testing.assert_array_equal(compiled.samples[...], eager.samples[...])
    assert compiled.num_samples == eager.num_samples == 7


def test_a_training_step_compiles_once() -> None:
    """Neither the fill nor the number of fresh starts changes a shape."""
    traces = []

    @nnx.jit
    def step(model: EBM, batch: jax.Array, rngs: nnx.Rngs) -> jax.Array:
        traces.append(None)
        return model.train_step({"data": batch}, rngs=rngs)["total_loss"]

    model = _ebm()
    step_rngs = nnx.Rngs(noise=1, sample=2)
    for _ in range(5):
        step(model, jnp.ones((6, 2)), step_rngs)

    assert len(traces) == 1
    assert model.sample_buffer.num_samples == 16


def test_no_gradient_reaches_the_weights_through_the_chain() -> None:
    """Contrastive divergence holds its samples constant, and the buffer stores them."""
    buffer = SampleBuffer((2,), capacity=4)

    def mean_sample(scale: jax.Array, buffer: SampleBuffer) -> jax.Array:
        _, samples = persistent_contrastive_divergence(
            lambda x: scale * jnp.sum(x**2, axis=-1),
            jnp.ones((4, 2)),
            buffer,
            n_mcmc_steps=3,
            grad_clip=100.0,
            key=jax.random.key(0),
        )
        return samples.mean()

    gradient = nnx.grad(mean_sample)(jnp.asarray(1.0), buffer)

    assert gradient == 0.0
    assert buffer.num_samples == 4
    assert jnp.all(jnp.isfinite(buffer.samples[...]))


def test_the_buffer_is_saved_with_the_model_and_is_not_trained() -> None:
    """A restored model continues its chains, and the optimizer sees only the network."""
    model = _ebm()
    model.train_step({"data": jnp.ones((3, 2))}, rngs=nnx.Rngs(1))
    graph, state = nnx.split(model)
    restored = nnx.merge(graph, state)
    optimizer = nnx.Optimizer(model, optax.sgd(1.0), wrt=nnx.Param)

    np.testing.assert_array_equal(
        restored.sample_buffer.samples[...], model.sample_buffer.samples[...]
    )
    assert restored.sample_buffer.num_samples == 3
    assert "sample_buffer" not in nnx.to_pure_dict(nnx.state(model, optimizer.wrt))


def test_samples_read_from_the_buffer_are_stored_ones() -> None:
    """``sample_from_buffer`` adds no fresh noise."""
    model = _ebm()
    model.sample_buffer.update_buffer(_numbered(0, 4))

    assert jnp.all(model.sample_from_buffer(200, rngs=nnx.Rngs(sample=1)) >= 10.0)


def test_samples_of_another_shape_are_refused() -> None:
    """The message names both shapes."""
    with pytest.raises(ValueError, match=r"\(3,\).*\(2,\)"):
        SampleBuffer((2,), capacity=4).update_buffer(jnp.zeros((1, 3)))


@pytest.mark.parametrize(
    "wrong", [{"capacity": 0}, {"reinit_prob": 1.5}, {"reinit_prob": -0.1}], ids=str
)
def test_settings_out_of_range_are_refused(wrong: dict[str, float]) -> None:
    """A buffer holds at least one sample, and the share of fresh starts is a probability."""
    with pytest.raises(ValueError, match=next(iter(wrong))):
        SampleBuffer((2,), **wrong)
