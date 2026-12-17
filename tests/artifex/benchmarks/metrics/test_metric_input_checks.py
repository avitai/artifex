"""Calling a metric checks its inputs first, and the checks allow what the metric can compute."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.benchmarks.metrics.image import create_fid_metric, create_is_metric, create_ssim_metric
from artifex.generative_models.core.protocols.metrics import MetricBase


class Difference(MetricBase):
    """The mean difference of two arrays of one shape."""

    def __init__(self) -> None:
        """Name the metric."""
        super().__init__(name="difference")

    def compute(self, real_data: jax.Array, generated_data: jax.Array) -> dict[str, float]:
        """Return the mean difference, which broadcasting would give for other shapes too."""
        return {"difference": float(jnp.mean(real_data - generated_data))}

    def validate_inputs(self, real_data: jax.Array, generated_data: jax.Array) -> None:
        """Refuse arrays of different shapes."""
        if real_data.shape != generated_data.shape:
            raise ValueError("shapes differ")


def _pixels(images: jax.Array) -> jax.Array:
    """Use the pixels as the features."""
    return images.reshape(images.shape[0], -1)


def _images(seed: int, count: int) -> jax.Array:
    """Draw images of one channel."""
    return jax.random.uniform(jax.random.key(seed), (count, 16, 16, 1))


def test_a_call_refuses_inputs_the_metric_does_not_accept() -> None:
    """The refusal comes before a result that broadcasting would make look valid."""
    metric = Difference()

    assert metric(jnp.ones((2, 3)), jnp.zeros((2, 3))) == {"difference": 1.0}
    with pytest.raises(ValueError, match="shapes differ"):
        metric(jnp.ones((2, 3)), jnp.zeros((1, 3)))


def test_fid_compares_sets_of_different_sizes() -> None:
    """The distance is between two distributions, and the caller's extractor fits the channels."""
    metric = create_fid_metric(nnx.Rngs(0), feature_extractor=_pixels)
    real, generated = _images(1, 8), _images(2, 6)

    assert metric(real, generated) == metric.compute(real, generated)
    with pytest.raises(ValueError, match="4D"):
        metric(real[0], generated)


def test_the_inception_score_takes_the_channels_its_classifier_takes() -> None:
    """The classifier is the caller's, so the metric does not fix the number of channels."""
    metric = create_is_metric(nnx.Rngs(0), classifier=_pixels, splits=1)
    generated = _images(3, 8)

    assert metric(generated, generated) == metric.compute(generated, generated)


def test_ssim_compares_images_of_one_channel() -> None:
    """Structural similarity is computed per channel, so grey images are valid."""
    metric = create_ssim_metric(nnx.Rngs(0))
    images = _images(4, 2)

    assert metric(images, images) == metric.compute(images, images)
    with pytest.raises(ValueError, match="shapes must match"):
        metric(images, images[:1])
