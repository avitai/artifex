"""Tests for training utilities."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from artifex.generative_models.training.utils import (
    extract_batch_data,
    sample_logit_normal,
    sample_u_shaped,
)


class TestExtractBatchData:
    """Tests for extract_batch_data utility."""

    def test_extract_image_key(self):
        """Test extraction with image key."""
        batch = {"image": jnp.ones((32, 28, 28, 1))}
        data = extract_batch_data(batch)
        assert data.shape == (32, 28, 28, 1)

    def test_extract_data_key(self):
        """Test extraction with data key."""
        batch = {"data": jnp.ones((32, 28, 28, 1))}
        data = extract_batch_data(batch)
        assert data.shape == (32, 28, 28, 1)

    def test_image_priority_over_data(self):
        """Test that image key has priority over data key."""
        batch = {
            "image": jnp.ones((32, 28, 28, 1)),
            "data": jnp.zeros((32, 28, 28, 1)),
        }
        data = extract_batch_data(batch)
        assert jnp.allclose(data, 1.0)

    def test_custom_keys(self):
        """Test with custom key priority."""
        batch = {"features": jnp.ones((32, 64))}
        data = extract_batch_data(batch, keys=("features",))
        assert data.shape == (32, 64)

    def test_raises_on_missing_key(self):
        """Test that KeyError is raised when no keys found."""
        batch = {"unknown": jnp.ones((32, 28, 28, 1))}
        with pytest.raises(KeyError):
            extract_batch_data(batch)


class TestSampleLogitNormal:
    """Tests for sample_logit_normal utility."""

    def test_output_in_range(self):
        """Test that output is in (0, 1) range."""
        import jax

        key = jax.random.key(0)
        samples = sample_logit_normal(key, (1000,))
        assert jnp.all(samples > 0)
        assert jnp.all(samples < 1)


class TestSampleUShaped:
    """Tests for sample_u_shaped utility."""

    def test_output_in_range(self):
        """Test that output is in [0, 1] range."""
        import jax

        key = jax.random.key(0)
        samples = sample_u_shaped(key, (1000,))
        assert jnp.all(samples >= 0)
        assert jnp.all(samples <= 1)


class TestTrainingUtilsJAXTransformCompatibility:
    """Tensor utilities used by trainer steps should remain transform safe."""

    def test_batch_extractor_is_jittable_and_differentiable(self):
        data = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

        def batch_loss(values):
            return jnp.sum(extract_batch_data({"image": values}) ** 2)

        assert jax.jit(batch_loss)(data) == batch_loss(data)
        assert jnp.array_equal(jax.grad(batch_loss)(data), 2.0 * data)

    def test_sampling_helpers_are_jittable_with_differentiable_parameters(self):
        key = jax.random.key(42)

        def logit_normal_loss(loc, scale):
            return jnp.sum(sample_logit_normal(key, (8,), loc=loc, scale=scale))

        logit_value = jax.jit(logit_normal_loss)(0.1, 0.7)
        loc_grad, scale_grad = jax.grad(logit_normal_loss, argnums=(0, 1))(0.1, 0.7)
        u_samples = jax.jit(lambda: sample_u_shaped(key, (8,)))()

        assert logit_value.shape == ()
        assert jnp.isfinite(logit_value)
        assert jnp.isfinite(loc_grad)
        assert jnp.isfinite(scale_grad)
        assert u_samples.shape == (8,)
        assert jnp.all(jnp.isfinite(u_samples))
