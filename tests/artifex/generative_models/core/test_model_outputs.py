"""The primary prediction is read from a model output by its key."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from artifex.generative_models.core.model_outputs import extract_model_prediction


class TestExtractModelPrediction:
    """Tests for extract_model_prediction utility."""

    def test_passthrough_array(self):
        """Test that array inputs are passed through unchanged."""
        arr = jnp.ones((2, 4))
        result = extract_model_prediction(arr)
        assert result.shape == (2, 4)
        assert jnp.allclose(result, 1.0)

    def test_extract_predicted_noise_key(self):
        """Test extraction with predicted_noise key (default priority)."""
        output = {"predicted_noise": jnp.ones((2, 4))}
        result = extract_model_prediction(output)
        assert result.shape == (2, 4)
        assert jnp.allclose(result, 1.0)

    def test_extract_prediction_key(self):
        """Test extraction with prediction key."""
        output = {"prediction": jnp.zeros((3, 5))}
        result = extract_model_prediction(output)
        assert result.shape == (3, 5)
        assert jnp.allclose(result, 0.0)

    def test_extract_output_key(self):
        """Test extraction with output key."""
        output = {"output": jnp.full((4, 6), 2.0)}
        result = extract_model_prediction(output)
        assert result.shape == (4, 6)
        assert jnp.allclose(result, 2.0)

    def test_extract_noise_key(self):
        """Test extraction with noise key."""
        output = {"noise": jnp.full((2, 8), -1.0)}
        result = extract_model_prediction(output)
        assert result.shape == (2, 8)
        assert jnp.allclose(result, -1.0)

    def test_key_priority_order(self):
        """Test that keys are checked in priority order."""
        # predicted_noise should be selected over prediction
        output = {
            "prediction": jnp.zeros((2, 4)),
            "predicted_noise": jnp.ones((2, 4)),
        }
        result = extract_model_prediction(output)
        assert jnp.allclose(result, 1.0)

    def test_custom_key_priority(self):
        """Test with custom key priority."""
        output = {
            "custom_output": jnp.zeros((2, 4)),
            "predicted_noise": jnp.ones((2, 4)),
        }
        # Custom key takes priority
        result = extract_model_prediction(output, keys=("custom_output",))
        assert jnp.allclose(result, 0.0)

    def test_fallback_to_first_value(self):
        """Test fallback to first value when no standard keys found."""
        output = {"unknown_key": jnp.full((2, 4), 5.0)}
        result = extract_model_prediction(output)
        assert result.shape == (2, 4)
        assert jnp.allclose(result, 5.0)

    def test_empty_keys_uses_fallback(self):
        """Test that empty keys tuple falls back to first value."""
        output = {"any_key": jnp.ones((2, 4))}
        result = extract_model_prediction(output, keys=())
        assert jnp.allclose(result, 1.0)

    def test_preserves_dtype(self):
        """Test that dtype is preserved."""
        output = {"predicted_noise": jnp.ones((2, 4), dtype=jnp.float16)}
        result = extract_model_prediction(output)
        assert result.dtype == jnp.float16

    def test_jit_and_grad(self):
        """The lookup happens on the pytree structure, so it adds nothing to the trace."""
        data = jnp.arange(6.0).reshape(2, 3)

        def loss(values):
            return jnp.sum(extract_model_prediction({"predicted_noise": values}) ** 2)

        assert jax.jit(loss)(data) == loss(data)
        assert jnp.array_equal(jax.grad(loss)(data), 2.0 * data)
