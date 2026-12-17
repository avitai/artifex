"""The primary prediction is read from a model output by its key."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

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

    def test_an_output_without_a_known_key_is_refused(self):
        """Any other entry could be a loss, a mask or an intermediate feature."""
        output = {"total_loss": jnp.ones(()), "hidden": jnp.ones((2, 4))}

        with pytest.raises(KeyError, match=r"predicted_noise.*hidden.*total_loss"):
            extract_model_prediction(output)

    def test_only_the_requested_keys_are_read(self):
        """A prediction of another kind is not used in place of the requested one."""
        output = {"predicted_noise": jnp.ones((2, 4))}

        with pytest.raises(KeyError, match=r"velocity.*predicted_noise"):
            extract_model_prediction(output, keys=("velocity",))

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
