"""Tests for configuration validation utilities.

Following TDD: These tests are written BEFORE implementation.
They define the expected behavior of validation utilities.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.data_config import DataConfig
from artifex.generative_models.core.configuration.optimizer_config import OptimizerConfig
from artifex.generative_models.core.configuration.training_config import TrainingConfig
from artifex.generative_models.core.configuration.validation import (
    normalize_fields,
    validate_activation,
    validate_dropout_rate,
    validate_learning_rate,
    validate_positive_float,
    validate_positive_tuple,
    validate_probability,
)
from artifex.generative_models.models.backbones.perceiver import PerceiverCrossAttentionConfig
from artifex.generative_models.models.backbones.vit import PatchEmbedding
from artifex.generative_models.models.energy.mcmc import SampleBuffer


class TestSubstraxIntegerValidationAdoption:
    """Integer validators are owned by substrax.validation and applied via normalize_fields."""

    def test_normalize_fields_validates_and_stores_optional_and_required_fields(self) -> None:
        """normalize_fields normalizes required fields and skips None when allow_none=True."""

        @dataclass(frozen=True)
        class _Dummy:
            a: int
            b: int | None = None

            def __post_init__(self) -> None:
                normalize_fields(self, validate_positive_int, "a")
                normalize_fields(self, validate_positive_int, "b", allow_none=True)

        d_none = _Dummy(a=np.int64(3))  # type: ignore[arg-type]
        assert d_none.a == 3 and type(d_none.a) is int
        assert d_none.b is None

        d_both = _Dummy(a=np.int64(3), b=jnp.int32(5))  # type: ignore[arg-type]
        assert d_both.b == 5 and type(d_both.b) is int

    def test_configs_and_modules_normalize_pep357_integers_to_python_int(self) -> None:
        """PEP 357 integer scalars are accepted and stored as plain Python int."""
        opt_cfg = OptimizerConfig(name="opt", optimizer_type="adam", learning_rate=1e-3)
        train_cfg = TrainingConfig(
            name="t",
            optimizer=opt_cfg,
            batch_size=np.int64(16),  # type: ignore[arg-type]
            num_epochs=jnp.int32(4),  # type: ignore[arg-type]
        )
        assert train_cfg.batch_size == 16
        assert type(train_cfg.batch_size) is int
        assert train_cfg.num_epochs == 4
        assert type(train_cfg.num_epochs) is int

        data_cfg = DataConfig(
            name="d",
            dataset_name="mnist",
            num_workers=np.int64(0),  # type: ignore[arg-type]
            prefetch_factor=jnp.int32(2),  # type: ignore[arg-type]
        )
        assert data_cfg.num_workers == 0
        assert type(data_cfg.num_workers) is int
        assert data_cfg.prefetch_factor == 2
        assert type(data_cfg.prefetch_factor) is int

        perceiver_cfg = PerceiverCrossAttentionConfig(
            query_dim=np.int64(8),  # type: ignore[arg-type]
            context_dim=jnp.int32(16),  # type: ignore[arg-type]
            num_heads=np.int64(2),  # type: ignore[arg-type]
        )
        assert type(perceiver_cfg.query_dim) is int
        assert type(perceiver_cfg.context_dim) is int
        assert type(perceiver_cfg.num_heads) is int

        buf = SampleBuffer(sample_shape=(4,), capacity=np.int64(8))  # type: ignore[arg-type]
        assert buf.capacity == 8
        assert type(buf.capacity) is int

        patch = PatchEmbedding(
            patch_size=(2, 2),
            in_channels=np.int64(3),  # type: ignore[arg-type]
            embed_dim=jnp.int32(8),  # type: ignore[arg-type]
            rngs=nnx.Rngs(0),
        )
        assert type(patch.in_channels) is int
        assert type(patch.embed_dim) is int

        with pytest.raises(TypeError):
            TrainingConfig(name="t", optimizer=opt_cfg, batch_size=True)
        with pytest.raises(TypeError):
            jax.jit(lambda b: TrainingConfig(name="t", optimizer=opt_cfg, batch_size=b))(
                jnp.int32(8)
            )
        with pytest.raises(ValueError, match="positive integer >= 1"):
            TrainingConfig(name="t", optimizer=opt_cfg, batch_size=0)
        with pytest.raises(ValueError, match="non-negative integer >= 0"):
            DataConfig(name="d", dataset_name="mnist", num_workers=-1)


class TestValidatePositiveFloat:
    """Test validate_positive_float utility."""

    def test_valid_positive_float(self):
        """Test that valid positive floats pass."""
        validate_positive_float(0.1, "test_field")
        validate_positive_float(1.5, "test_field")
        validate_positive_float(100.0, "test_field")

    def test_zero_raises(self):
        """Test that zero raises ValueError."""
        with pytest.raises(ValueError, match="test_field must be positive"):
            validate_positive_float(0.0, "test_field")

    def test_negative_raises(self):
        """Test that negative floats raise ValueError."""
        with pytest.raises(ValueError, match="test_field must be positive"):
            validate_positive_float(-0.1, "test_field")


class TestValidatePositiveTuple:
    """Test validate_positive_tuple utility."""

    def test_valid_positive_tuple(self):
        """Test that valid positive tuples pass."""
        validate_positive_tuple((1, 2, 3), "test_field")
        validate_positive_tuple((100,), "test_field")
        validate_positive_tuple((512, 256, 128), "test_field")

    def test_empty_tuple_raises(self):
        """Test that empty tuple raises ValueError."""
        with pytest.raises(ValueError, match="test_field must have at least 1 element"):
            validate_positive_tuple((), "test_field")

    def test_tuple_with_zero_raises(self):
        """Test that tuple containing zero raises ValueError."""
        with pytest.raises(ValueError, match="All test_field must be positive"):
            validate_positive_tuple((1, 0, 3), "test_field")

    def test_tuple_with_negative_raises(self):
        """Test that tuple containing negative raises ValueError."""
        with pytest.raises(ValueError, match="All test_field must be positive"):
            validate_positive_tuple((512, -256, 128), "test_field")

    def test_all_negative_raises(self):
        """Test that tuple with all negative values raises ValueError."""
        with pytest.raises(ValueError, match="All test_field must be positive"):
            validate_positive_tuple((-1, -2, -3), "test_field")


class TestValidateDropoutRate:
    """Test validate_dropout_rate utility."""

    def test_valid_dropout_rates(self):
        """Test that valid dropout rates pass."""
        validate_dropout_rate(0.0)  # Min
        validate_dropout_rate(0.5)  # Middle
        validate_dropout_rate(1.0)  # Max

    def test_below_zero_raises(self):
        """Test that negative dropout rate raises ValueError."""
        with pytest.raises(ValueError, match="dropout_rate must be in \\[0.0, 1.0\\]"):
            validate_dropout_rate(-0.1)

    def test_above_one_raises(self):
        """Test that dropout rate > 1.0 raises ValueError."""
        with pytest.raises(ValueError, match="dropout_rate must be in \\[0.0, 1.0\\]"):
            validate_dropout_rate(1.1)

        with pytest.raises(ValueError, match="dropout_rate must be in \\[0.0, 1.0\\]"):
            validate_dropout_rate(2.0)


class TestValidateProbability:
    """Test validate_probability utility (similar to dropout but generic)."""

    def test_valid_probabilities(self):
        """Test that valid probabilities pass."""
        validate_probability(0.0, "prob_field")
        validate_probability(0.5, "prob_field")
        validate_probability(1.0, "prob_field")

    def test_below_zero_raises(self):
        """Test that negative probability raises ValueError."""
        with pytest.raises(ValueError, match="prob_field must be in \\[0.0, 1.0\\]"):
            validate_probability(-0.1, "prob_field")

    def test_above_one_raises(self):
        """Test that probability > 1.0 raises ValueError."""
        with pytest.raises(ValueError, match="prob_field must be in \\[0.0, 1.0\\]"):
            validate_probability(1.5, "prob_field")


class TestValidateLearningRate:
    """Test validate_learning_rate utility."""

    def test_valid_learning_rates(self):
        """Test that valid learning rates pass."""
        validate_learning_rate(0.0001)
        validate_learning_rate(0.001)
        validate_learning_rate(0.1)
        validate_learning_rate(1.0)

    def test_zero_raises(self):
        """Test that zero learning rate raises ValueError."""
        with pytest.raises(ValueError, match="learning_rate must be positive"):
            validate_learning_rate(0.0)

    def test_negative_raises(self):
        """Test that negative learning rate raises ValueError."""
        with pytest.raises(ValueError, match="learning_rate must be positive"):
            validate_learning_rate(-0.001)


class TestValidateActivation:
    """Test validate_activation utility."""

    def test_valid_activations(self):
        """Test that valid activation functions pass."""
        # Common Flax NNX activations
        valid_activations = [
            "relu",
            "gelu",
            "silu",
            "swish",
            "tanh",
            "sigmoid",
            "elu",
            "leaky_relu",
        ]

        for activation in valid_activations:
            validate_activation(activation)  # Should not raise

    def test_unknown_activation_raises(self):
        """Test that unknown activation function raises ValueError."""
        with pytest.raises(ValueError, match="Unknown activation function"):
            validate_activation("nonexistent_activation")

        with pytest.raises(ValueError, match="Unknown activation function"):
            validate_activation("not_real")

    def test_case_sensitive(self):
        """Test that activation validation is case-sensitive."""
        # Should work with lowercase
        validate_activation("relu")

        # Should fail with uppercase (JAX/Flax uses lowercase)
        with pytest.raises(ValueError, match="Unknown activation function"):
            validate_activation("RELU")

    def test_suggests_valid_options(self):
        """Test that error message includes valid options."""
        try:
            validate_activation("bad_activation")
        except ValueError as e:
            error_msg = str(e)
            # Should mention some valid activations
            assert "relu" in error_msg or "gelu" in error_msg or "Valid" in error_msg


class TestValidationUtilitiesIntegration:
    """Integration tests for validation utilities."""

    def test_all_validators_fail_fast(self):
        """Test that all validators raise immediately on invalid input."""
        validators_and_invalid_inputs = [
            (validate_positive_float, (-0.1, "field")),
            (validate_positive_tuple, ((), "field")),
            (validate_dropout_rate, (1.5,)),
            (validate_probability, (-0.1, "field")),
            (validate_learning_rate, (0.0,)),
            (validate_activation, ("bad",)),
        ]

        for validator, args in validators_and_invalid_inputs:
            with pytest.raises(ValueError):
                validator(*args)

    def test_validators_accept_valid_inputs(self):
        """Test that all validators accept valid inputs without raising."""
        # These should all pass without raising
        validate_positive_float(0.1, "field")
        validate_positive_tuple((1, 2, 3), "field")
        validate_dropout_rate(0.5)
        validate_probability(0.5, "field")
        validate_learning_rate(0.001)
        validate_activation("relu")
