"""Tests for Trainer class with unified configuration system."""

import ast
import dataclasses
import inspect

import jax
import jax.numpy as jnp
import optax
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    VAEConfig,
)
from artifex.generative_models.core.configuration.base_dataclass import BaseConfig
from artifex.generative_models.core.configuration.network_configs import (
    DecoderConfig,
    EncoderConfig,
)
from artifex.generative_models.factory import create_model
from artifex.generative_models.training import trainer as trainer_module
from artifex.generative_models.training.trainer import Trainer


@pytest.fixture
def rngs():
    """Standard fixture for rngs."""
    return nnx.Rngs(42)


@pytest.fixture
def model_config():
    """Valid VAEConfig for creating a model."""
    encoder = EncoderConfig(
        name="test_encoder",
        input_shape=(28, 28, 1),
        latent_dim=32,
        hidden_dims=(256, 128),
        activation="gelu",
    )
    decoder = DecoderConfig(
        name="test_decoder",
        latent_dim=32,
        output_shape=(28, 28, 1),
        hidden_dims=(128, 256),
        activation="gelu",
    )
    return VAEConfig(
        name="test_vae",
        encoder=encoder,
        decoder=decoder,
        encoder_type="dense",
        kl_weight=1.0,
    )


@pytest.fixture
def model(model_config, rngs):
    """Create a test model."""
    return create_model(config=model_config, rngs=rngs)


@pytest.fixture
def valid_training_config():
    """Valid TrainingConfig for testing."""
    optimizer_config = OptimizerConfig(
        name="adam_optimizer",
        optimizer_type="adam",
        learning_rate=1e-3,
    )

    scheduler_config = SchedulerConfig(
        name="cosine_scheduler",
        scheduler_type="cosine",
        warmup_steps=100,
    )

    return TrainingConfig(
        name="test_training",
        batch_size=32,
        num_epochs=10,
        optimizer=optimizer_config,
        scheduler=scheduler_config,
    )


@pytest.fixture
def optimizer():
    """Create a simple optimizer."""
    return optax.adam(1e-3)


@pytest.fixture
def explicit_loss_fn():
    """Explicit objective for the generic Trainer contract."""

    def loss_fn(model, batch, rng, step):
        del model, batch, rng, step
        loss = jnp.array(0.0)
        return loss, {"loss": loss}

    return loss_fn


class TestTrainerUnifiedConfig:
    """Test Trainer class with unified configuration requirements."""

    def test_trainer_requires_explicit_loss_fn(self, model, optimizer, valid_training_config):
        """Generic Trainer should require an explicit objective."""
        with pytest.raises(TypeError, match="loss_fn"):
            Trainer(
                model=model,
                optimizer=optimizer,
                training_config=valid_training_config,
                rng=jax.random.key(0),
            )

    def test_trainer_requires_training_configuration(self, model, optimizer, explicit_loss_fn):
        """Test that Trainer raises TypeError for non-TrainingConfig."""
        # Dict config should raise TypeError
        with pytest.raises(TypeError, match="training_config must be a TrainingConfig"):
            Trainer(
                model=model,
                optimizer=optimizer,
                training_config={"learning_rate": 1e-3, "batch_size": 32},
                rng=jax.random.key(0),
                loss_fn=explicit_loss_fn,
            )

        # Any other type should raise TypeError
        with pytest.raises(TypeError, match="training_config must be a TrainingConfig"):
            Trainer(
                model=model,
                optimizer=optimizer,
                training_config="invalid",
                rng=jax.random.key(0),
                loss_fn=explicit_loss_fn,
            )

        # None should raise TypeError (required parameter)
        with pytest.raises(TypeError, match="training_config is required"):
            Trainer(
                model=model,
                optimizer=optimizer,
                training_config=None,
                rng=jax.random.key(0),
                loss_fn=explicit_loss_fn,
            )

    def test_trainer_accepts_training_configuration(
        self, model, optimizer, valid_training_config, explicit_loss_fn
    ):
        """Test that Trainer works correctly with TrainingConfig."""
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            training_config=valid_training_config,
            rng=jax.random.key(0),
            loss_fn=explicit_loss_fn,
        )

        # Trainer should be created successfully
        assert trainer is not None
        assert trainer.training_config == valid_training_config
        assert trainer.model is model
        assert trainer.optimizer is optimizer

    def test_trainer_training_config_attributes_accessible(
        self, model, optimizer, valid_training_config, explicit_loss_fn
    ):
        """Test that TrainingConfig attributes are accessible in trainer."""
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            training_config=valid_training_config,
            rng=jax.random.key(0),
            loss_fn=explicit_loss_fn,
        )

        # Should be able to access training config attributes
        assert trainer.training_config.optimizer.learning_rate == 1e-3
        assert trainer.training_config.batch_size == 32
        assert trainer.training_config.num_epochs == 10
        assert trainer.training_config.optimizer.optimizer_type == "adam"

    def test_trainer_with_all_parameters(
        self, model, optimizer, valid_training_config, explicit_loss_fn, tmp_path
    ):
        """Test Trainer with all parameters including typed config.

        The trainer resolves its checkpoint directory through substrax's resolver, so the
        expectation is the resolved path: on macOS ``/tmp`` is a link to ``/private/tmp``.
        """
        workdir = tmp_path / "run"
        config = dataclasses.replace(
            valid_training_config,
            checkpoint_dir=workdir / "checkpoints",
            save_frequency=500,
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            training_config=config,
            rng=jax.random.key(0),
            loss_fn=explicit_loss_fn,
            train_data_loader=lambda: None,  # Mock data loader
            workdir=str(workdir),
        )

        assert trainer.training_config == config
        assert trainer.workdir == str(workdir)
        assert trainer.checkpoint_dir == (workdir / "checkpoints").resolve()
        assert trainer.training_config.save_frequency == 500

    def test_legacy_training_config_rejected(self, model, optimizer, explicit_loss_fn):
        """Test that legacy training config classes are rejected."""

        # Mock a legacy training config class
        class LegacyTrainingConfig:
            def __init__(self):
                self.learning_rate = 1e-3
                self.batch_size = 32
                self.num_epochs = 10

        legacy_config = LegacyTrainingConfig()

        with pytest.raises(TypeError, match="training_config must be a TrainingConfig"):
            Trainer(
                model=model,
                optimizer=optimizer,
                training_config=legacy_config,
                rng=jax.random.key(0),
                loss_fn=explicit_loss_fn,
            )

    def test_training_configuration_validation(self, model, optimizer, explicit_loss_fn):
        """Test that invalid TrainingConfig raises appropriate errors."""
        # Test with minimal valid config
        minimal_optimizer = OptimizerConfig(
            name="minimal_optimizer",
            optimizer_type="adam",
            learning_rate=1e-3,
        )

        minimal_config = TrainingConfig(
            name="minimal",
            optimizer=minimal_optimizer,
            batch_size=32,
            num_epochs=1,
        )

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            training_config=minimal_config,
            rng=jax.random.key(0),
            loss_fn=explicit_loss_fn,
        )
        assert trainer.training_config == minimal_config

    def test_trainer_methods_with_typed_config(
        self, model, optimizer, valid_training_config, explicit_loss_fn
    ):
        """Test that trainer methods can access typed config properly."""
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            training_config=valid_training_config,
            rng=jax.random.key(0),
            loss_fn=explicit_loss_fn,
        )

        # Test that we can access config in trainer methods
        # This tests the integration, not the actual training
        assert hasattr(trainer, "training_config")
        assert isinstance(trainer.training_config, TrainingConfig)

        # The trainer should be able to use config for training parameters
        if hasattr(trainer, "get_learning_rate"):
            lr = trainer.get_learning_rate()
            assert lr == valid_training_config.learning_rate


def test_the_trainer_reads_every_training_setting():
    """A setting that no code reads looks configured and does nothing."""
    read = {
        node.attr
        for node in ast.walk(ast.parse(inspect.getsource(trainer_module)))
        if isinstance(node, ast.Attribute)
        and ast.unparse(node.value) in ("training_config", "self.training_config")
    }
    settings = {field.name for field in dataclasses.fields(TrainingConfig)} - {
        field.name for field in dataclasses.fields(BaseConfig)
    }
    # The caller passes the number of epochs to Trainer.train.
    assert settings - read == {"num_epochs"}
