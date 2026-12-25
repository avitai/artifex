"""From configuration to training, with an extension that adds a loss term."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    ExtensionConfig,
    OptimizerConfig,
    TrainingConfig,
    VAEConfig,
)
from artifex.generative_models.extensions.base import LossExtension
from artifex.generative_models.extensions.registry import ExtensionsRegistry
from artifex.generative_models.factory import core, create_model_with_extensions
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig


class OffsetPenalty(LossExtension):
    """Penalise the squared distance of the latent means to a learned offset."""

    def __init__(self, config: ExtensionConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Start the offset at one."""
        super().__init__(config, rngs=rngs)
        self.offset = nnx.Param(jnp.ones(()))

    def loss_fn(self, batch, model_outputs):
        """Return the raw penalty."""
        del batch
        return jnp.mean(jnp.square(model_outputs["mean"] - self.offset))


@pytest.fixture
def vae_config() -> VAEConfig:
    """Return a small dense VAE."""
    sizes = {"latent_dim": 4, "activation": "relu"}
    return VAEConfig(
        name="vae",
        encoder=EncoderConfig(name="encoder", input_shape=(8, 8, 1), hidden_dims=(16,), **sizes),
        decoder=DecoderConfig(name="decoder", output_shape=(8, 8, 1), hidden_dims=(16,), **sizes),
        encoder_type="dense",
    )


@pytest.fixture
def batch() -> dict[str, jax.Array]:
    """Return four images."""
    return {"image": jax.random.uniform(jax.random.key(1), (4, 8, 8, 1))}


@pytest.fixture(autouse=True)
def registry(monkeypatch) -> None:
    """Give the factory a registry of its own that knows the penalty."""
    registry = ExtensionsRegistry()
    registry.register_extension("offset", OffsetPenalty, ["image"], ["regularization"])
    monkeypatch.setattr(core, "get_extensions_registry", lambda: registry)


def _trainer(vae_config: VAEConfig, weight: float) -> tuple[Trainer, OffsetPenalty]:
    """Build the model, its penalty and the trainer from configuration."""
    model, extensions = create_model_with_extensions(
        vae_config,
        extensions_config={"offset": ExtensionConfig(name="offset", weight=weight)},
        rngs=nnx.Rngs(0),
    )
    objective = VAETrainer(VAETrainingConfig(kl_annealing="none"))
    optimizer = OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2)
    trainer = Trainer(
        model,
        TrainingConfig(name="training", num_epochs=1, batch_size=4, optimizer=optimizer),
        rng=jax.random.key(0),
        loss_fn=objective.create_loss_fn(),
    )
    penalty = extensions["offset"]
    assert isinstance(penalty, OffsetPenalty)
    return trainer, penalty


def test_the_penalty_adds_to_the_loss_and_its_parameter_is_trained(vae_config, batch) -> None:
    """One step reports the weighted term in the total and moves the learned offset."""
    trainer, penalty = _trainer(vae_config, 0.5)
    metrics = trainer.train_step(batch)

    assert float(metrics["offset"]) > 0.0
    parts = [metrics[name] for name in ("reconstruction_loss", "kl_loss", "offset")]
    # Three float32 additions: the rounding error is at most 3 eps of the sum
    np.testing.assert_allclose(
        metrics["loss"], sum(map(float, parts)), rtol=3 * np.finfo(np.float32).eps
    )
    assert float(trainer.model.extensions["offset"].offset[...]) != 1.0
    assert trainer.model.extensions["offset"] is penalty


def test_a_zero_weight_leaves_the_offset_where_it_was(vae_config, batch) -> None:
    """A term of weight zero adds nothing to the loss and gives a zero gradient."""
    trainer, penalty = _trainer(vae_config, 0.0)
    metrics = trainer.train_step(batch)

    assert float(metrics["offset"]) == 0.0
    assert float(penalty.offset[...]) == 1.0


def test_the_penalty_works_under_vmap() -> None:
    """The loss of each row equals the loss computed on that row alone."""
    penalty = OffsetPenalty(ExtensionConfig(name="offset"))
    means = jax.random.normal(jax.random.key(0), (8, 4))
    losses = jax.vmap(lambda mean: penalty.loss_fn({}, {"mean": mean}))(means)
    expected = jnp.stack([penalty.loss_fn({}, {"mean": mean}) for mean in means])
    # The subtraction counts twice in a square; with the squaring and the three additions each side
    # is within six roundings of half an eps, and two sides are compared
    np.testing.assert_allclose(losses, expected, rtol=6 * np.finfo(np.float32).eps)
