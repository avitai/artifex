"""Extensions given to the generic Trainer hold state that a checkpoint keeps."""

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    CallbackExtensionConfig,
    ExtensionConfig,
    OptimizerConfig,
    TrainingConfig,
)
from artifex.generative_models.extensions.base import (
    CallbackExtension,
    Extension,
    LossExtension,
    ModelExtension,
)
from artifex.generative_models.training.trainer import Trainer


class Progress(Extension):
    """Hold a value the application updates between steps."""

    def __init__(self, config: ExtensionConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Start at zero."""
        super().__init__(config, rngs=rngs)
        self.seen = nnx.Variable(jnp.asarray(0))


def _loss(
    model: nnx.Module, batch: dict[str, jax.Array], rng: jax.Array, step: jax.Array
) -> tuple[jax.Array, dict[str, jax.Array]]:
    del rng, step
    loss = jnp.mean(jnp.square(model(batch["input"])))
    return loss, {}


def _trainer(extensions: dict[str, Extension] | None = None, **arguments: Any) -> Trainer:
    optimizer = OptimizerConfig(name="sgd", optimizer_type="sgd", learning_rate=0.1)
    rng = arguments.pop("rng", jax.random.key(0))
    return Trainer(
        model=nnx.Linear(3, 2, rngs=nnx.Rngs(0)),
        training_config=TrainingConfig(name="run", batch_size=4, num_epochs=1, optimizer=optimizer),
        rng=rng,
        loss_fn=_loss,
        extensions=extensions,
        **arguments,
    )


def _progress() -> Progress:
    return Progress(ExtensionConfig(name="progress"))


BATCH = {"input": jnp.ones((4, 3))}


def test_a_trainer_without_extensions_has_none() -> None:
    assert _trainer().extensions == {}


def test_a_checkpoint_keeps_the_state_of_an_extension(tmp_path) -> None:
    trainer = _trainer({"progress": _progress()}, workdir=str(tmp_path))
    trainer.train_step(BATCH)
    trainer.extensions["progress"].seen[...] = 7
    trainer.save_checkpoint()

    resumed = _trainer({"progress": _progress()}, workdir=str(tmp_path))
    resumed.load_checkpoint()
    assert int(resumed.extensions["progress"].seen[...]) == 7
    assert set(resumed.checkpoint_state()["extensions"]) == {"progress"}


def test_an_extension_that_holds_state_leaves_training_as_it_was() -> None:
    plain, extended = _trainer(), _trainer({"progress": _progress()})
    for _ in range(2):
        assert plain.train_step(BATCH)["loss"] == extended.train_step(BATCH)["loss"]


@pytest.mark.parametrize("kind", [LossExtension, ModelExtension])
def test_an_extension_with_a_loss_is_sent_to_the_model(kind: type[LossExtension]) -> None:
    with pytest.raises(ValueError, match="'penalty'.*model's extensions"):
        _trainer({"penalty": kind(ExtensionConfig(name="penalty"))})


def test_a_callback_extension_is_sent_to_the_callbacks() -> None:
    callback = CallbackExtension(CallbackExtensionConfig(name="report"))
    with pytest.raises(ValueError, match="'report'.*callbacks="):
        _trainer({"report": callback})
