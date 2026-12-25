"""Callback extensions run through the Trainer's callback list, outside the compiled step."""

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.callbacks import BaseCallback, CallbackList

from artifex.generative_models.core.configuration import (
    CallbackExtensionConfig,
    OptimizerConfig,
    TrainingConfig,
)
from artifex.generative_models.extensions.base import CallbackExtension, Extension
from artifex.generative_models.training.trainer import Trainer


_BATCH = 4
_STEPS_PER_EPOCH = 2


class _Recorder(CallbackExtension):
    """Record the name of every hook it receives."""

    def __init__(self, config: CallbackExtensionConfig) -> None:
        super().__init__(config)
        self.events = nnx.data([])
        self.due_steps = nnx.data([])

    def on_train_begin(self, trainer: Any) -> None:
        self.events.append("train_begin")

    def on_train_end(self, trainer: Any) -> None:
        self.events.append("train_end")

    def on_epoch_begin(self, trainer: Any, epoch: int) -> None:
        self.events.append("epoch_begin")

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict[str, Any]) -> None:
        self.events.append("epoch_end")

    def on_batch_begin(self, trainer: Any, batch: int) -> None:
        self.events.append("batch_begin")

    def on_batch_end(self, trainer: Any, batch: int, logs: dict[str, Any]) -> None:
        self.events.append("batch_end")
        if self.is_due(batch):
            self.due_steps.append(batch)

    def on_validation_begin(self, trainer: Any) -> None:
        self.events.append("validation_begin")

    def on_validation_end(self, trainer: Any, logs: dict[str, Any]) -> None:
        self.events.append("validation_end")


class _StopAfterFirstEpoch(CallbackExtension):
    """Ask the Trainer to stop once the first epoch ends."""

    should_stop = False

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict[str, Any]) -> None:
        self.should_stop = True


def _config(**overrides: Any) -> CallbackExtensionConfig:
    return CallbackExtensionConfig(name="callback", **overrides)


def _data() -> dict[str, jax.Array]:
    inputs = jnp.arange(_STEPS_PER_EPOCH * _BATCH * 2, dtype=jnp.float32).reshape(-1, 2) / 10.0
    return {"input": inputs, "target": jnp.sum(inputs, axis=1, keepdims=True)}


def _trainer(
    tmp_path: Path, callback: CallbackExtension, traces: list[None] | None = None
) -> Trainer:
    def loss_fn(
        model: nnx.Linear, batch: dict[str, jax.Array], rng: jax.Array, step: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del rng, step
        if traces is not None:
            traces.append(None)
        return jnp.mean(jnp.square(model(batch["input"]) - batch["target"])), {}

    return Trainer(
        model=nnx.Linear(2, 1, rngs=nnx.Rngs(0)),
        training_config=TrainingConfig(
            name="callbacks",
            batch_size=_BATCH,
            num_epochs=1,
            checkpoint_dir=tmp_path,
            optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
        ),
        rng=jax.random.key(0),
        loss_fn=loss_fn,
        callbacks=CallbackList([callback]),
    )


def test_a_callback_extension_is_an_extension_and_a_substrax_callback() -> None:
    callback = CallbackExtension(_config())

    assert isinstance(callback, Extension)
    assert isinstance(callback, BaseCallback)


def test_the_trainer_calls_all_eight_hooks_in_order(tmp_path: Path) -> None:
    callback = _Recorder(_config())

    _trainer(tmp_path, callback).train(
        _data(), num_epochs=1, batch_size=_BATCH, val_data=_data(), val_interval=100
    )

    assert list(callback.events) == [
        "train_begin",
        "epoch_begin",
        *["batch_begin", "batch_end"] * _STEPS_PER_EPOCH,
        "validation_begin",
        "validation_end",
        "epoch_end",
        "train_end",
    ]


def test_a_callback_that_records_every_batch_does_not_recompile_the_step(tmp_path: Path) -> None:
    traces: list[None] = []
    callback = _Recorder(_config())

    _trainer(tmp_path, callback, traces).train(_data(), num_epochs=3, batch_size=_BATCH)

    assert list(callback.events).count("batch_end") == 3 * _STEPS_PER_EPOCH
    assert len(traces) == 1


def test_a_callback_extension_is_refused_outside_the_callback_list() -> None:
    callback = CallbackExtension(CallbackExtensionConfig(name="report"))
    with pytest.raises(ValueError, match="'report'.*callbacks="):
        Trainer(
            model=nnx.Linear(2, 1, rngs=nnx.Rngs(0)),
            training_config=TrainingConfig(
                name="callbacks",
                optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
            ),
            rng=jax.random.key(0),
            loss_fn=lambda *_: (jnp.zeros(()), {}),
            extensions={"report": callback},
        )


def test_a_callback_extension_can_stop_training(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, _StopAfterFirstEpoch(_config()))

    trainer.train(_data(), num_epochs=5, batch_size=_BATCH)

    assert trainer.step == _STEPS_PER_EPOCH


def test_a_callback_is_due_every_frequency_steps(tmp_path: Path) -> None:
    callback = _Recorder(_config(frequency=3))

    _trainer(tmp_path, callback).train(_data(), num_epochs=3, batch_size=_BATCH)

    assert list(callback.due_steps) == [3, 6]


@pytest.mark.parametrize("step", [0, 1, 3])
def test_a_disabled_callback_is_never_due(step: int) -> None:
    assert not CallbackExtension(_config(enabled=False)).is_due(step)
