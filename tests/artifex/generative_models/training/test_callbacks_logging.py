"""Tests for the logging and progress callbacks.

The TensorBoard tests read back the event files that the real writer produced. The W&B tests
replace ``wandb.init`` and ``wandb.log``, because a real run starts a service process.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    LoggerCallback,
    LoggerCallbackConfig,
    ProgressBarCallback,
    ProgressBarConfig,
    WandbLoggerCallback,
    WandbLoggerConfig,
)
from artifex.generative_models.training.callbacks.tensorboard import (
    TensorBoardLoggerCallback,
    TensorBoardLoggerConfig,
)
from tests.utils.fresh_interpreter import run_repo_python


NUM_EPOCHS = 2
STEPS_PER_EPOCH = 4
BATCH_SIZE = 8
EPOCH_ENDS = [STEPS_PER_EPOCH * (epoch + 1) for epoch in range(NUM_EPOCHS)]


class RecordingLogger:
    """A scalar logger that keeps each row it is given."""

    def __init__(self) -> None:
        """Start with no rows."""
        self.rows: list[tuple[int | None, dict[str, float]]] = []
        self.closed = 0

    def log_scalars(self, scalars: Mapping[str, float], step: int | None = None) -> None:
        """Keep one row."""
        self.rows.append((step, dict(scalars)))

    def close(self) -> None:
        """Count the calls."""
        self.closed += 1


class SteppedTrainer:
    """The least a logging callback asks of a trainer: the model and the global step."""

    def __init__(self, step: int = 0) -> None:
        """Hold a small model at ``step``."""
        self.model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
        self.step = step
        self.steps_per_epoch = STEPS_PER_EPOCH


class CountedMetric:
    """A metric value that counts how often it is read on the host."""

    def __init__(self) -> None:
        """Start unread."""
        self.reads = 0

    def __float__(self) -> float:
        """Count the read and return a value."""
        self.reads += 1
        return 0.5


def reconstruction_loss(
    model: nnx.Module, batch: dict[str, Any], _rng: jax.Array, _step: jax.Array
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Mean squared error of a linear map against its input."""
    assert isinstance(model, nnx.Linear)
    loss = jnp.mean((model(batch["data"]) - batch["data"]) ** 2)
    return loss, {"mse": loss}


def train_with(*callbacks: Any) -> None:
    """Train a linear map for two epochs of four batches, with validation."""
    trainer = Trainer(
        nnx.Linear(4, 4, rngs=nnx.Rngs(0)),
        TrainingConfig(
            name="logging",
            optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
            batch_size=BATCH_SIZE,
            num_epochs=NUM_EPOCHS,
        ),
        rng=jax.random.key(0),
        loss_fn=reconstruction_loss,
        callbacks=CallbackList(callbacks),
    )
    data = {"data": jax.random.normal(jax.random.key(0), (STEPS_PER_EPOCH * BATCH_SIZE, 4))}
    trainer.train(data, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE, val_data=data)


def event_steps(log_dir: Path) -> dict[str, list[int]]:
    """Return the steps of every scalar tag in the event files of ``log_dir``."""
    events = EventAccumulator(str(log_dir))
    events.Reload()
    return {tag: [event.step for event in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


class TestLoggerCallback:
    """What reaches the logger, and at which step."""

    def test_a_training_run_is_logged_on_the_global_step(self) -> None:
        """Batch and epoch rows share one axis, which W&B requires never to go back."""
        logger = RecordingLogger()
        train_with(LoggerCallback(logger))

        steps = [step for step, _ in logger.rows]
        assert steps == [1, 2, 3, 4, 4, 5, 6, 7, 8, 8]

    def test_an_epoch_row_holds_the_prefixed_metrics_and_the_epoch(self) -> None:
        """An epoch average is told apart from a batch value, and the epoch is recorded."""
        logger = RecordingLogger()
        train_with(LoggerCallback(logger))

        epoch_rows = [(step, row) for step, row in logger.rows if "epoch" in row]
        assert [(step, row["epoch"]) for step, row in epoch_rows] == [(4, 0), (8, 1)]
        assert all(
            {"epoch/loss", "epoch/mse", "epoch/val_loss"} <= row.keys() for _, row in epoch_rows
        )

    def test_the_step_counter_is_not_logged_as_a_metric(self) -> None:
        """The trainer's ``step`` entry is the axis of a row, not a value in it."""
        logger = RecordingLogger()
        train_with(LoggerCallback(logger))

        assert not any("step" in row or "epoch/step" in row for _, row in logger.rows)

    def test_the_prefix_is_added_to_batch_and_epoch_names(self) -> None:
        """The configured prefix goes in front of each metric name."""
        logger = RecordingLogger()
        callback = LoggerCallback(logger, LoggerCallbackConfig(prefix="run/"))
        callback.on_batch_end(SteppedTrainer(1), 1, {"loss": 0.5})
        callback.on_epoch_end(SteppedTrainer(1), 0, {"loss": 0.5})

        assert logger.rows == [(1, {"run/loss": 0.5}), (1, {"epoch/run/loss": 0.5, "epoch": 0})]

    def test_metrics_are_read_at_the_logging_interval_only(self) -> None:
        """Reading a device value waits for the device, so a skipped step reads nothing."""
        logger, metric = RecordingLogger(), CountedMetric()
        callback = LoggerCallback(logger, LoggerCallbackConfig(log_every_n_steps=10))
        for step in range(1, 21):
            callback.on_batch_end(SteppedTrainer(step), step, {"loss": metric})

        assert [step for step, _ in logger.rows] == [10, 20]
        assert metric.reads == 2

    def test_device_values_arrive_as_python_floats(self) -> None:
        """A backend gets plain numbers; text is left out."""
        logger = RecordingLogger()
        callback = LoggerCallback(logger)
        callback.on_batch_end(SteppedTrainer(1), 1, {"loss": jnp.array(0.5), "note": "text"})

        ((_, row),) = logger.rows
        assert row == {"loss": 0.5}
        assert type(row["loss"]) is float

    def test_a_metric_that_is_not_a_scalar_is_refused(self) -> None:
        """An array with several values has no single number to log."""
        callback = LoggerCallback(RecordingLogger())
        with pytest.raises(ValueError, match="per_example"):
            callback.on_batch_end(SteppedTrainer(1), 1, {"per_example": jnp.ones(3)})

    def test_nothing_is_logged_for_empty_metrics(self) -> None:
        """A batch without metrics makes no row."""
        logger = RecordingLogger()
        LoggerCallback(logger).on_batch_end(SteppedTrainer(1), 1, {})

        assert logger.rows == []

    def test_epoch_rows_can_be_turned_off(self) -> None:
        """``log_on_epoch_end=False`` leaves the batch rows only."""
        logger = RecordingLogger()
        train_with(LoggerCallback(logger, LoggerCallbackConfig(log_on_epoch_end=False)))

        assert not any("epoch" in row for _, row in logger.rows)

    def test_an_epoch_row_needs_a_trainer_with_a_step(self) -> None:
        """Without the global step there is no place on the axis for an epoch row."""
        trainer = MagicMock(spec=["model"])
        with pytest.raises(TypeError, match="step"):
            LoggerCallback(RecordingLogger()).on_epoch_end(trainer, 0, {"loss": 0.5})

    def test_the_logger_is_closed_when_training_ends(self) -> None:
        """The callback closes its logger once."""
        logger = RecordingLogger()
        train_with(LoggerCallback(logger))

        assert logger.closed == 1


class TestWandbLoggerCallback:
    """The W&B run and the rows it is sent."""

    def test_the_settings_reach_the_run(self) -> None:
        """The run starts with the callback, with the hyperparameters in its config."""
        with patch("wandb.init") as init:
            WandbLoggerCallback(
                WandbLoggerConfig(
                    project="project",
                    entity="entity",
                    name="run",
                    tags=("vae", "baseline"),
                    config={"learning_rate": 1e-3},
                    mode="disabled",
                )
            )

        settings = init.call_args.kwargs
        assert settings["project"] == "project"
        assert settings["entity"] == "entity"
        assert settings["name"] == "run"
        assert settings["tags"] == ["vae", "baseline"]
        assert settings["config"] == {"learning_rate": 1e-3}
        assert settings["mode"] == "disabled"

    def test_no_row_goes_back_to_an_earlier_step(self) -> None:
        """W&B drops a row whose step is below the last one, so epoch rows must not be."""
        with patch("wandb.init"), patch("wandb.log") as log, patch("wandb.finish") as finish:
            train_with(WandbLoggerCallback(WandbLoggerConfig(project="project")))

        steps = [call.kwargs["step"] for call in log.call_args_list]
        epoch_rows = [call.args[0] for call in log.call_args_list if "epoch" in call.args[0]]
        assert steps == sorted(steps)
        assert len(epoch_rows) == NUM_EPOCHS
        assert all("epoch/val_loss" in row for row in epoch_rows)
        finish.assert_called_once()


class TestTensorBoardLoggerCallback:
    """The event files the real writer produces."""

    def test_a_training_run_writes_its_scalars_on_the_global_step(self, tmp_path: Path) -> None:
        """Batch tags have every step and epoch tags the last step of each epoch."""
        train_with(TensorBoardLoggerCallback(TensorBoardLoggerConfig(log_dir=str(tmp_path))))

        steps = event_steps(tmp_path)
        assert steps["loss"] == list(range(1, NUM_EPOCHS * STEPS_PER_EPOCH + 1))
        assert steps["epoch/val_loss"] == EPOCH_ENDS
        assert steps["epoch"] == EPOCH_ENDS
        assert "step" not in steps

    def test_one_callback_records_two_training_runs(self, tmp_path: Path) -> None:
        """Training again after the writer was closed goes on writing."""
        callback = TensorBoardLoggerCallback(TensorBoardLoggerConfig(log_dir=str(tmp_path)))
        for step in (1, 2):
            callback.on_batch_end(SteppedTrainer(step), step, {"loss": 0.5})
            callback.on_train_end(SteppedTrainer(step))

        assert event_steps(tmp_path)["loss"] == [1, 2]

    def test_a_run_that_logs_nothing_leaves_no_file(self, tmp_path: Path) -> None:
        """The directory is made by the first row."""
        log_dir = tmp_path / "tensorboard"
        TensorBoardLoggerCallback(TensorBoardLoggerConfig(log_dir=str(log_dir))).on_train_end(
            SteppedTrainer()
        )

        assert not log_dir.exists()

    def test_the_writer_gets_its_settings(self, tmp_path: Path) -> None:
        """The queue size and the flush interval reach TensorBoard's writer."""
        with patch(
            "artifex.generative_models.training.callbacks.tensorboard.EventFileWriter"
        ) as writer:
            callback = TensorBoardLoggerCallback(
                TensorBoardLoggerConfig(log_dir=str(tmp_path), flush_secs=60, max_queue=20)
            )
            callback.on_batch_end(SteppedTrainer(1), 1, {"loss": 0.5})

        writer.assert_called_once_with(str(tmp_path), max_queue_size=20, flush_secs=60)

    def test_only_this_module_needs_tensorboard(self) -> None:
        """The callbacks package works without the extra; this module names what is missing."""
        result = run_repo_python(
            "import sys\n"
            "sys.modules['tensorboard'] = None\n"
            "import artifex.generative_models.training.callbacks\n"
            "try:\n"
            "    import artifex.generative_models.training.callbacks.tensorboard\n"
            "except ImportError as error:\n"
            "    print(error)\n"
        )

        assert result.returncode == 0, result.stderr
        assert "avitai-artifex[logging]" in result.stdout


class TestProgressBarCallback:
    """The progress bar in the terminal."""

    @pytest.fixture(autouse=True)
    def _no_terminal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Off a terminal, rich draws the bar once, when it stops."""
        for name in ("FORCE_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE"):
            monkeypatch.delenv(name, raising=False)

    def test_the_bar_shows_the_epoch_its_steps_and_the_metrics(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Each epoch keeps its own line, with its count and the latest metrics."""
        train_with(ProgressBarCallback(ProgressBarConfig(show_eta=False)))

        shown = capsys.readouterr().out
        assert "Epoch 0" in shown
        assert "Epoch 1" in shown
        assert shown.count(f"{STEPS_PER_EPOCH}/{STEPS_PER_EPOCH}") == NUM_EPOCHS
        assert shown.count("loss: ") == NUM_EPOCHS

    def test_metrics_are_read_when_the_bar_is_drawn(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A step hands its metrics over unread, so the bar never makes a step wait."""
        callback, metric, trainer = ProgressBarCallback(), CountedMetric(), SteppedTrainer()
        callback.on_train_begin(trainer)
        callback.on_epoch_begin(trainer, 0)
        for step in range(1, STEPS_PER_EPOCH + 1):
            callback.on_batch_end(trainer, step, {"loss": metric})
        assert metric.reads == 0

        callback.on_epoch_end(trainer, 0, {})
        callback.on_train_end(trainer)
        assert metric.reads > 0
        assert "loss: 0.5000" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("settings", "absent"),
        [
            ({"show_metrics": False}, "loss"),
            ({"leave": False}, "Epoch"),
            ({"disable": True}, "Epoch"),
        ],
        ids=["no-metrics", "not-left", "disabled"],
    )
    def test_the_settings_take_parts_away(
        self, settings: dict[str, bool], absent: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Each switch removes what it names."""
        train_with(ProgressBarCallback(ProgressBarConfig(**settings)))

        assert absent not in capsys.readouterr().out


@pytest.mark.parametrize(
    "build",
    [
        lambda: LoggerCallbackConfig(log_every_n_steps=0),
        lambda: WandbLoggerConfig(project="project", log_every_n_steps=0),
        lambda: TensorBoardLoggerConfig(log_every_n_steps=0),
        lambda: TensorBoardLoggerConfig(flush_secs=0),
        lambda: TensorBoardLoggerConfig(max_queue=0),
    ],
)
def test_intervals_and_sizes_must_be_positive(build: Any) -> None:
    """A zero interval is refused when the config is built, not in the first step."""
    with pytest.raises(ValueError, match="positive"):
        build()
