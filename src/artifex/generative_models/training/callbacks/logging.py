"""Callbacks that record a training run's metrics in a logger.

Everything is recorded on one axis, the trainer's global step: a batch at its own step, and an
epoch at the step it ended on, with the epoch's number as a value. Weights & Biases drops a row
whose step is below the last one, so an epoch number can not be used as a step next to batches.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import jax
import numpy as np
from substrax.callbacks import BaseCallback, TrainerLike
from substrax.tracking import WandbLogger
from substrax.validation import validate_positive_int

from artifex.generative_models.training.callbacks.trainer import global_step


# The trainer reports its step among the metrics. It is the axis of a row, not a value in it.
STEP_METRIC = "step"


class ScalarLogger(Protocol):
    """What a logging callback asks of its logger; every ``substrax.tracking`` logger has it."""

    def log_scalars(self, scalars: Mapping[str, float], step: int | None = None) -> None:
        """Record several scalars at one step."""
        ...

    def close(self) -> None:
        """Write out what is pending and release the logger's resources."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class LoggerCallbackConfig:
    """When a logging callback records metrics, and under which names.

    Attributes:
        log_every_n_steps: Record the metrics of every N-th training step. The metrics of the
            other steps are not read from the device.
        log_on_epoch_end: Whether to record the metrics of each epoch.
        prefix: Text put in front of each metric name.
    """

    log_every_n_steps: int = 1
    log_on_epoch_end: bool = True
    prefix: str = ""

    def __post_init__(self) -> None:
        """Validate the interval.

        ``validate_positive_int`` raises ``ValueError`` for an interval below one.
        """
        object.__setattr__(
            self,
            "log_every_n_steps",
            validate_positive_int(self.log_every_n_steps, "log_every_n_steps"),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class WandbLoggerConfig(LoggerCallbackConfig):
    """Settings of the Weights & Biases callback and of the run it starts.

    Attributes:
        project: W&B project name.
        entity: W&B user or team.
        name: Run name; the project name when left out.
        tags: Tags for the run.
        notes: Notes about the run.
        config: Hyperparameters to record on the run.
        mode: W&B mode: "online", "offline" or "disabled".
        resume: W&B's run-resumption policy, or ``True`` to resume from the environment.
        log_dir: Local directory for W&B's files.
    """

    project: str
    entity: str | None = None
    name: str | None = None
    tags: tuple[str, ...] = ()
    notes: str | None = None
    config: Mapping[str, Any] = field(default_factory=dict)
    mode: Literal["online", "offline", "disabled"] = "online"
    resume: Literal["allow", "never", "must", "auto"] | bool | None = None
    log_dir: str | None = None


def host_scalars(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Read metrics from the device, in one transfer, as Python floats.

    Args:
        metrics: Scalar metrics by name. Text and missing values are left out, and so is the
            trainer's step counter.

    Returns:
        The metrics as floats.

    Raises:
        ValueError: If a metric has more than one value.
    """
    values = {
        name: value
        for name, value in metrics.items()
        if name != STEP_METRIC and value is not None and not isinstance(value, str)
    }
    scalars = {}
    for name, value in jax.device_get(values).items():
        if np.size(value) != 1:
            raise ValueError(
                f"metric {name!r} has shape {np.shape(value)}; a logger records scalars, so "
                "reduce it in the loss function."
            )
        scalars[name] = float(np.asarray(value).item())
    return scalars


class LoggerCallback(BaseCallback):
    """Record training metrics in any logger with ``log_scalars`` and ``close``.

    Example:
        ```python
        callback = LoggerCallback(ConsoleLogger("training"))
        trainer = Trainer(model, config, loss_fn=loss_fn, callbacks=CallbackList([callback]))
        ```
    """

    __slots__ = ("logger", "config")

    def __init__(self, logger: ScalarLogger, config: LoggerCallbackConfig | None = None) -> None:
        """Initialize the callback.

        Args:
            logger: The logger that records the metrics. It is closed when training ends.
            config: When to record and under which names.
        """
        self.logger = logger
        self.config = config or LoggerCallbackConfig()

    def on_batch_end(self, _trainer: TrainerLike, step: int, logs: dict[str, Any]) -> None:
        """Record the metrics of a training step, at the configured interval.

        Args:
            _trainer: The trainer instance (unused).
            step: The global step.
            logs: The metrics of the step.
        """
        if step % self.config.log_every_n_steps:
            return
        scalars = {
            f"{self.config.prefix}{name}": value for name, value in host_scalars(logs).items()
        }
        if scalars:
            self.logger.log_scalars(scalars, step=step)

    def on_epoch_end(self, trainer: TrainerLike, epoch: int, logs: dict[str, Any]) -> None:
        """Record an epoch's metrics, under ``epoch/``, and its number.

        Args:
            trainer: The trainer, which has the global step the epoch ended on.
            epoch: The epoch number.
            logs: The metrics of the epoch.
        """
        if not self.config.log_on_epoch_end:
            return
        scalars = {
            f"epoch/{self.config.prefix}{name}": value for name, value in host_scalars(logs).items()
        }
        self.logger.log_scalars({**scalars, "epoch": epoch}, step=global_step(trainer))

    def on_train_end(self, _trainer: TrainerLike) -> None:
        """Close the logger.

        Args:
            _trainer: The trainer instance (unused).
        """
        self.logger.close()


class WandbLoggerCallback(LoggerCallback):
    """Record training metrics in a Weights & Biases run.

    The run starts when the callback is built and ends when training does. Needs the
    ``logging`` extra.

    Example:
        ```python
        callback = WandbLoggerCallback(
            WandbLoggerConfig(project="my-project", config={"learning_rate": 1e-3})
        )
        trainer = Trainer(model, config, loss_fn=loss_fn, callbacks=CallbackList([callback]))
        ```
    """

    __slots__ = ()

    def __init__(self, config: WandbLoggerConfig) -> None:
        """Start the run.

        Args:
            config: Settings of the run and of what is recorded.
        """
        super().__init__(
            WandbLogger(
                name=config.name or config.project,
                project=config.project,
                entity=config.entity,
                config=config.config,
                log_dir=config.log_dir,
                tags=config.tags,
                notes=config.notes,
                mode=config.mode,
                resume=config.resume,
            ),
            config,
        )
