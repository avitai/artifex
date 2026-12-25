"""Record a training run's metrics in TensorBoard event files.

TensorBoard is in the ``logging`` extra, so this module is imported on its own and is not part
of what ``artifex.generative_models.training.callbacks`` exports. The files are written with
TensorBoard's own writer, which needs neither TensorFlow nor PyTorch.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from substrax.validation import validate_positive_int

from artifex.generative_models.training.callbacks.logging import (
    LoggerCallback,
    LoggerCallbackConfig,
)
from artifex.utils.extras import missing_extra


try:
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
except ImportError as error:
    raise missing_extra("tensorboard", "logging") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorBoardLoggerConfig(LoggerCallbackConfig):
    """Settings of the TensorBoard callback and of its event files.

    Attributes:
        log_dir: Directory of the event files.
        flush_secs: The longest time, in seconds, a value waits before it is written to disk.
        max_queue: The number of values that may wait before they are written to disk.
    """

    log_dir: str = "logs/tensorboard"
    flush_secs: int = 120
    max_queue: int = 10

    def __post_init__(self) -> None:
        """Validate the interval and the writer's settings.

        ``validate_positive_int`` raises ``ValueError`` for a setting below one.
        """
        super(TensorBoardLoggerConfig, self).__post_init__()
        object.__setattr__(self, "flush_secs", validate_positive_int(self.flush_secs, "flush_secs"))
        object.__setattr__(self, "max_queue", validate_positive_int(self.max_queue, "max_queue"))


class TensorBoardScalars:
    """Scalars in TensorBoard event files. The first scalar opens the file."""

    def __init__(self, config: TensorBoardLoggerConfig) -> None:
        """Initialize without opening a file.

        Args:
            config: Where to write, and how often.
        """
        self._config = config
        self._writer: EventFileWriter | None = None

    def log_scalars(self, scalars: Mapping[str, float], step: int | None = None) -> None:
        """Write several scalars at one step.

        Args:
            scalars: The values by tag.
            step: The step they belong to.
        """
        if self._writer is None:
            self._writer = EventFileWriter(
                self._config.log_dir,
                max_queue_size=self._config.max_queue,
                flush_secs=self._config.flush_secs,
            )
        # Any: protobuf makes the fields of a message when it is imported, so they have no types.
        event: Any = Event()
        event.wall_time = time.time()
        event.step = step
        for tag, value in scalars.items():
            event.summary.value.add(tag=tag, simple_value=value)
        self._writer.add_event(event)

    def close(self) -> None:
        """Write out what is pending and close the file. A later scalar opens another one."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class TensorBoardLoggerCallback(LoggerCallback):
    """Record training metrics in TensorBoard event files.

    View them with ``tensorboard --logdir <log_dir>``.

    Example:
        ```python
        callback = TensorBoardLoggerCallback(TensorBoardLoggerConfig(log_dir="logs/run-1"))
        trainer = Trainer(model, config, loss_fn=loss_fn, callbacks=CallbackList([callback]))
        ```
    """

    __slots__ = ()

    def __init__(self, config: TensorBoardLoggerConfig | None = None) -> None:
        """Initialize the callback.

        Args:
            config: Settings of the event files and of what is recorded.
        """
        config = config or TensorBoardLoggerConfig()
        super().__init__(TensorBoardScalars(config), config)
