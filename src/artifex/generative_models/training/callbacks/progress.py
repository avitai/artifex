"""A progress bar in the terminal for a training run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Column
from rich.text import Text
from substrax.callbacks import BaseCallback, TrainerLike

from artifex.generative_models.training.callbacks.logging import host_scalars, STEP_METRIC


# More than three metrics do not fit beside the bar in a terminal of the usual width.
MAX_SHOWN_METRICS = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class ProgressBarConfig:
    """What the progress bar shows.

    Attributes:
        show_eta: Whether to show the estimated time left.
        show_metrics: Whether to show the latest metrics, up to three.
        leave: Whether an epoch's bar stays on the screen when the epoch ends.
        disable: Whether to show nothing at all.
    """

    show_eta: bool = True
    show_metrics: bool = True
    leave: bool = True
    disable: bool = False


class MetricsColumn(ProgressColumn):
    """The latest metrics of a task, read from the device when the bar is drawn.

    Rich draws the bar from its own thread, so the callback reads nothing in a training step.
    """

    def __init__(self) -> None:
        """Initialize a column that stays on one line."""
        super().__init__(table_column=Column(no_wrap=True))

    def render(self, task: Task) -> Text:
        """Format the metrics.

        Args:
            task: The task, with the metrics in its ``metrics`` field.

        Returns:
            The metrics in one line of text.
        """
        scalars = host_scalars(task.fields["metrics"])
        return Text(" | ".join(f"{name}: {value:.4f}" for name, value in scalars.items()))


class ProgressBarCallback(BaseCallback):
    """Show a progress bar for each epoch in the terminal.

    Example:
        ```python
        callback = ProgressBarCallback(ProgressBarConfig(show_eta=False))
        trainer = Trainer(model, config, loss_fn=loss_fn, callbacks=CallbackList([callback]))
        ```
    """

    __slots__ = ("config", "_progress", "_task")

    def __init__(self, config: ProgressBarConfig | None = None) -> None:
        """Initialize the callback.

        Args:
            config: What to show.
        """
        self.config = config or ProgressBarConfig()
        self._progress: Progress | None = None
        self._task: TaskID | None = None

    def on_train_begin(self, _trainer: TrainerLike) -> None:
        """Start drawing.

        Args:
            _trainer: The trainer instance (unused).
        """
        columns: list[ProgressColumn] = [
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
        ]
        if self.config.show_eta:
            columns.append(TimeRemainingColumn())
        if self.config.show_metrics:
            columns.append(MetricsColumn())
        self._progress = Progress(*columns, disable=self.config.disable)
        self._progress.start()

    def on_epoch_begin(self, trainer: TrainerLike, epoch: int) -> None:
        """Add a bar for the epoch.

        Args:
            trainer: The trainer. Without ``steps_per_epoch`` the bar has no total.
            epoch: The epoch number.
        """
        if self._progress is not None:
            self._task = self._progress.add_task(
                f"Epoch {epoch}", total=getattr(trainer, "steps_per_epoch", None), metrics={}
            )

    def on_batch_end(self, _trainer: TrainerLike, _step: int, logs: dict[str, Any]) -> None:
        """Advance the bar and hand it the metrics of the step, unread.

        Args:
            _trainer: The trainer instance (unused).
            _step: The global step (unused).
            logs: The metrics of the step.
        """
        if self._progress is not None and self._task is not None:
            self._progress.update(self._task, advance=1, metrics=_shown_metrics(logs))

    def on_epoch_end(self, _trainer: TrainerLike, _epoch: int, _logs: dict[str, Any]) -> None:
        """Finish the epoch's bar.

        Args:
            _trainer: The trainer instance (unused).
            _epoch: The epoch number (unused).
            _logs: The metrics of the epoch (unused).
        """
        if self._progress is None or self._task is None:
            return
        if self.config.leave:
            self._progress.stop_task(self._task)
        else:
            self._progress.remove_task(self._task)
        self._task = None

    def on_train_end(self, _trainer: TrainerLike) -> None:
        """Stop drawing.

        Args:
            _trainer: The trainer instance (unused).
        """
        if self._progress is not None:
            self._progress.stop()
            self._progress = None


def _shown_metrics(logs: Mapping[str, Any]) -> dict[str, Any]:
    """Choose the metrics that are shown, by shape and so without reading them.

    An error while drawing would stop rich's thread, so what can not be shown is left out here.

    Args:
        logs: The metrics of a step.

    Returns:
        The first scalar metrics, as they are.
    """
    shown = [
        (name, value)
        for name, value in logs.items()
        if name != STEP_METRIC
        and value is not None
        and not isinstance(value, str)
        and np.size(value) == 1
    ]
    return dict(shown[:MAX_SHOWN_METRICS])
