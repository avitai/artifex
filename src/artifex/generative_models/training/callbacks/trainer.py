"""What artifex's callbacks ask of the trainer beyond the shared callback protocol."""

from __future__ import annotations

from typing import Protocol

from substrax.callbacks import TrainerLike


class SteppedTrainer(TrainerLike, Protocol):
    """A trainer that counts its updates: the model and the global step."""

    @property
    def step(self) -> int:
        """The number of updates so far, over every epoch and resumed run."""
        ...


def global_step(trainer: TrainerLike) -> int:
    """Return the global step of ``trainer``.

    The epoch hooks of the shared protocol pass the epoch and not the step, so a callback that
    saves or records something at the end of an epoch reads the step from the trainer.

    Args:
        trainer: The trainer that fired the hook.

    Returns:
        The number of updates the trainer has made.

    Raises:
        TypeError: If the trainer has no integer ``step`` (:class:`SteppedTrainer`).
    """
    step = getattr(trainer, "step", None)
    if not isinstance(step, int):
        raise TypeError(
            f"{type(trainer).__name__} has no integer `step`; a callback that acts at the end "
            "of an epoch needs the global training step."
        )
    return step
