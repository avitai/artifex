"""TrainingConfig frozen dataclass configuration.

Design:
- Frozen dataclass inheriting from BaseConfig
- All validation in __post_init__ using DRY utilities
- Nested OptimizerConfig and optional SchedulerConfig
- checkpoint_dir is a Path, or None for the trainer's run-directory default
"""

import dataclasses
from pathlib import Path

from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import BaseConfig
from artifex.generative_models.core.configuration.optimizer_config import OptimizerConfig
from artifex.generative_models.core.configuration.scheduler_config import SchedulerConfig


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TrainingConfig(BaseConfig):
    """Configuration for training.

    This config contains all training-related settings including optimizer,
    scheduler, batch size, epochs and checkpointing.

    Attributes:
        optimizer: Optimizer configuration (required, OptimizerConfig)
        scheduler: Learning rate scheduler configuration (optional, SchedulerConfig)
        batch_size: Batch size for training (must be positive)
        num_epochs: Number of training epochs (must be positive)
        checkpoint_dir: Directory for saving checkpoints; None means ``checkpoints`` under
            the trainer's ``workdir`` when it has one, and no checkpointing otherwise
        save_frequency: Save checkpoint every N steps (must be positive)
        max_checkpoints: Maximum number of checkpoints the store keeps (must be positive)
    """

    optimizer: OptimizerConfig

    # Optional nested config
    scheduler: SchedulerConfig | None = None

    # Basic training parameters
    batch_size: int = 32
    num_epochs: int = 100

    # Checkpointing
    checkpoint_dir: Path | None = None
    save_frequency: int = 1000
    max_checkpoints: int = 5

    def __post_init__(self) -> None:
        """Validate all fields.

        Validation uses DRY utilities from validation.py where possible.
        Follows fail-fast principle - raise on first error.
        """
        # Call parent validation first
        super(TrainingConfig, self).__post_init__()

        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError(
                f"optimizer must be OptimizerConfig, got {type(self.optimizer).__name__}"
            )

        # Validate batch_size (must be positive)
        object.__setattr__(self, "batch_size", validate_positive_int(self.batch_size, "batch_size"))

        # Validate num_epochs (must be positive)
        object.__setattr__(self, "num_epochs", validate_positive_int(self.num_epochs, "num_epochs"))

        # Validate save_frequency (must be positive)
        object.__setattr__(
            self, "save_frequency", validate_positive_int(self.save_frequency, "save_frequency")
        )

        # Validate max_checkpoints (must be positive)
        object.__setattr__(
            self, "max_checkpoints", validate_positive_int(self.max_checkpoints, "max_checkpoints")
        )
