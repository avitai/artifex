"""SchedulerConfig frozen dataclass configuration.

Design:
- Frozen dataclass inheriting from BaseConfig
- All validation in __post_init__ using DRY utilities
- Support for all common scheduler types and their parameters
- Milestones as tuple (immutable)
"""

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType

from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import BaseConfig
from artifex.generative_models.core.configuration.validation import (
    validate_positive_float,
    validate_probability,
)


SCHEDULER_TYPES = (
    "constant",
    "cosine",
    "cyclic",
    "exponential",
    "linear",
    "multistep",
    "none",
    "one_cycle",
    "polynomial",
    "step",
)

# The field that holds the last step of each schedule that ends. A run fills it when it is unset.
SCHEDULE_HORIZON_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "linear": "total_steps",
        "polynomial": "total_steps",
        "one_cycle": "total_steps",
        "cosine": "cycle_length",
    }
)

# These start at the lowest rate and rise, so they have no separate warmup.
_RISING_SCHEDULES = ("cyclic", "one_cycle")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SchedulerConfig(BaseConfig):
    """Configuration for learning rate schedulers.

    Supports common scheduler types (cosine, linear, exponential, step, multistep, etc.)
    with their specific parameters.

    Attributes:
        scheduler_type: One of ``SCHEDULER_TYPES``.
        warmup_steps: Steps of a linear rise from zero before the schedule starts. ``cyclic``
            and ``one_cycle`` rise by themselves and refuse it.
        min_lr_ratio: Lowest learning rate, as a fraction of the base rate, in [0, 1].
        cycle_length: Last step of the cosine schedule, or the length of one cycle of the cyclic
            schedule.
        decay_rate: Factor of the exponential schedule, in (0, 1].
        decay_steps: Steps over which the exponential schedule applies ``decay_rate`` once.
        total_steps: Last step of the linear, polynomial and one-cycle schedules.
        power: Exponent of the polynomial schedule. 1 gives the linear schedule.
        step_size: Steps between two drops of the step schedule.
        gamma: Factor of each drop of the step and multistep schedules, in (0, 1].
        milestones: Steps of the run at which the multistep schedule drops.
    """

    scheduler_type: str

    # Common parameters - Optional with defaults
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0

    # Cosine and cyclic schedulers
    cycle_length: int | None = None

    # Exponential scheduler
    decay_rate: float = 0.95
    decay_steps: int = 1000

    # Linear, polynomial and one-cycle schedulers
    total_steps: int | None = None

    # Polynomial scheduler
    power: float = 1.0

    # Step scheduler
    step_size: int = 1000
    gamma: float = 0.1

    # MultiStep scheduler (use tuple for immutability)
    milestones: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate all fields.

        Validation uses DRY utilities from validation.py where possible.
        Follows fail-fast principle - raise on first error.
        """
        # Call parent validation first
        super(SchedulerConfig, self).__post_init__()

        if not self.scheduler_type:
            raise ValueError("scheduler_type is required and cannot be empty")

        # Validate scheduler_type
        self._validate_scheduler_type(self.scheduler_type)

        # Validate warmup_steps (must be non-negative)
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {self.warmup_steps}")

        # Validate min_lr_ratio (probability in [0, 1])
        validate_probability(self.min_lr_ratio, "min_lr_ratio")

        # Validate cycle_length (must be positive if set)
        if self.cycle_length is not None:
            object.__setattr__(
                self, "cycle_length", validate_positive_int(self.cycle_length, "cycle_length")
            )

        # Validate decay_rate (must be in (0, 1])
        if not (0 < self.decay_rate <= 1):
            raise ValueError(f"decay_rate must be in (0, 1], got {self.decay_rate}")

        # Validate decay_steps (must be positive)
        object.__setattr__(
            self, "decay_steps", validate_positive_int(self.decay_steps, "decay_steps")
        )

        # Validate total_steps (must be positive if set)
        if self.total_steps is not None:
            object.__setattr__(
                self, "total_steps", validate_positive_int(self.total_steps, "total_steps")
            )

        validate_positive_float(self.power, "power")

        # Validate step_size (must be positive)
        object.__setattr__(self, "step_size", validate_positive_int(self.step_size, "step_size"))

        # Validate gamma (must be in (0, 1])
        if not (0 < self.gamma <= 1):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")

        # Validate milestones (all must be positive if provided)
        if self.milestones:
            for i, milestone in enumerate(self.milestones):
                if milestone <= 0:
                    raise ValueError(f"milestones[{i}] must be positive, got {milestone}")

        self._validate_warmup()

    def _validate_scheduler_type(self, scheduler_type: str) -> None:
        """Validate scheduler type.

        Args:
            scheduler_type: Scheduler type to validate

        Raises:
            ValueError: If scheduler type is invalid
        """
        if scheduler_type not in SCHEDULER_TYPES:
            raise ValueError(
                f"Unknown scheduler_type: {scheduler_type}. Valid options: {list(SCHEDULER_TYPES)}"
            )

    def _validate_warmup(self) -> None:
        """Check that the warmup fits before the schedule.

        Raises:
            ValueError: If the schedule rises by itself, ends during the warmup or drops in it.
        """
        if self.warmup_steps == 0:
            return
        if self.scheduler_type in _RISING_SCHEDULES:
            raise ValueError(
                f"the {self.scheduler_type} schedule rises from its lowest rate by itself; "
                f"leave warmup_steps at 0, got {self.warmup_steps}"
            )
        field = SCHEDULE_HORIZON_FIELDS.get(self.scheduler_type)
        horizon = None if field is None else getattr(self, field)
        if horizon is not None and horizon <= self.warmup_steps:
            raise ValueError(
                f"{field} counts the warmup, so it must exceed warmup_steps, "
                f"got {horizon} and {self.warmup_steps}"
            )
        early = [milestone for milestone in self.milestones if milestone <= self.warmup_steps]
        if self.scheduler_type == "multistep" and early:
            raise ValueError(
                f"milestones count from the start of the run, so they must exceed warmup_steps, "
                f"got {early} and {self.warmup_steps}"
            )
