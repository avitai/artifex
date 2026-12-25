"""Evaluation configuration using frozen dataclasses.

This module provides the typed runtime configuration for evaluation and
metrics.
"""

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import BaseConfig


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationConfig(BaseConfig):
    """Configuration for evaluation and metrics.

    This dataclass provides a type-safe, immutable configuration for
    evaluation settings in generative models.

    Attributes:
        metrics: Tuple of metrics to compute (e.g., "fid", "inception_score")
        metric_params: The settings of each metric, keyed by the metric's name
        eval_batch_size: Batch size for evaluation
        num_eval_samples: Number of samples to evaluate (None = all)
        save_predictions: Whether to save model predictions
        save_metrics: Whether to save computed metrics
        output_dir: Directory for evaluation outputs
    """

    metrics: tuple[str, ...]

    # Metric configuration
    metric_params: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)

    # Evaluation settings
    eval_batch_size: int = 32
    num_eval_samples: int | None = None

    # Output settings
    save_predictions: bool = False
    save_metrics: bool = True
    output_dir: Path = Path("./evaluation")

    def __post_init__(self) -> None:
        """Validate configuration after initialization.

        Raises:
            ValueError: If any validation fails
            TypeError: If a setting is given outside its metric
        """
        super(EvaluationConfig, self).__post_init__()

        if not self.metrics:
            raise ValueError("metrics cannot be empty")

        # A setting outside its metric would be ignored
        for metric, params in self.metric_params.items():
            if not isinstance(params, Mapping):
                raise TypeError(
                    f"metric_params maps each metric to its settings, got {metric!r}: {params!r}"
                )

        # Validate eval_batch_size
        object.__setattr__(
            self, "eval_batch_size", validate_positive_int(self.eval_batch_size, "eval_batch_size")
        )

        # Validate num_eval_samples if provided
        if self.num_eval_samples is not None:
            object.__setattr__(
                self,
                "num_eval_samples",
                validate_positive_int(self.num_eval_samples, "num_eval_samples"),
            )

        # Convert output_dir to Path if it's a string (for direct instantiation)
        if isinstance(self.output_dir, str):
            object.__setattr__(self, "output_dir", Path(self.output_dir))
