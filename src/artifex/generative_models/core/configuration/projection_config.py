"""Configs for projecting a sampler's clean-signal estimate onto a feasible set.

An iterative sampler estimates the clean signal ``x0`` at every step. A projection maps that
estimate before the step uses it. Two projections are provided, each a frozen config tagged by
``projection_type``:

- :class:`StaticThresholdConfig` clips ``x0`` to ``[min_value, max_value]``. Pixel models
  trained on data scaled to ``[-1, 1]`` use that interval (Ho et al., NeurIPS 2020).
- :class:`DynamicThresholdConfig` is the dynamic thresholding of Saharia et al. (NeurIPS 2022):
  per sample, ``s`` is the ``percentile``-th percentile of ``|x0|``, raised to at least 1, and
  ``x0`` becomes ``clip(x0, -s, s) / s``. The diffusers DDIM scheduler defaults to 99.5,
  google-research/hackable_diffusion to 95.

Neither has default values: the interval and the percentile belong to the data. A model whose
config leaves its projection at ``None`` uses the estimate as predicted. The function that
applies a projection is :func:`artifex.generative_models.core.sampling.project_clean_estimate`.
"""

import dataclasses
import math
from typing import Any, get_args, Literal

from artifex.generative_models.core.configuration.base_dataclass import (
    ConfigDocument,
    load_by_tag,
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class StaticThresholdConfig(ConfigDocument):
    """Clip the clean-signal estimate to ``[min_value, max_value]``.

    Attributes:
        min_value: Lower bound of the interval.
        max_value: Upper bound of the interval, at least ``min_value``.
    """

    projection_type: Literal["static_threshold"] = dataclasses.field(
        default="static_threshold", init=False
    )
    min_value: float
    max_value: float

    def __post_init__(self) -> None:
        """Validate the interval.

        Raises:
            ValueError: If a bound is not finite or ``min_value`` exceeds ``max_value``.
        """
        super(StaticThresholdConfig, self).__post_init__()
        if not (math.isfinite(self.min_value) and math.isfinite(self.max_value)):
            raise ValueError(
                f"min_value and max_value must be finite, got {self.min_value}, {self.max_value}"
            )
        if self.min_value > self.max_value:
            raise ValueError(
                f"min_value must not exceed max_value, got {self.min_value} > {self.max_value}"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DynamicThresholdConfig(ConfigDocument):
    """Dynamic thresholding of the clean-signal estimate (Saharia et al., NeurIPS 2022).

    Attributes:
        percentile: Percentile of ``|x0|`` per sample, in ``[0, 100]``, that sets the threshold.
    """

    projection_type: Literal["dynamic_threshold"] = dataclasses.field(
        default="dynamic_threshold", init=False
    )
    percentile: float

    def __post_init__(self) -> None:
        """Validate the percentile.

        Raises:
            ValueError: If ``percentile`` lies outside ``[0, 100]``.
        """
        super(DynamicThresholdConfig, self).__post_init__()
        if not 0.0 <= self.percentile <= 100.0:
            raise ValueError(f"percentile must lie in [0, 100], got {self.percentile}")


CleanEstimateProjection = StaticThresholdConfig | DynamicThresholdConfig


def load_clean_estimate_projection(config_dict: dict[str, Any]) -> CleanEstimateProjection:
    """Load a saved projection as the class its ``projection_type`` names.

    Args:
        config_dict: The saved projection, including its ``projection_type``.

    Returns:
        The projection config.
    """
    return load_by_tag(config_dict, "projection_type", get_args(CleanEstimateProjection))
