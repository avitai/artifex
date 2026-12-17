"""Core benchmark metric initialization utilities.

The shared ``MetricBase`` stays config-agnostic. Benchmark metrics adapt
``EvaluationConfig`` through the internal helper in this module.
"""

from __future__ import annotations

from typing import Any

import flax.nnx as nnx

from artifex.generative_models.core.configuration import EvaluationConfig
from artifex.generative_models.core.protocols.metrics import MetricBase


def _require_evaluation_config(config: EvaluationConfig) -> EvaluationConfig:
    if not isinstance(config, EvaluationConfig):
        raise TypeError(f"config must be an EvaluationConfig, got {type(config).__name__}")
    return config


def _init_metric_from_config(
    metric: MetricBase,
    *,
    config: EvaluationConfig,
    rngs: nnx.Rngs,
    metric_key: str | None,
    modality: str,
    higher_is_better: bool,
    name: str | None = None,
) -> dict[str, Any]:
    config = _require_evaluation_config(config)
    scoped_params = {} if metric_key is None else dict(config.metric_params.get(metric_key, {}))

    MetricBase.__init__(
        metric,
        name=config.name if name is None else name,
        batch_size=config.eval_batch_size,
        rngs=rngs,
        modality=scoped_params.get("modality", modality),
        higher_is_better=scoped_params.get("higher_is_better", higher_is_better),
    )
    metric.config = config
    metric.eval_batch_size = config.eval_batch_size
    return scoped_params


__all__ = ["MetricBase"]
