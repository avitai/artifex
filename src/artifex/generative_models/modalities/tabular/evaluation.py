"""Evaluation metrics for tabular data generation.

All reported tabular fidelity and privacy metrics delegate directly to Calibrax:
numerical Kolmogorov-Smirnov distance, correlation preservation, distance to
closest record, and discrete exact-match memorization rate.
"""

from typing import Any

import jax
import jax.numpy as jnp
from calibrax.metrics.functional.divergence import kolmogorov_smirnov_distance
from calibrax.metrics.functional.generative import distance_to_closest_record, memorization_rate
from calibrax.metrics.functional.statistical import correlation_preservation

from ..base import BaseEvaluationSuite
from .base import TabularModalityConfig


def _stack_features(data: dict[str, jax.Array], features: list[str]) -> jax.Array:
    """Stack the named columns of a feature dictionary into an ``(n, d)`` matrix."""
    return jnp.stack([jnp.asarray(data[name]).reshape(-1) for name in features], axis=-1)


def _shared_features(
    real_data: dict[str, jax.Array], generated_data: dict[str, jax.Array], features: list[str]
) -> list[str]:
    """Return the named features present in both dictionaries."""
    return [name for name in features if name in real_data and name in generated_data]


def _correlation_preservation(
    real_data: dict[str, jax.Array], generated_data: dict[str, jax.Array], features: list[str]
) -> float:
    """Correlation preservation (Calibrax) over the shared numerical features, 1.0 below two."""
    shared = _shared_features(real_data, generated_data, features)
    if len(shared) < 2:
        return 1.0
    return float(
        correlation_preservation(
            _stack_features(real_data, shared), _stack_features(generated_data, shared)
        )
    )


def _distance_to_closest_record(
    real_data: dict[str, jax.Array], generated_data: dict[str, jax.Array], features: list[str]
) -> float:
    """Distance to closest record (Calibrax) over the shared numerical features."""
    shared = _shared_features(real_data, generated_data, features)
    if not shared:
        return 1.0
    return float(
        distance_to_closest_record(
            _stack_features(real_data, shared), _stack_features(generated_data, shared)
        )
    )


def _memorization_rate(
    real_data: dict[str, jax.Array], generated_data: dict[str, jax.Array], features: list[str]
) -> float:
    """Exact-match rate (Calibrax) over the shared discrete features, 0.0 without any."""
    shared = _shared_features(real_data, generated_data, features)
    if not shared:
        return 0.0
    return float(
        memorization_rate(
            _stack_features(real_data, shared), _stack_features(generated_data, shared)
        )
    )


class TabularEvaluationSuite(BaseEvaluationSuite):
    """Evaluation suite for tabular data generation backed by Calibrax metrics."""

    def __init__(self, config: TabularModalityConfig) -> None:
        """Initialize tabular evaluation suite.

        Args:
            config: Tabular modality configuration.
        """
        super().__init__(config)
        self.config: TabularModalityConfig = config

    def evaluate_batch(
        self,
        generated_data: jax.Array | dict[str, jax.Array],
        reference_data: jax.Array | dict[str, jax.Array] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Evaluate a batch of generated tabular data against reference data.

        Args:
            generated_data: Generated tabular data as a feature dictionary or array.
            reference_data: Real reference tabular data for comparison (required).
            **kwargs: Unused extra arguments accepted for ``BaseEvaluationSuite`` compatibility.

        Returns:
            Dictionary of Calibrax fidelity and privacy metrics.

        Raises:
            ValueError: If ``reference_data`` is ``None``.
        """
        del kwargs
        if reference_data is None:
            raise ValueError(
                "reference_data is required to evaluate tabular generation metrics; "
                "reference-free fidelity is undefined."
            )

        gen_dict = (
            generated_data if isinstance(generated_data, dict) else {"feature": generated_data}
        )
        real_dict = (
            reference_data if isinstance(reference_data, dict) else {"feature": reference_data}
        )

        metrics: dict[str, float] = {}

        for feature_name in self.config.numerical_features:
            if feature_name in real_dict and feature_name in gen_dict:
                ks_stat = kolmogorov_smirnov_distance(
                    real_dict[feature_name], gen_dict[feature_name]
                )
                metrics[f"ks_distance_{feature_name}"] = float(ks_stat)

        metrics["correlation_preservation"] = _correlation_preservation(
            real_dict,
            gen_dict,
            list(self.config.numerical_features),
        )
        metrics.update(self._compute_privacy_metrics(real_dict, gen_dict))

        return metrics

    def _compute_privacy_metrics(
        self,
        real_data: dict[str, jax.Array],
        generated_data: dict[str, jax.Array],
    ) -> dict[str, float]:
        """Compute Calibrax privacy metrics (DCR and exact-match memorization rate).

        Args:
            real_data: Real reference feature dictionary.
            generated_data: Generated feature dictionary.

        Returns:
            Dictionary with ``dcr_score`` and ``memorization_score``.
        """
        return {
            "dcr_score": _distance_to_closest_record(
                real_data,
                generated_data,
                list(self.config.numerical_features),
            ),
            "memorization_score": _memorization_rate(
                real_data,
                generated_data,
                list(self.config.categorical_features)
                + list(self.config.ordinal_features)
                + list(self.config.binary_features),
            ),
        }


def compute_tabular_metrics(
    real_data: dict[str, jax.Array],
    generated_data: dict[str, jax.Array],
    config: TabularModalityConfig,
) -> dict[str, float]:
    """Compute Calibrax tabular evaluation metrics.

    Args:
        real_data: Real tabular data.
        generated_data: Generated tabular data.
        config: Tabular modality configuration.

    Returns:
        Dictionary of Calibrax fidelity and privacy metrics.
    """
    evaluator = TabularEvaluationSuite(config)
    return evaluator.evaluate_batch(generated_data, real_data)
