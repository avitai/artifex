"""Evaluation metrics for tabular data generation.

All reported tabular fidelity and privacy metrics delegate directly to Calibrax:
numerical Kolmogorov-Smirnov distance, correlation preservation, and whole-record
mixed-type distance to closest record and exact-match memorization rate.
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
) -> float | None:
    """Correlation preservation (Calibrax) over shared numerical features, or ``None`` below two."""
    shared = _shared_features(real_data, generated_data, features)
    if len(shared) < 2:
        return None
    return float(
        correlation_preservation(
            _stack_features(real_data, shared), _stack_features(generated_data, shared)
        )
    )


def _stack_record_with_categorical_mask(
    real_data: dict[str, jax.Array],
    generated_data: dict[str, jax.Array],
    config: TabularModalityConfig,
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Stack all shared configured features with the boolean categorical column mask."""
    num_shared = _shared_features(real_data, generated_data, list(config.numerical_features))
    disc_shared = _shared_features(
        real_data,
        generated_data,
        list(config.categorical_features)
        + list(config.ordinal_features)
        + list(config.binary_features),
    )
    all_shared = num_shared + disc_shared
    if not all_shared:
        return None
    categorical = jnp.array(
        [False] * len(num_shared) + [True] * len(disc_shared),
        dtype=jnp.bool_,
    )
    return (
        _stack_features(real_data, all_shared),
        _stack_features(generated_data, all_shared),
        categorical,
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
        generated_data: dict[str, jax.Array],
        reference_data: dict[str, jax.Array] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Evaluate a batch of generated tabular data against reference data.

        Only metrics whose required configured features are present in both
        dictionaries are included in the returned mapping.

        Args:
            generated_data: Generated tabular data mapping feature names to arrays.
            reference_data: Real reference tabular data mapping feature names to arrays.
            **kwargs: Unused extra arguments accepted for ``BaseEvaluationSuite`` compatibility.

        Returns:
            Dictionary of Calibrax fidelity and privacy metrics for available features.

        Raises:
            ValueError: If ``reference_data`` is ``None``.
            TypeError: If ``generated_data`` or ``reference_data`` is not a feature dictionary.
        """
        del kwargs
        if reference_data is None:
            raise ValueError(
                "reference_data is required to evaluate tabular generation metrics; "
                "reference-free fidelity is undefined."
            )
        if not isinstance(generated_data, dict):
            raise TypeError(
                "generated_data must be a feature dict[str, jax.Array] matching "
                f"TabularModalityConfig, got {type(generated_data).__name__}."
            )
        if not isinstance(reference_data, dict):
            raise TypeError(
                "reference_data must be a feature dict[str, jax.Array] matching "
                f"TabularModalityConfig, got {type(reference_data).__name__}."
            )

        metrics: dict[str, float] = {}

        for feature_name in self.config.numerical_features:
            if feature_name in reference_data and feature_name in generated_data:
                ks_stat = kolmogorov_smirnov_distance(
                    reference_data[feature_name], generated_data[feature_name]
                )
                metrics[f"ks_distance_{feature_name}"] = float(ks_stat)

        corr = _correlation_preservation(
            reference_data,
            generated_data,
            list(self.config.numerical_features),
        )
        if corr is not None:
            metrics["correlation_preservation"] = corr

        metrics.update(self._compute_privacy_metrics(reference_data, generated_data))

        return metrics

    def _compute_privacy_metrics(
        self,
        real_data: dict[str, jax.Array],
        generated_data: dict[str, jax.Array],
    ) -> dict[str, float]:
        """Compute whole-record Calibrax privacy metrics (DCR and exact-match memorization rate).

        Args:
            real_data: Real reference feature dictionary.
            generated_data: Generated feature dictionary.

        Returns:
            Dictionary containing ``dcr_score`` and ``memorization_score`` over all shared
            configured columns (with discrete columns masked as categorical), or empty when
            no configured columns are present.
        """
        record = _stack_record_with_categorical_mask(real_data, generated_data, self.config)
        if record is None:
            return {}
        real_matrix, generated_matrix, categorical = record
        return {
            "dcr_score": float(
                distance_to_closest_record(real_matrix, generated_matrix, categorical=categorical)
            ),
            "memorization_score": float(
                memorization_rate(real_matrix, generated_matrix, categorical=categorical)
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
