"""Evaluation metrics for tabular data generation.

All reported tabular fidelity and privacy metrics delegate directly to Calibrax:
numerical Kolmogorov-Smirnov distance, correlation preservation, and whole-record
mixed-type distance to closest record and exact-match memorization rate.
"""

from typing import Any

import jax
import jax.numpy as jnp
from calibrax.metrics.functional.divergence import kolmogorov_smirnov_distance
from calibrax.metrics.functional.generative import (
    dcr_share,
    distance_to_closest_record,
    memorization_rate,
)
from calibrax.metrics.functional.statistical import correlation_preservation

from ..base import BaseEvaluationSuite
from .base import TabularModalityConfig


def _stack_features(data: dict[str, jax.Array], features: list[str]) -> jax.Array:
    """Stack the named columns of a feature dictionary into an ``(n, d)`` matrix."""
    return jnp.stack([jnp.asarray(data[name]).reshape(-1) for name in features], axis=-1)


def _shared_features(features: list[str], *datasets: dict[str, jax.Array]) -> list[str]:
    """Return the named features present in every dataset dictionary."""
    return [name for name in features if all(name in data for data in datasets)]


def _correlation_preservation(
    real_data: dict[str, jax.Array], generated_data: dict[str, jax.Array], features: list[str]
) -> float | None:
    """Correlation preservation (Calibrax) over shared numerical features, or ``None`` below two."""
    shared = _shared_features(features, real_data, generated_data)
    if len(shared) < 2:
        return None
    return float(
        correlation_preservation(
            _stack_features(real_data, shared), _stack_features(generated_data, shared)
        )
    )


def _stack_records_with_categorical_mask(
    config: TabularModalityConfig, *datasets: dict[str, jax.Array]
) -> tuple[list[str], tuple[jax.Array, ...], jax.Array] | None:
    """Stack all shared configured features across datasets with the categorical column mask."""
    num_shared = _shared_features(list(config.numerical_features), *datasets)
    disc_shared = _shared_features(
        list(config.categorical_features)
        + list(config.ordinal_features)
        + list(config.binary_features),
        *datasets,
    )
    all_shared = num_shared + disc_shared
    if not all_shared:
        return None
    categorical = jnp.array(
        [False] * len(num_shared) + [True] * len(disc_shared),
        dtype=jnp.bool_,
    )
    return all_shared, tuple(_stack_features(data, all_shared) for data in datasets), categorical


def _draw_equal_size_rows(
    train: jax.Array,
    holdout: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Draw equal-size subsets (``min(n_train, n_holdout)``) of real splits without replacement."""
    n_sample = min(train.shape[0], holdout.shape[0])
    k_tr, k_ho = jax.random.split(key, 2)

    def _sample(mat: jax.Array, subkey: jax.Array) -> jax.Array:
        if mat.shape[0] == n_sample:
            return mat
        idx = jax.random.choice(subkey, mat.shape[0], shape=(n_sample,), replace=False)
        return mat[idx]

    return _sample(train, k_tr), _sample(holdout, k_ho)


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
        *,
        holdout_data: dict[str, jax.Array] | None = None,
        key: jax.Array | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Evaluate a batch of generated tabular data against reference data.

        Only metrics whose required configured features are present in the input
        dictionaries are included in the returned mapping. When ``holdout_data`` is
        supplied, it must contain every configured column present in both
        ``reference_data`` and ``generated_data``, and reports ``dcr_share`` via
        ``calibrax.metrics.functional.generative.dcr_share`` (Platzer & Reutterer 2021).
        When ``reference_data`` and ``holdout_data`` have unequal row counts, an explicit
        PRNG ``key`` is required to draw equal-size subsets of ``min(n_train, n_holdout)``
        rows without replacement from the real splits (keeping all generated rows), and
        Calibrax fits the training column ranges on those drawn training rows so the
        ``0.5`` calibration holds. When the splits already have equal row counts, Calibrax
        fits the column ranges on all rows of ``reference_data``.

        Args:
            generated_data: Generated tabular data mapping feature names to arrays.
            reference_data: Real training reference tabular data mapping feature names to arrays.
            holdout_data: Optional real holdout tabular data for calibrated ``dcr_share``.
            key: Optional explicit JAX PRNG key used to draw equal-size real subsets when
                ``reference_data`` and ``holdout_data`` differ in row count.
            **kwargs: Unused extra arguments accepted for ``BaseEvaluationSuite`` compatibility.

        Returns:
            Dictionary of Calibrax fidelity and privacy metrics for available features.

        Raises:
            ValueError: If ``reference_data`` is ``None``, if ``holdout_data`` is missing
                any configured column shared by ``reference_data`` and ``generated_data``,
                or if ``reference_data`` and ``holdout_data`` have unequal row counts
                without an explicit ``key``.
            TypeError: If ``generated_data``, ``reference_data``, or ``holdout_data`` is not
                a feature dictionary.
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
        if holdout_data is not None and not isinstance(holdout_data, dict):
            raise TypeError(
                "holdout_data must be a feature dict[str, jax.Array] matching "
                f"TabularModalityConfig, got {type(holdout_data).__name__}."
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

        metrics.update(
            self._compute_privacy_metrics(
                reference_data,
                generated_data,
                holdout_data=holdout_data,
                key=key,
            )
        )

        return metrics

    def _compute_privacy_metrics(
        self,
        real_data: dict[str, jax.Array],
        generated_data: dict[str, jax.Array],
        *,
        holdout_data: dict[str, jax.Array] | None = None,
        key: jax.Array | None = None,
    ) -> dict[str, float]:
        """Compute whole-record Calibrax privacy metrics (DCR, memorization, and holdout share).

        Args:
            real_data: Real training reference feature dictionary.
            generated_data: Generated feature dictionary.
            holdout_data: Optional real holdout feature dictionary for ``dcr_share``.
            key: Optional explicit JAX PRNG key for equal-size subsampling on unequal splits.

        Returns:
            Dictionary containing ``dcr_score``, ``memorization_score``, and (when
            ``holdout_data`` is provided) ``dcr_share``, or empty when no configured
            columns are present.

        Raises:
            ValueError: If ``holdout_data`` is missing any configured column shared by
                ``real_data`` and ``generated_data``, or if ``real_data`` and
                ``holdout_data`` have unequal row counts without an explicit ``key``.
        """
        stacked = _stack_records_with_categorical_mask(self.config, real_data, generated_data)
        if stacked is None:
            return {}
        all_shared, (real_matrix, generated_matrix), categorical = stacked
        privacy: dict[str, float] = {
            "dcr_score": float(
                distance_to_closest_record(real_matrix, generated_matrix, categorical=categorical)
            ),
            "memorization_score": float(
                memorization_rate(real_matrix, generated_matrix, categorical=categorical)
            ),
        }
        if holdout_data is not None:
            missing = [name for name in all_shared if name not in holdout_data]
            if missing:
                raise ValueError(
                    "holdout_data is missing configured column(s) required for dcr_share: "
                    f"{missing}"
                )
            holdout_matrix = _stack_features(holdout_data, all_shared)
            train_mat, holdout_mat = real_matrix, holdout_matrix
            if train_mat.shape[0] != holdout_mat.shape[0]:
                if key is None:
                    raise ValueError(
                        f"holdout_data has {holdout_mat.shape[0]} rows while reference_data has "
                        f"{train_mat.shape[0]} rows; pass an explicit PRNG key so equal-size "
                        "samples can be drawn for calibrated dcr_share."
                    )
                train_mat, holdout_mat = _draw_equal_size_rows(train_mat, holdout_mat, key)
            privacy["dcr_share"] = float(
                dcr_share(train_mat, holdout_mat, generated_matrix, categorical=categorical)
            )
        return privacy


def compute_tabular_metrics(
    real_data: dict[str, jax.Array],
    generated_data: dict[str, jax.Array],
    config: TabularModalityConfig,
    *,
    holdout_data: dict[str, jax.Array] | None = None,
    key: jax.Array | None = None,
) -> dict[str, float]:
    """Compute Calibrax tabular evaluation metrics.

    Args:
        real_data: Real training tabular data.
        generated_data: Generated tabular data.
        config: Tabular modality configuration.
        holdout_data: Optional real holdout tabular data for calibrated ``dcr_share``.
        key: Optional explicit JAX PRNG key for equal-size subsampling on unequal splits.

    Returns:
        Dictionary of Calibrax fidelity and privacy metrics.
    """
    evaluator = TabularEvaluationSuite(config)
    return evaluator.evaluate_batch(
        generated_data,
        real_data,
        holdout_data=holdout_data,
        key=key,
    )
