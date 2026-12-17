"""The configs built by the metric factories survive being saved and loaded."""

from collections.abc import Callable

import pytest
from flax import nnx

from artifex.benchmarks.metrics.audio import create_mcd_metric, create_spectral_metric
from artifex.benchmarks.metrics.disentanglement import (
    create_dci_metric,
    create_mig_metric,
    create_sap_metric,
)
from artifex.benchmarks.metrics.geometric import create_point_cloud_metric
from artifex.benchmarks.metrics.image import create_ssim_metric
from artifex.benchmarks.metrics.precision_recall import create_precision_recall_metric
from artifex.benchmarks.metrics.text import (
    create_bleu_metric,
    create_diversity_metric,
    create_rouge_metric,
)
from artifex.generative_models.core.configuration import EvaluationConfig
from artifex.generative_models.core.protocols.metrics import MetricBase


@pytest.mark.parametrize(
    "create_metric",
    [
        create_bleu_metric,
        create_dci_metric,
        create_diversity_metric,
        create_mcd_metric,
        create_mig_metric,
        create_point_cloud_metric,
        create_precision_recall_metric,
        create_rouge_metric,
        create_sap_metric,
        create_spectral_metric,
        create_ssim_metric,
    ],
)
def test_metric_config_survives_a_round_trip(create_metric: Callable[..., MetricBase]) -> None:
    """Loading the saved config gives back an equal config."""
    config = create_metric(rngs=nnx.Rngs(0)).config

    assert EvaluationConfig.from_dict(config.to_dict()) == config
