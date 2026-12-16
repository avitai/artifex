"""Benchmarks for generative models.

This package provides benchmark systems for evaluating generative models
across different modalities and tasks.
"""

import flax.nnx as nnx

from artifex.benchmarks.core import (
    Benchmark,
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkRunner,
    BenchmarkSuite,
    PerformanceTracker,
)
from artifex.benchmarks.model_adapters import (
    adapt_model,
    NNXGenerativeModelAdapter,
    register_adapter,
)
from artifex.benchmarks.registry import register_benchmark
from artifex.benchmarks.suites.geometric_suite import (
    GeometricBenchmarkSuite,
    PointCloudGenerationBenchmark,
)
from artifex.benchmarks.suites.multi_beta_vae_suite import (
    MultiBetaVAEBenchmark,
    MultiBetaVAEBenchmarkSuite,
)
from artifex.generative_models.core.protocols.evaluation import (
    BatchableDatasetProtocol,
    BenchmarkModelProtocol,
    DatasetProtocol,
)


__all__ = [
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkModelProtocol",
    "BenchmarkResult",
    "BenchmarkRunner",
    "BenchmarkSuite",
    "PerformanceTracker",
    "BatchableDatasetProtocol",
    "DatasetProtocol",
    "NNXGenerativeModelAdapter",
    "adapt_model",
    "register_adapter",
    "register_benchmark",
    "GeometricBenchmarkSuite",
    "PointCloudGenerationBenchmark",
    "MultiBetaVAEBenchmarkSuite",
    "MultiBetaVAEBenchmark",
    "create_benchmark_suite",
]


def create_benchmark_suite(
    suite_type: str,
    config: dict | None = None,
    *,
    rngs: nnx.Rngs,
) -> GeometricBenchmarkSuite | MultiBetaVAEBenchmarkSuite:
    """Create a benchmark suite of the specified type.

    Args:
        suite_type: ``"geometric"`` or ``"multi_beta_vae"``
        config: The suite's configuration. ``"multi_beta_vae"`` requires a ``dataset`` entry
            and reads ``benchmark_config`` and ``demo_mode``
        rngs: Random number generator keys

    Returns:
        The suite

    Raises:
        ValueError: If the type is unknown or the dataset is missing
    """
    if config is None:
        config = {}

    if suite_type == "geometric":
        return GeometricBenchmarkSuite(config=config, rngs=rngs)
    if suite_type == "multi_beta_vae":
        if "dataset" not in config:
            raise ValueError("the 'multi_beta_vae' suite needs a 'dataset' in its config")
        return MultiBetaVAEBenchmarkSuite(
            dataset=config["dataset"],
            benchmark_config=config.get("benchmark_config"),
            demo_mode=config.get("demo_mode", False),
            rngs=rngs,
        )
    raise ValueError(f"Unknown benchmark suite type: {suite_type}")
