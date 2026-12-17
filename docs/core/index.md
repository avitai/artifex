# Core

The retained `artifex.generative_models.core` package is a narrower shared-runtime layer.

## Overview

```python
from artifex.generative_models.core import configuration, layers, losses, protocols, sampling
```

`core` loads none of its packages itself, so an import loads only what it names.

## Sampling

Sampling helpers live under `core.sampling`.

```python
from artifex.generative_models.core.sampling import mcmc_sampling, nuts_sampling, sde_sampling
```

## Evaluation Metrics

Evaluation metrics are not a `core` concern: the one metric layer is
`artifex.benchmarks.metrics`, computing through calibrax (see [Metrics](metrics.md)).

```python
from artifex.benchmarks.metrics.image import create_fid_metric, create_is_metric
from artifex.benchmarks.metrics.precision_recall import create_precision_recall_metric
```

## Layers

Shared layers live under `core.layers`.

```python
from artifex.generative_models.core.layers import (
    FlashMultiHeadAttention,
    ResNetBlock,
    TransformerEncoder,
)
```

Two backbone families ship without an artifex consumer yet: the
Kolmogorov-Arnold Network layers and the Clifford-algebra layers. They are
documented on their own pages.

[:octicons-arrow-right-24: KAN Layers](kan.md) | [:octicons-arrow-right-24: Clifford Layers](clifford.md)

## Protocols

Core protocol types live under `core.protocols`.

```python
from artifex.generative_models.core.protocols import (
    BatchableDatasetProtocol,
    MetricBase,
    NoiseScheduleProtocol,
)

protocol_types = (BatchableDatasetProtocol, MetricBase, NoiseScheduleProtocol)
```

The remaining model-facing evaluation protocol surface includes
`BenchmarkModelProtocol` and `DatasetProtocol`.

Benchmark runtime types live under `artifex.benchmarks.core` and metric classes
under `artifex.benchmarks.metrics`, not under `core.protocols`. Device meshes and sharding strategies are
substrax's (`substrax.mesh`), not artifex's.

[:octicons-arrow-right-24: Evaluation Protocols](evaluation.md) | [:octicons-arrow-right-24: Benchmark Runtime](benchmarks.md)

## Configuration, Losses, And Distributions

The remaining core child modules stay package-owned and should be read through their real module boundaries:

- `core.configuration` for the surviving typed configuration surface
- `core.losses` for functional loss primitives and family-local objective helpers
- `core.distributions` for shared distribution implementations

See the owner pages in this section for the detailed module-level contracts.

## Surface Map

| Surface | Owner |
| --- | --- |
| `core.configuration` | shared configuration package and typed config helpers |
| `core.distributions` | distribution implementations and transforms |
| `core.layers` | shared layers and architectural building blocks |
| `core.losses` | loss primitives and objective helpers |
| `core.protocols` | evaluation, metric, and training protocols (`MetricBase` is the metric base) |
| `core.sampling` | BlackJAX, MCMC, and SDE sampling helpers |
| `artifex.benchmarks.core` | benchmark configs, results, NNX benchmark bases, and runners |
| `artifex.benchmarks.metrics` | the metric classes, over calibrax's functions |
| `core.gradient_checkpointing` | `apply_remat` and the checkpoint policies |

## Related Documentation

- [API Reference](../api/core/base.md)
- [Sampling API](../api/sampling.md)
- [Evaluation Protocols](evaluation.md)
- [Benchmark Runtime](benchmarks.md)
