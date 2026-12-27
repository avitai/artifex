# Module Status

This page is a checked status surface over the current package tree. It is not a
freehand completeness matrix, and it intentionally avoids summary totals that
drift away from the live runtime inventory.

## Status Legend

| Status | Meaning |
| --- | --- |
| **Shipped** | Importable and part of the retained runtime surface |
| **Experimental** | Importable, with a narrow or evolving public surface |
| **Moved** | Owned by a sibling package (`substrax`) rather than duplicated in `artifex` |

## Current Runtime Status

### Generative Models

| Family | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| VAE | Shipped | `artifex.generative_models.models.vae` | Retained VAE owners and typed configs |
| GAN | Shipped | `artifex.generative_models.models.gan` | Retained GAN owners such as `DCGAN` and `PatchGAN` |
| Diffusion | Shipped | `artifex.generative_models.models.diffusion` | Retained diffusion owners such as `DDPM` and `DiT` |
| Flow | Shipped | `artifex.generative_models.models.flow` | Retained flow owners include `RealNVP`, `Glow`, `MAF`, `IAF`, `NeuralSplineFlow`, and `ConditionalRealNVP` |
| Autoregressive | Shipped | `artifex.generative_models.models.autoregressive` | Retained autoregressive owners |
| Energy-Based | Shipped | `artifex.generative_models.models.energy` | Retained EBM owners |
| Geometric | Shipped | `artifex.generative_models.models.geometric` | Retained point-cloud, graph, mesh, voxel, and protein owners |
| Audio models | Experimental | `artifex.generative_models.models.audio` | Importable, but narrower and less settled than the core image/model families |
| Backbones | Shipped | `artifex.generative_models.models.backbones` | Shared retained backbones used by multiple families |

### Core Framework

| Surface | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| Base protocols and classes | Shipped | `artifex.generative_models.models.base`, `artifex.generative_models.core.base` | Current public protocol split includes `GenerativeModelProtocol` and `TrainableGenerativeModelProtocol` |
| Losses, distributions, and sampling | Shipped | `artifex.generative_models.core.losses`, `core.distributions`, `core.sampling` | Retained runtime owners |
| Layers and configuration | Shipped | `artifex.generative_models.core.layers`, `core.configuration` | Typed-config runtime surface |
| Evaluation metrics | Shipped | `artifex.benchmarks.metrics` | One metric class layer over calibrax's functions; the backbone metrics register as calibrax Tier 1 |
| Device management | Moved | `substrax.devices` | Device identity and placement live in substrax; artifex keeps no copy |

### Training

| Surface | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| Trainers and training loops | Shipped | `artifex.generative_models.training` | Retained trainer and loop surface |
| Callbacks | Shipped | `artifex.generative_models.training.callbacks` | Current callback surface |
| Distributed data parallel helper | Moved | `substrax.spmd` | Meshes, sharding and collectives live in substrax; artifex keeps no copy |

### Extensions

| Surface | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| Protein extensions | Shipped | `artifex.generative_models.extensions.protein` | Retained protein-extension bundle |

### Modalities

| Family | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| Image | Shipped | `artifex.generative_models.modalities` | `ImageModality` |
| Text | Shipped | `artifex.generative_models.modalities` | `TextModality` |
| Protein | Shipped | `artifex.generative_models.modalities` | `ProteinModality` |
| Timeseries | Shipped | `artifex.generative_models.modalities` | `TimeseriesModality` |
| Audio | Experimental | `artifex.generative_models.modalities` | `AudioModality` remains narrower than the core retained image/text surface |
| Tabular | Experimental | `artifex.generative_models.modalities` | `TabularModality` |
| Multi-modal helper | Experimental | `artifex.generative_models.modalities.multi_modal` | Importable helper package, but not registry-backed |

### Inference Pipeline

| Surface | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| Inference package namespace | Experimental | `artifex.generative_models.inference` | Live package namespace; the retained runtime surface is narrow |
| Production optimization pocket | Experimental | `artifex.generative_models.inference.optimization.production` | `ProductionOptimizer` plus `OptimizationTarget`, `OptimizationResult`, and `MonitoringMetrics`; only `jit_compilation` is a real applied optimization today |

### Benchmarks

| Surface | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| Benchmark package | Experimental | `artifex.benchmarks` | Registry plus retained suites and model adapters |
| Retained suites | Experimental | `GeometricBenchmarkSuite`, `MultiBetaVAEBenchmarkSuite` | Checked-in benchmark suites |

### Fine-Tuning, Data, CLI, and Utilities

| Surface | Status | Runtime evidence | Notes |
| --- | --- | --- | --- |
| RL fine-tuning trainers | Shipped | `artifex.generative_models.training` | `REINFORCETrainer`, `PPOTrainer`, `GRPOTrainer`, and `DPOTrainer` |
| Data helpers | Shipped | `artifex.data` | Direct arrays, `artifex.data.protein`, and `datarax` sources |
| CLI | Shipped | `artifex.cli.config_commands` | Configuration command entrypoint |
| Utilities | Shipped | `artifex.generative_models.utils.jax.device`, `artifex.generative_models.utils.logging`, `artifex.generative_models.utils.code_analysis`, `artifex.visualization.protein_viz` | Device, metric-logging, analysis, and protein visualization helpers |
| Configuration | Shipped | `artifex.generative_models.core.configuration`, `artifex.configs` | Frozen dataclass configs, loader, and template management |

## Maintenance Notes

- Keep every row tied to an importable module or exported owner.
- Do not reintroduce summary-count tables unless they are mechanically derived from the checked-in inventory.
