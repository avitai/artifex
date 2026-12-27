# Artifex

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-0.12.1%2B-green)](https://github.com/google/jax)
[![Flax](https://img.shields.io/badge/Flax-NNX-orange)](https://github.com/google/flax)
[![License](https://img.shields.io/badge/License-MIT-yellow)](https://github.com/avitai/artifex/blob/main/LICENSE)

## Generative modeling for JAX/Flax NNX: VAEs, GANs, diffusion, flows, energy-based, autoregressive and geometric models across seven modalities

From Latin "artifex": craftsman, artist, maker.

[Documentation](https://artifex.readthedocs.io/en/latest/) • [Getting Started](https://github.com/avitai/artifex/blob/main/docs/getting-started/installation.md) • [Examples](https://github.com/avitai/artifex/blob/main/docs/tutorials/index.md) • [Contributing](https://github.com/avitai/artifex/blob/main/CONTRIBUTING.md)

</div>

---

> **Research preview, mid-rebuild.** Artifex is in an active rebuild cycle, so breaking changes
> between commits are expected and stability is not guaranteed. Pin a commit if you need it.
> What that means concretely:
>
> | Area | Status | Current expectation |
> |------|--------|---------------------|
> | **API surface** | Unstable | Public interfaces can change without deprecation while runtime boundaries are still being simplified. |
> | **Performance** | In progress | Optimization work is ongoing across training, inference, and benchmark paths. Do not assume current throughput or memory behavior is final. |
> | **Feature breadth** | Expanding | Core model families ship today, but additional capabilities, deeper integrations, and broader examples are still being added. |
> | **Docs and workflows** | Maintained but evolving | Checked-in installation, quickstart, examples, and contributor workflows are kept aligned with the live runtime, while broader documentation continues to be revised. |
>
> Artifex is suitable for active research and repository development. It is not in a state where long-term API stability or production guarantees should be assumed.

---

## Overview

Artifex is a modular library for generative modeling research, providing implementations of several generative model families with a focus on modularity, type safety, and scientific reproducibility. Built on JAX and Flax NNX, it emphasizes clean abstractions and extensible design for research experimentation.

### Why Artifex?

- **Research First**: Designed for experimentation with clean, modular architecture
- **Modern Stack**: Built on JAX/Flax NNX with full JIT compilation and automatic differentiation
- **Typed Surfaces**: Protocol-based design with Pyright-checked source interfaces
- **Multi-Modal**: Unified interface across images, text, audio, proteins, and more
- **Extensible**: Easy to add new models, losses, and domain-specific constraints
- **Actively Verified**: Blocking CI enforces repository contracts, packaging checks, and focused test suites

## Design Philosophy

### Research-Focused

Artifex prioritizes:

- **Modularity**: Easy to swap components and experiment
- **Clarity**: Clean, readable implementations over clever optimizations
- **Extensibility**: Simple to add new models and functionality
- **Reproducibility**: Deterministic with clear configuration management

### Technical Principles

- **Type Checking**: Pyright standard-mode checks block on the whole source tree through the pre-commit hook CI runs
- **Linting**: The shared ruff rule set (ANN, ARG, B, C90, PLR, PTH, RET, TRY on top of E/F/I/W/D) blocks on `src/`; files that carried findings when it was adopted sit in a generated per-file baseline that can only shrink
- **JAX Native**: Built on JAX's functional programming paradigm
- **Flax NNX**: Modern object-oriented API for neural networks
- **Configuration Management**: Frozen dataclass configs with validation
- **Testing**: Blocking CI enforces repository contracts and an 80% repo-wide coverage floor

See [Design Philosophy](https://github.com/avitai/artifex/blob/main/docs/development/philosophy.md) for detailed discussion.

## Features

### Generative Models

- **VAE Family**: `VAE`, `BetaVAE`, `VQVAE`, `ConditionalVAE`
- **GAN Family**: `DCGAN`, `WGAN`, `LSGAN`, `ConditionalGAN`, `CycleGAN`, `PatchGANDiscriminator`
- **Diffusion Models**: `DDPMModel`, `DDIMModel`, `ScoreDiffusionModel`, `DiTModel`, `LDMModel`, `ConsistencyModel`
- **Normalizing Flows & Flow Matching**: `RealNVP`, `Glow`, `MAF`, `IAF`, `NeuralSplineFlow`, `FlowMatchingModel`
- **Energy-Based Models**: Langevin dynamics, MCMC sampling with BlackJAX
- **Autoregressive Models**: `PixelCNN`, `WaveNet` (including cached `generate_fast`), `TransformerAutoregressiveModel` (including KV-cached `generate_with_cache`)
- **Geometric Models**: Point clouds, meshes, protein structures
- **Backbones**: `ViTEncoder`, `Perceiver`, `PerceiverResampler`

### Modality Support

- **Image**: Multi-scale architectures, various loss functions, quality metrics
- **Text**: Tokenization, language modeling, text generation
- **Audio**: Spectral processing, waveform generation, `WaveNet`
- **Protein**: Structure generation with physical constraints
- **Tabular**: Mixed data types, privacy evaluation (distance to closest record, memorization rate)
- **Timeseries**: Sequential patterns, temporal dynamics
- **Multi-Modal**: Cross-modal generation and alignment

### Core Components

- **Unified Configuration**: Frozen dataclass configs with nested validation
- **Protocol-Based Design**: Clear interfaces for models, trainers, and data
- **Shared Training & RL**: Generic `Trainer` (`Trainer.train_step`, `Trainer.evaluate`, `Trainer.train`) with explicit step-aware objectives, family trainers (`VAETrainer`, `DiffusionTrainer`, `FlowTrainer`, `GANTrainer`, `EnergyTrainer`), and RL trainers (`REINFORCETrainer`, `PPOTrainer`, `GRPOTrainer` including Dr.GRPO, `DPOTrainer`, `FlowGRPOPolicyAdapter`)
- **Modular Losses**: Composable loss functions (reconstruction, adversarial, perceptual)
- **Flexible Sampling**: Model-independent `DiffusionSampler` with swappable steppers (`DDPMStep`, `DDIMStep`, `DPMSolver2MStep`, `EDMEulerStep`, `EDMHeunStep`, `EulerAncestralStep`, `VESDEStep`, `FlowEulerStep`), MCMC chains, ODE/SDE solvers, and token decoding in `core.sampling`
- **Explicit RNG Streams**: Call-time `nnx.Rngs` using canonical `substrax.rng` stream constants (`SAMPLE_STREAM`, `NOISE_STREAM`, `TIMESTEP_STREAM`, `DROPOUT_STREAM`)
- **Extension System**: Domain-specific constraints and functionality
- **Evaluation Framework**: Standardized metrics and benchmarks with Calibrax-aligned composition

## Quick Start

### Installation

```bash
# Package users
pip install avitai-artifex

# Optional Linux NVIDIA GPU support
pip install "avitai-artifex[cuda12]"
```

The PyPI distribution is named `avitai-artifex`; the Python import package remains
`artifex`.

### Optional extras

The base install carries the generative-model library only. Subsystems with their own
dependencies ship behind extras:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `cli` | typer | the `artifex` command and `python -m artifex.cli` |
| `geometric` | trimesh | the mesh datasets under `artifex.benchmarks.datasets` |
| `benchmarks` | `cli`, `geometric`, datasets | `artifex.benchmarks` |
| `analysis` | graphviz | `artifex.generative_models.utils.code_analysis` |
| `logging` | mlflow, wandb, tensorboard | the experiment trackers |

Importing a subsystem without its extra raises an `ImportError` that names the extra:

```bash
pip install "avitai-artifex[cli,benchmarks]"
```

If you are contributing from a source checkout instead:

```bash
git clone https://github.com/avitai/artifex.git
cd artifex

# Run setup script (creates .venv, syncs extras, chooses a backend policy)
./setup.sh

# Activate the environment (must use 'source')
source ./activate.sh
```

The setup script automatically:

- Detects an appropriate backend policy
- Creates a virtual environment with uv
- Syncs the right extras for CPU, CUDA 12, or Metal development
- Writes a generated `.artifex.env` file and leaves `.env` for user-owned overrides
- Re-sourcing `activate.sh` refreshes the managed backend state before applying user overrides

For an explicit choice, use `./setup.sh --backend cpu`, `./setup.sh --backend cuda12`, or `./setup.sh --backend metal`.

If you need to rebuild from scratch, use `./setup.sh --recreate`. If you also want to clear repo-local test and coverage artifacts without touching user-owned `.env` files, use `./setup.sh --force-clean`.

For detailed package-user and source-checkout options, see the [Installation Guide](https://github.com/avitai/artifex/blob/main/docs/getting-started/installation.md).

### Start with the checked-in VAE quickstart

The primary onboarding path is the live VAE quickstart under `docs/getting-started/quickstart.py` and `docs/getting-started/quickstart.ipynb`. It trains an MLP VAE on MNIST with `from_tfds(..., in_memory=True)`, `VAETrainer`, `train_epoch_staged`, and `substrax.rng.SAMPLE_STREAM`. Reading an ArrayRecord-prepared MNIST split through Datarax uses `pip install avitai-artifex 'datarax[data]'` (prepare once in a separate process with `pip install 'datarax[tfds]'` and `tfds.builder("mnist", file_format="array_record").download_and_prepare()`; if a TFRecord copy already exists, pass the same clean `data_dir` to both `tfds.builder(...)` and `from_tfds(...)` or share one `TFDS_DATA_DIR`); for custom in-memory NumPy or JAX arrays with no extra dataset dependencies, wrap them with `datarax.sources.MemorySource(MemorySourceConfig(), data)`.

```python
from datarax.sources import from_tfds
from substrax.rng import SAMPLE_STREAM
from artifex.generative_models.core.configuration import DecoderConfig, EncoderConfig, VAEConfig
from artifex.generative_models.models.vae import VAE
from artifex.generative_models.training import train_epoch_staged
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig
```

From a source checkout, run the maintained quickstart pair directly:

```bash
uv run python docs/getting-started/quickstart.py
uv run jupyter lab docs/getting-started/quickstart.ipynb
```

For the full walkthrough, see the [Quickstart Guide](https://github.com/avitai/artifex/blob/main/docs/getting-started/quickstart.md).

## Documentation

### Start Here

- [Installation Guide](https://github.com/avitai/artifex/blob/main/docs/getting-started/installation.md) - Environment setup, backend policy, and package installation
- [Quickstart Guide](https://github.com/avitai/artifex/blob/main/docs/getting-started/quickstart.md) - VAE-first onboarding on MNIST
- [Core Concepts](https://github.com/avitai/artifex/blob/main/docs/getting-started/core-concepts.md) - Architecture, configuration, and runtime model

### User and API Guides

- [Examples Catalog](https://github.com/avitai/artifex/blob/main/docs/tutorials/index.md) - Executable and documented example inventory
- [Benchmarks](https://github.com/avitai/artifex/blob/main/docs/benchmarks/index.md) - Evaluation suites and benchmark guidance
- [Model Guides](https://github.com/avitai/artifex/blob/main/docs/user-guide/models/vae-guide.md) - User-facing guides across model families
- [Core API](https://github.com/avitai/artifex/blob/main/docs/api/core/base.md) - Core runtime and protocol surfaces
- [Models API](https://github.com/avitai/artifex/blob/main/docs/api/models/vae.md) - Model-family API reference
- [Training API](https://github.com/avitai/artifex/blob/main/docs/api/training/trainer.md) - Training and optimization surfaces

### Contributor References

- [Contributing Guide](https://github.com/avitai/artifex/blob/main/CONTRIBUTING.md) - Setup, workflow, and contribution expectations
- [Testing Guide](https://github.com/avitai/artifex/blob/main/TESTING.md) - Supported pytest workflow and backend guidance
- [Writing examples](https://substrax.readthedocs.io/en/latest/guides/writing-examples/) - substrax's guide, which artifex's examples follow
- [Module Status](https://github.com/avitai/artifex/blob/main/docs/development/module-status.md) - Shipped and experimental runtime module inventory

## Architecture

Artifex keeps the public package surface relatively small at the top level and concentrates most runtime code under `artifex.generative_models`.

```text
artifex/
├── src/artifex/
│   ├── benchmarks/         # Benchmark foundations, adapters, datasets, and suites
│   ├── cli/                # Supported `artifex` command-line entrypoint
│   ├── configs/            # Checked-in config defaults and loader utilities
│   ├── data/               # Shared data helpers and retained dataset surfaces
│   ├── generative_models/
│   │   ├── core/           # Configuration, protocols, losses, layers, sampling, evaluation
│   │   ├── extensions/     # Constraint, audio, NLP, protein, and vision extensions
│   │   ├── factory/        # Canonical model creation surface
│   │   ├── inference/      # Inference and optimization helpers
│   │   ├── modalities/     # Image, text, audio, protein, tabular, timeseries, multimodal
│   │   ├── models/         # VAE, GAN, diffusion, flow, energy, autoregressive, geometric
│   │   ├── training/       # Loops, callbacks, optimizers, schedulers, RL, trainers
│   │   └── utils/          # Logging, JAX helpers, visualization, analysis utilities
│   ├── utils/              # Shared package utilities
│   └── visualization/      # Public visualization helpers
├── docs/                   # User, API, and contributor documentation
├── examples/               # Executable scripts and notebook pairs
└── tests/                  # Package, integration, unit, and repo-contract coverage
```

See [Architecture Overview](https://github.com/avitai/artifex/blob/main/docs/core/architecture.md) for more detail.

## Development

### Verification workflow

```bash
# Standard test suite
uv run pytest

# Focused contract checks
uv run pytest tests/artifex/repo_contracts -q --no-cov

# Docs validation
uv run python scripts/validate_docs.py --check-only --config-path mkdocs.yml --docs-path docs --src-path src
```

### Code quality

```bash
# Run the repository hooks
uv run pre-commit run --all-files

# Targeted quality tools
uv run ruff check src tests
uv run ruff format src tests
uv run pyright
```

See [Testing Guide](https://github.com/avitai/artifex/blob/main/TESTING.md) and [Contributing Guide](https://github.com/avitai/artifex/blob/main/CONTRIBUTING.md) for the maintained contributor workflow.

## Project Status

Artifex is in active alpha development.

- Checked-in installation, onboarding, example, and contributor guides are maintained against the live runtime.
- Blocking CI enforces repository contracts and build verification.
- Quality reports remain reviewed while broader release hardening continues.
- Security workflow checks are blocking for pull-request and push enforcement.
- Package surfaces can still evolve between commits when a simpler or more truthful runtime design requires it.

Use the [Installation Guide](https://github.com/avitai/artifex/blob/main/docs/getting-started/installation.md), [Quickstart Guide](https://github.com/avitai/artifex/blob/main/docs/getting-started/quickstart.md), [Testing Guide](https://github.com/avitai/artifex/blob/main/TESTING.md), and [Module Status](https://github.com/avitai/artifex/blob/main/docs/development/module-status.md) as the current source of truth for supported workflows.

## Contributing

Artifex accepts contributions through the standard repository workflow.

1. Clone the repository and run `./setup.sh`.
2. Activate the environment with `source ./activate.sh`.
3. Create a feature branch for the change.
4. Add or update tests and documentation with the code change.
5. Run `uv run pytest` and `uv run pre-commit run --all-files`.
6. Open a Pull Request.

See the [Contributing Guide](https://github.com/avitai/artifex/blob/main/CONTRIBUTING.md) for the full contributor checklist and coding expectations.

## Citation

If you use Artifex in research, please cite:

```bibtex
@software{artifex_2026,
  title = {Artifex: Generative Modeling Research Library},
  author = {Shafiei, Mahdi and contributors},
  year = {2026},
  url = {https://github.com/avitai/artifex},
  version = {0.1.27}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/avitai/artifex/blob/main/LICENSE) file for details.

## Acknowledgments

Artifex builds on several strong open-source projects:

- [JAX](https://github.com/google/jax) - Numerical computing and transformations
- [Flax](https://github.com/google/flax) - Neural network modules with NNX support
- [Optax](https://github.com/deepmind/optax) - Optimization utilities
- [Orbax](https://github.com/google/orbax) - Checkpointing
- [BlackJAX](https://github.com/blackjax-devs/blackjax) - MCMC and energy-based sampling
- [Substrax](https://github.com/avitai/substrax) - Device identity, RNG stream constants, numerical accuracy helpers, and shared JAX utilities
- [Calibrax](https://github.com/avitai/calibrax) - Evaluation and benchmark composition
- [Datarax](https://github.com/avitai/datarax) - Dataset sources and data-loading pipelines

---

<div align="center">

**[Documentation](https://artifex.readthedocs.io/en/latest/)** • **[GitHub](https://github.com/avitai/artifex)** • **[Issues](https://github.com/avitai/artifex/issues)**

</div>
