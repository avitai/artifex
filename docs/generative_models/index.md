# Generative Models

The main module containing all generative model implementations, core infrastructure, modalities, extensions, and training systems in Artifex.

## Overview

<div class="grid cards" markdown>

- :material-cube-outline:{ .lg .middle } **Model Architectures**

    ---

    VAE, GAN, Diffusion, Flow, EBM, and Autoregressive models

- :material-cogs:{ .lg .middle } **Core Infrastructure**

    ---

    Configuration, losses, distributions, sampling, and metrics

- :material-view-grid:{ .lg .middle } **Modalities**

    ---

    Image, text, audio, protein, and multimodal support

- :material-puzzle:{ .lg .middle } **Extensions**

    ---

    Domain-specific extensions for proteins, geometric data, and more

</div>

## Quick Start

### Creating a Model

```python
from artifex.generative_models.factory import create_model
from artifex.generative_models.core.configuration import DecoderConfig, EncoderConfig, VAEConfig
from flax import nnx

# Create VAE model
encoder = EncoderConfig(
    name="vae_encoder",
    input_shape=(28, 28, 1),
    latent_dim=64,
    hidden_dims=(256, 128),
    activation="relu",
)
decoder = DecoderConfig(
    name="vae_decoder",
    output_shape=(28, 28, 1),
    latent_dim=64,
    hidden_dims=(128, 256),
    activation="relu",
)
config = VAEConfig(
    name="my_vae",
    encoder=encoder,
    decoder=decoder,
)

rngs = nnx.Rngs(0)
model = create_model(config, rngs=rngs)
```

### Training a Model

```python
import jax

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training.trainer import Trainer
from artifex.generative_models.training.trainers.vae_trainer import VAETrainer

train_data = {"image": jax.random.uniform(jax.random.key(0), (256, 28, 28, 1))}

trainer = Trainer(
    model=model,
    training_config=TrainingConfig(
        name="vae_training",
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
    ),
    loss_fn=VAETrainer().create_loss_fn(loss_type="mse"),
)

trainer.train(train_data, num_epochs=2, batch_size=64)
```

### Generating Samples

There is no top-level `artifex.inference` namespace or one shared
inference pipeline in the current runtime. Generation remains family-owned.

```python
# `model` above is a VAE built from `VAEConfig`.
samples = model.sample(n_samples=16)
```

See [Inference Overview](../user-guide/inference/overview.md) for the retained
loading and generation workflow, and [Inference Reference](../inference/index.md)
for the one shared production-optimization surface.

## Module Structure

The `generative_models` package is organized into the following submodules:

### Models

Implementation of all generative model architectures.

| Model Type | Description |
|------------|-------------|
| [VAE](../models/beta_vae.md) | Variational Autoencoders |
| [GAN](../models/dcgan.md) | Generative Adversarial Networks |
| [Diffusion](../models/diffusion.md) | Denoising Diffusion Models |
| [Flow](../models/glow.md) | Normalizing Flow Models |
| [EBM](../models/ebm.md) | Energy-Based Models |
| [Autoregressive](../models/pixel_cnn.md) | Autoregressive Models |

[:octicons-arrow-right-24: Models Reference](../models/index.md)

### Core

Foundational abstractions and utilities.

| Component | Description |
|-----------|-------------|
| [Configuration](../core/unified.md) | Unified configuration system |
| [Losses](../core/reconstruction.md) | Loss functions |
| [Distributions](../core/continuous.md) | Probability distributions |
| [Sampling](../api/sampling.md) | Sampling methods |
| [Metrics](../core/metrics.md) | Evaluation metrics |
| [Layers](../core/flash_attention.md) | Neural network layers |

[:octicons-arrow-right-24: Core Reference](../core/index.md)

### Modalities

Registry-backed modalities plus family-scoped owner pages.

Use [Modalities Overview](../modalities/index.md) for the retained registry-backed surface and the owner pages below only for family-scoped helper details.

| Reference | Description |
|-----------|-------------|
| [Registry Owner](../modalities/registry.md) | Shared registry-backed surface for `image` and `protein` |
| [Timeseries Base](../modalities/base.md) | Timeseries helper owner page |
| [Timeseries Datasets](../modalities/datasets.md) | Synthetic timeseries data factories |
| [Protein Modality](../modalities/modality.md) | Protein-specific adapter and extension lookup |
| [Protein Losses](../modalities/losses.md) | Protein structure loss builders |

[:octicons-arrow-right-24: Modalities Overview](../modalities/index.md)

### Training

Training infrastructure and utilities.

| Component | Description |
|-----------|-------------|
| [VAE Trainer](../training/vae_trainer.md) | VAE model trainer |
| [GAN Trainer](../training/gan_trainer.md) | GAN model trainer |
| [Diffusion Trainer](../training/diffusion_trainer.md) | Diffusion model trainer |
| [Checkpoint](../training/checkpoint.md) | Training checkpointing |
| [Distributed Training](../user-guide/advanced/distributed.md) | Multi-device training on substrax meshes |
| [AdamW](../training/adamw.md) | Optimization algorithms |
| [Scheduler](../training/scheduler.md) | Learning rate schedules |

[:octicons-arrow-right-24: Training Reference](../training/index.md)

### Extensions

Domain-specific extensions with one curated overview plus live owner pages.

Use [Extensions Overview](../extensions/index.md) for the curated scope and the owner pages below for live module details.

| Reference | Description |
|-----------|-------------|
| [Base Extensions](../extensions/extensions.md) | Shared extension hierarchy and base contracts |
| [Registry Owner](../extensions/registry.md) | Registry enum, discovery helpers, and factory surface |
| [Protein Constraints](../extensions/constraints.md) | Protein constraint owners and measurement helpers |
| [NLP Embeddings](../extensions/embeddings.md) | RoPE, sinusoidal, and text embedding owners |
| [Audio Analysis](../extensions/temporal.md) | Temporal audio-analysis owner page |

[:octicons-arrow-right-24: Extensions Overview](../extensions/index.md)

### Factory

Model creation and registration.

```python
from artifex.generative_models.core.configuration import BoxConstraintConfig
from artifex.generative_models.factory import create_model, create_model_with_extensions

# `config` is a family-specific typed config such as VAEConfig, DDPMConfig,
# WGANConfig, or PointCloudConfig.

# Create a model from a dataclass config
model = create_model(config, rngs=rngs)

# Create a model with extensions: here a constraint that keeps values in [0, 1]
model, extensions = create_model_with_extensions(
    config,
    extensions_config={
        "box_constraint": BoxConstraintConfig(name="pixel_range", lower=0.0, upper=1.0),
    },
    rngs=rngs,
)
```

[:octicons-arrow-right-24: Factory Reference](../factory/index.md)

## Architecture

```
generative_models/
├── core/                 # Core infrastructure
│   ├── configuration/    # Configuration system
│   ├── losses/           # Loss functions
│   ├── distributions/    # Probability distributions
│   ├── sampling/         # Sampling methods
│   ├── metrics/          # Evaluation metrics
│   └── layers/           # Neural network layers
├── models/               # Model implementations
│   ├── vae/              # VAE variants
│   ├── gan/              # GAN variants
│   ├── diffusion/        # Diffusion models
│   ├── flow/             # Flow models
│   ├── energy/           # Energy-based models
│   ├── autoregressive/   # Autoregressive models
│   ├── geometric/        # Point cloud, mesh and voxel models
│   ├── audio/            # Audio models
│   ├── backbones/        # Shared diffusion and flow backbones
│   └── common/           # Helpers shared by the families
├── modalities/           # Data modality support
│   ├── image/            # Image modality
│   ├── text/             # Text modality
│   ├── audio/            # Audio modality
│   ├── protein/          # Protein modality
│   ├── tabular/          # Tabular modality
│   ├── timeseries/       # Time series modality
│   └── multi_modal/      # Multimodal support
├── training/             # Training infrastructure
│   ├── trainers/         # Model trainers
│   ├── callbacks/        # Training callbacks
│   ├── loops/            # Staged and streaming training loops
│   ├── optimizers/       # Optimizer factory
│   ├── schedulers/       # Learning rate schedule factory
│   └── rl/               # Reinforcement learning trainers
├── extensions/           # Domain extensions
│   ├── base/             # Extension base classes
│   ├── protein/          # Protein modeling
│   ├── vision/           # Image extensions
│   ├── audio_processing/ # Audio extensions
│   └── nlp/              # Text extensions
├── inference/            # Compilation of a model for generation
├── factory/              # Model creation
│   ├── core.py           # ModelFactory implementation
│   ├── registry.py       # Builder registry
│   └── builders/         # Model-family builders
└── zoo/                  # Retired preset compatibility boundary
```

## Design Principles

### 1. One base class for models

Every model subclasses `GenerativeModel`, so trainers and evaluation code call them the same way:

```python
import jax

from artifex.generative_models.core.base import GenerativeModel


class MyModel(GenerativeModel):
    def __call__(self, x: jax.Array, **kwargs) -> dict[str, jax.Array]:
        """Return the model outputs."""
        ...

    def loss_fn(self, batch: jax.Array, model_outputs: dict, **kwargs) -> dict[str, jax.Array]:
        """Return the loss terms, with the objective in "total_loss"."""
        ...

    def generate(self, n_samples: int = 1, **kwargs) -> jax.Array:
        """Return generated samples."""
        ...
```

[Custom Architectures](../user-guide/advanced/architectures.md) builds and trains one.

### 2. Unified Configuration

All models use the unified configuration system:

```python
from artifex.generative_models.core.configuration import DecoderConfig, EncoderConfig, VAEConfig

config = VAEConfig(
    name="my_vae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(28, 28, 1),
        latent_dim=32,
        hidden_dims=(256, 128),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        latent_dim=32,
        output_shape=(28, 28, 1),
        hidden_dims=(128, 256),
        activation="relu",
    ),
)
```

### 3. Modality-Agnostic Design

Pass `modality` to `create_model` and the modality's adapter is applied to the
model:

```python
from artifex.generative_models.factory import create_model

adapted_model = create_model(config, modality="image", rngs=rngs)
```

### 4. Hardware-Aware

All components run on whatever JAX backend is active; device identity comes from
substrax:

```python
import jax
from substrax.devices import detect_devices

print(detect_devices())          # platform, device kind and count
device = jax.devices()[0]        # the default device; jax.device_put(x, device) places data
```

## Related Documentation

- [Models Reference](../models/index.md) - Model implementations
- [Core Reference](../core/index.md) - Core infrastructure
- [Modalities Reference](../modalities/index.md) - Data modalities
- [Training Reference](../training/index.md) - Training systems
- [Factory Reference](../factory/index.md) - Model creation factories
