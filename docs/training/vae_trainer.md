# VAE Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.trainers.vae_trainer`

**Source:** `src/artifex/generative_models/training/trainers/vae_trainer.py`

The VAE Trainer provides specialized training utilities for Variational Autoencoders, including KL divergence annealing schedules, beta-VAE weighting for disentanglement, and free bits constraints to prevent posterior collapse.

## Overview

Training VAEs requires balancing reconstruction quality against latent space regularization. The VAE Trainer handles this balance through:

- **KL Annealing**: Gradual increase of KL weight to prevent posterior collapse
- **Beta-VAE Weighting**: Control disentanglement vs reconstruction trade-off
- **Free Bits Constraint**: Minimum KL per dimension to ensure information flow

## Quick Start

```python
import jax
import optax
from flax import nnx

from artifex.generative_models.core.configuration import DecoderConfig, EncoderConfig, VAEConfig
from artifex.generative_models.factory import create_model
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig

# Create model and optimizer
encoder = EncoderConfig(
    name="encoder",
    input_shape=(28, 28, 1),
    latent_dim=16,
    hidden_dims=(128, 64),
    activation="relu",
)
decoder = DecoderConfig(
    name="decoder",
    latent_dim=16,
    output_shape=(28, 28, 1),
    hidden_dims=(64, 128),
    activation="relu",
)
model = create_model(VAEConfig(name="vae", encoder=encoder, decoder=decoder), rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)

# Configure VAE-specific training
config = VAETrainingConfig(
    kl_annealing="cyclical",
    kl_warmup_steps=5000,
    beta=4.0,
    free_bits=0.5,
)

vae_trainer = VAETrainer(config)

# The trainer is a module: compile the method of the class and pass the trainer to it
train_step = nnx.jit(VAETrainer.train_step)

# Training loop, with random images in place of a data loader
images = jax.random.uniform(jax.random.key(0), (64, 28, 28, 1))
base_key = jax.random.key(1)
for step in range(4):
    batch = {"image": images[16 * step : 16 * (step + 1)]}
    loss, metrics = train_step(
        vae_trainer, model, optimizer, batch, step=step, rng=jax.random.fold_in(base_key, step)
    )
    print(f"Step {step}: loss={metrics['loss']:.4f}, "
          f"recon={metrics['reconstruction_loss']:.4f}, kl={metrics['kl_loss']:.4f}")
```

## Configuration

::: artifex.generative_models.training.trainers.vae_trainer.VAETrainingConfig
    options:
      show_root_heading: true
      members_order: source

### Configuration Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `kl_annealing` | `str` | `"linear"` | KL weight schedule: `"none"`, `"linear"`, `"sigmoid"`, `"cyclical"` |
| `kl_warmup_steps` | `int` | `10000` | Steps to reach full KL weight |
| `beta` | `float` | `1.0` | Final KL weight (beta-VAE parameter) |
| `free_bits` | `float` | `0.0` | Minimum KL per latent dimension |
| `cyclical_period` | `int` | `10000` | Period for cyclical annealing |

## KL Annealing Schedules

### None (Constant)

No annealing - use full beta weight from the start:

```python
config = VAETrainingConfig(kl_annealing="none", beta=1.0)
# KL weight = 1.0 at all steps
```

### Linear Warmup

Linearly increase KL weight from 0 to beta:

```python
config = VAETrainingConfig(
    kl_annealing="linear",
    kl_warmup_steps=10000,
    beta=1.0,
)
# KL weight = beta * min(1.0, step / warmup_steps)
```

### Sigmoid Warmup

S-shaped warmup curve centered at half the warmup steps:

```python
config = VAETrainingConfig(
    kl_annealing="sigmoid",
    kl_warmup_steps=10000,
    beta=1.0,
)
```

### Cyclical Annealing

Periodically reset KL weight to encourage information flow:

```python
config = VAETrainingConfig(
    kl_annealing="cyclical",
    cyclical_period=5000,
    beta=4.0,
)
# KL weight cycles: 0 -> beta -> 0 -> beta -> ...
```

Cyclical annealing helps prevent posterior collapse by periodically "reopening" information pathways.

## Beta-VAE Training

Higher beta values encourage disentangled representations at the cost of reconstruction quality:

```python
# Standard VAE (beta=1)
standard_config = VAETrainingConfig(beta=1.0)

# Beta-VAE for disentanglement (beta=4)
disentangled_config = VAETrainingConfig(beta=4.0)

# Strong regularization (beta=10)
strong_reg_config = VAETrainingConfig(beta=10.0)
```

## Free Bits Constraint

Prevent posterior collapse by ensuring minimum KL per latent dimension:

```python
config = VAETrainingConfig(
    free_bits=0.5,  # Minimum 0.5 nats per dimension
    beta=1.0,
)
```

The free bits constraint ensures each latent dimension carries at least the specified amount of information.

## API Reference

::: artifex.generative_models.training.trainers.vae_trainer.VAETrainer
    options:
      show_root_heading: true
      members_order: source

## Integration with Base Trainer

`create_loss_fn()` returns a step-aware objective, called as `(model, batch, rng, step)`, which the
base Trainer runs with its callbacks, checkpoints and logging:

```python
from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    EarlyStoppingCallback,
    EarlyStoppingConfig,
    ModelCheckpoint,
    CheckpointConfig,
)

training_config = TrainingConfig(
    name="vae_run",
    batch_size=16,
    num_epochs=1,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-4),
)

# Create the step-aware objective
loss_fn = vae_trainer.create_loss_fn()

# Use with base Trainer for callbacks
callbacks = CallbackList([
    EarlyStoppingCallback(EarlyStoppingConfig(monitor="val_loss", patience=10)),
    ModelCheckpoint(CheckpointConfig(dirpath="checkpoints", monitor="val_loss")),
])

trainer = Trainer(
    model=model,
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=callbacks,
)
```

The trainer adds the loss of each extension in `model.extensions`. See the
[extensions guide](../guides/extensions.md).

## Model Requirements

The trainer calls `model(x)` with the batch's `"image"` or `"data"` entry and reads three entries
of the dictionary it returns, as the models of the VAE family do. Anything other than a dictionary
raises `TypeError`.

| Key | Shape | Description |
|-----|-------|-------------|
| `reconstructed` | `(batch, ...)`, as the input | Reconstructed data |
| `mean` | `(batch, latent_dim)` | Latent mean |
| `log_var` | `(batch, latent_dim)` | Latent log-variance |

## Reconstruction Loss Types

`loss_type` selects the reconstruction loss of `train_step`, `compute_loss` and
`create_loss_fn`: `"mse"` (the default), `"mae"` or `"bce"`. `"bce"` takes probabilities, so the
input and the reconstruction both lie in [0, 1].

```python
loss, metrics = vae_trainer.compute_loss(model, batch, step=100, loss_type="mae")
```

## Training Metrics

The trainer returns detailed metrics for monitoring:

| Metric | Description |
|--------|-------------|
| `loss` | Total ELBO loss |
| `reconstruction_loss` | Reconstruction loss |
| `kl_loss` | KL divergence (unweighted) |
| `kl_weight` | Current KL weight from annealing |

## References

- [Beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework](https://openreview.net/forum?id=Sy2fzU9gl)
- [Cyclical Annealing Schedule: A Simple Approach to Mitigating KL Vanishing](https://arxiv.org/abs/1903.10145)
- [Free Bits for VAEs](https://arxiv.org/abs/1606.04934)
