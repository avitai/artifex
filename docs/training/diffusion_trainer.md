# Diffusion Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.trainers.diffusion_trainer`

**Source:** `src/artifex/generative_models/training/trainers/diffusion_trainer.py`

The Diffusion Trainer provides training utilities for diffusion models, including multiple prediction types, timestep sampling strategies and loss weighting schemes.

## Overview

Modern diffusion model training benefits from several advanced techniques. The Diffusion Trainer provides:

- **Prediction Types**: Epsilon, v-prediction, and x-prediction
- **Timestep Sampling**: Uniform, logit-normal, and mode-seeking strategies
- **Loss Weighting**: Uniform, SNR, min-SNR, and EDM-style weighting

## Quick Start

```python
from artifex.generative_models.training.trainers import (
    DiffusionTrainer,
    DiffusionTrainingConfig,
)
from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from flax import nnx
import optax
import jax

# Create model and optimizer
model = create_diffusion_model(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
noise_schedule = create_noise_schedule(NoiseScheduleConfig(name="cosine", schedule_type="cosine"))

# Configure diffusion training with SOTA techniques
config = DiffusionTrainingConfig(
    prediction_type="v",
    timestep_sampling="logit_normal",
    loss_weighting="min_snr",
    snr_gamma=5.0,
)

trainer = DiffusionTrainer(noise_schedule, config)

# Training loop
key = jax.random.key(0)

for step, batch in enumerate(train_loader):
    key, subkey = jax.random.split(key)
    loss, metrics = trainer.train_step(model, optimizer, batch, subkey)

    if step % 100 == 0:
        print(f"Step {step}: loss={metrics['loss']:.4f}")
```

## Configuration

::: artifex.generative_models.training.trainers.diffusion_trainer.DiffusionTrainingConfig
    options:
      show_root_heading: true
      members_order: source

### Configuration Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prediction_type` | `str` | `"epsilon"` | Model prediction: `"epsilon"`, `"x0"`, `"v"`; the model's `config.prediction_type`, where it has one, must agree |
| `timestep_sampling` | `str` | `"uniform"` | Timestep distribution: `"uniform"`, `"logit_normal"`, `"mode"` |
| `loss_weighting` | `str` | `"uniform"` | Loss weighting: `"uniform"`, `"snr"`, `"min_snr"`, `"edm"` |
| `snr_gamma` | `float` | `5.0` | Largest signal-to-noise ratio that min-SNR weighting keeps |
| `sigma_data` | `float` | `0.5` | Standard deviation of the data in EDM weighting |
| `logit_normal_loc` | `float` | `-0.5` | Logit-normal location parameter |
| `logit_normal_scale` | `float` | `1.0` | Logit-normal scale parameter |

## Prediction Types

### Epsilon Prediction (DDPM)

The classic approach - model predicts the noise added:

```python
config = DiffusionTrainingConfig(prediction_type="epsilon")
# Target: noise that was added to x_0
```

### V-Prediction

Model predicts `v = sqrt(alpha) * noise - sqrt(1 - alpha) * x_0`:

```python
config = DiffusionTrainingConfig(prediction_type="v")
# Provides more consistent gradients across timesteps
# Used in Imagen Video
```

V-prediction often leads to faster convergence and better sample quality.

### Clean-Data Prediction

Model directly predicts the clean data:

```python
config = DiffusionTrainingConfig(prediction_type="x0")
# Target: original clean data x_0
```

## Timestep Sampling Strategies

### Uniform Sampling

Standard uniform sampling over all timesteps:

```python
config = DiffusionTrainingConfig(timestep_sampling="uniform")
# Equal probability for all timesteps
```

### Logit-Normal Sampling

Favors middle timesteps where learning is most effective:

```python
config = DiffusionTrainingConfig(
    timestep_sampling="logit_normal",
    logit_normal_loc=-0.5,
    logit_normal_scale=1.0,
)
# Used in Stable Diffusion 3 for improved convergence
```

### Mode-Seeking Sampling

Favors high-noise timesteps for improved generation quality:

```python
config = DiffusionTrainingConfig(timestep_sampling="mode")
# Quadratic bias toward larger timesteps
```

## Loss Weighting Schemes

Every scheme except `"uniform"` is a weight on the squared error of the clean data `x_0`, as the
papers define it. The trainer converts it to what the model predicts, so the objective is the same
for the three prediction types ([Hang et al. (2023)](https://arxiv.org/abs/2303.09556), section 4.2):

| `prediction_type` | Weight on the squared error of the prediction |
|-------------------|-----------------------------------------------|
| `"x0"` | `w` |
| `"epsilon"` | `w / SNR` |
| `"v"` | `w / (SNR + 1)` |

Here `SNR = alpha / (1 - alpha)`, with `alpha` the cumulative product at the timestep.

### Uniform Weighting

Weight one on the error of whatever the model predicts:

```python
config = DiffusionTrainingConfig(loss_weighting="uniform")
```

### SNR Weighting

Weight by signal-to-noise ratio, which for a noise prediction is the uniform weight:

```python
config = DiffusionTrainingConfig(loss_weighting="snr")
# w = SNR
```

### Min-SNR-Gamma Weighting

Clips high SNR weights. [Hang et al. (2023)](https://arxiv.org/abs/2303.09556) report 3.4x faster convergence with this weighting:

```python
config = DiffusionTrainingConfig(
    loss_weighting="min_snr",
    snr_gamma=5.0,
)
# w = min(SNR, gamma)
# Down-weights low-noise timesteps where SNR is high
```

Min-SNR-gamma is the recommended weighting scheme for most use cases.

### EDM Weighting

The weight of [Karras et al. (2022)](https://arxiv.org/abs/2206.00364), table 1:

```python
config = DiffusionTrainingConfig(loss_weighting="edm", sigma_data=0.5)
# w = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2, with sigma^2 = 1 / SNR
```

## Averaged Parameters

Samples are usually drawn from an exponential moving average of the parameters. `nnx.EMA` keeps
it. Update it in the same compiled step as the model:

```python
from flax import nnx

average = nnx.EMA(model, decay=0.999, only=nnx.Param)


@nnx.jit
def train_step(model, optimizer, average, batch, key):
    loss, metrics = trainer.train_step(model, optimizer, batch, key)
    average.update(model)
    return loss, metrics


# After training, sample from a model that holds the averaged parameters
averaged_model = average.apply_to(model)
```

The average starts at the parameters the model has when `nnx.EMA` is created. A decay of 0.999
averages over about the last 1,000 steps, so use a smaller decay for a run that is not much longer
than that.

## API Reference

::: artifex.generative_models.training.trainers.diffusion_trainer.DiffusionTrainer
    options:
      show_root_heading: true
      members_order: source

## Noise Schedule Protocol

The trainer works with any noise schedule implementing the `NoiseScheduleProtocol`:

```python
from typing import Protocol
import jax

class NoiseScheduleProtocol(Protocol):
    """Protocol for noise schedules used by diffusion trainers."""

    num_timesteps: int
    alphas_cumprod: jax.Array

    def add_noise(
        self,
        x: jax.Array,
        noise: jax.Array,
        t: jax.Array,
    ) -> jax.Array:
        """Add noise to data at given timesteps."""
        ...

    def predict_v(
        self,
        x_start: jax.Array,
        t: jax.Array,
        noise: jax.Array,
    ) -> jax.Array:
        """Compute the velocity target at given timesteps."""
        ...

    def snr(self, t: jax.Array) -> jax.Array:
        """Compute the signal-to-noise ratio at given timesteps."""
        ...
```

Artifex provides several noise schedule implementations:

```python
from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule

# Linear schedule (DDPM default)
schedule = create_noise_schedule(NoiseScheduleConfig(name="linear", schedule_type="linear"))

# Cosine schedule (improved for images)
schedule = create_noise_schedule(NoiseScheduleConfig(name="cosine", schedule_type="cosine"))
```

## Integration with Base Trainer

Use the step-aware `create_loss_fn()` closure for integration with callbacks and checkpointing:

```python
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import CallbackList
from artifex.generative_models.training.trainers import (
    DiffusionTrainer,
    DiffusionTrainingConfig,
)
from artifex.generative_models.training.callbacks import (
    ModelCheckpoint,
    CheckpointConfig,
)

# Create diffusion trainer
diff_config = DiffusionTrainingConfig(
    prediction_type="v",
    loss_weighting="min_snr",
)
diff_trainer = DiffusionTrainer(noise_schedule, diff_config)

# Get loss function for base Trainer
loss_fn = diff_trainer.create_loss_fn()

# Use with base Trainer for callbacks
callbacks = CallbackList(
    [ModelCheckpoint(CheckpointConfig(dirpath="checkpoints", monitor="val_loss"))]
)

trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
    callbacks=callbacks,
)
```

## Model Requirements

The Diffusion Trainer expects models with the following interface:

```python
class DiffusionModel(nnx.Module):
    def __call__(
        self,
        x_noisy: jax.Array,
        t: jax.Array,
    ) -> jax.Array:
        """Predict noise/v/x_0 from noisy input.

        Args:
            x_noisy: Noisy data, shape (batch, ...).
            t: Integer timesteps, shape (batch,) or (1,).

        Returns:
            Prediction matching prediction_type, shape (batch, ...).

        Contract:
            `t` must have shape `(batch,)` or `(1,)`. Shared noise-schedule
            helpers only broadcast one timestep across the batch; otherwise
            timesteps must match the data batch size or contain one element.
        """
        ...
```

## Training Metrics

| Metric | Description |
|--------|-------------|
| `loss` | Weighted loss (affected by loss_weighting) |
| `loss_unweighted` | Raw MSE loss without weighting |

## Recommended Configurations

### High-Quality Image Generation

```python
config = DiffusionTrainingConfig(
    prediction_type="v",
    timestep_sampling="logit_normal",
    loss_weighting="min_snr",
    snr_gamma=5.0,
)
```

### Fast Training

```python
config = DiffusionTrainingConfig(
    prediction_type="epsilon",
    timestep_sampling="uniform",
    loss_weighting="min_snr",
    snr_gamma=5.0,
)
```

### Large Models (EDM-style)

```python
config = DiffusionTrainingConfig(
    prediction_type="epsilon",
    timestep_sampling="logit_normal",
    loss_weighting="edm",
)
```

## References

- [DDPM: Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [V-Prediction: Progressive Distillation](https://arxiv.org/abs/2202.00512)
- [Min-SNR Weighting](https://arxiv.org/abs/2303.09556)
- [EDM: Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)
