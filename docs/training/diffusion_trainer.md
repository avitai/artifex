# Diffusion Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.trainers.diffusion_trainer`

**Source:** `src/artifex/generative_models/training/trainers/diffusion_trainer.py`

`DiffusionTrainer` computes the training loss of a diffusion model. It picks a noise level for each sample, adds the noise and compares the model's prediction with its target. Three settings change that loss:

- **Prediction Types**: Epsilon, v-prediction, and x-prediction
- **Timestep Sampling**: Uniform, logit-normal, and mode-seeking strategies
- **Loss Weighting**: Uniform, SNR, min-SNR, and EDM-style weighting

## Quick Start

The trainer takes any module that is called with noisy data and timesteps. This one learns points on a circle:

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.training.trainers import DiffusionTrainer, DiffusionTrainingConfig


class Denoiser(nnx.Module):
    """Predict from a noisy point and its timestep."""

    def __init__(self, num_timesteps, *, rngs):
        self.num_timesteps = num_timesteps
        self.layers = nnx.Sequential(
            nnx.Linear(3, 64, rngs=rngs), nnx.silu, nnx.Linear(64, 64, rngs=rngs), nnx.silu
        )
        self.output = nnx.Linear(64, 2, rngs=rngs)

    def __call__(self, x, t):
        time = jnp.broadcast_to(t[:, None] / self.num_timesteps, (x.shape[0], 1))
        return self.output(self.layers(jnp.concatenate([x, time], axis=-1)))


noise_schedule = create_noise_schedule(
    NoiseScheduleConfig(name="cosine", schedule_type="cosine", num_timesteps=200)
)
model = Denoiser(noise_schedule.num_timesteps, rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

config = DiffusionTrainingConfig(
    prediction_type="v",
    timestep_sampling="logit_normal",
    loss_weighting="min_snr",
    snr_gamma=5.0,
)
trainer = DiffusionTrainer(noise_schedule, config)
train_step = nnx.jit(trainer.train_step)

angles = jax.random.uniform(jax.random.key(0), (1024,), maxval=2 * jnp.pi)
points = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)

for step, key in enumerate(jax.random.split(jax.random.key(1), 500)):
    batch_key, loss_key = jax.random.split(key)
    batch = {"data": jax.random.choice(batch_key, points, (128,))}
    loss, metrics = train_step(model, optimizer, batch, loss_key)
    if step % 100 == 99:
        print(f"Step {step + 1}: loss={metrics['loss']:.3f}")
```

The [diffusion guide](../user-guide/models/diffusion-guide.md) trains an image model with a U-Net and draws samples from it.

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

The model predicts the noise that was added:

```python
config = DiffusionTrainingConfig(prediction_type="epsilon")
# Target: noise that was added to x_0
```

### V-Prediction

Model predicts `v = sqrt(alpha) * noise - sqrt(1 - alpha) * x_0`:

```python
config = DiffusionTrainingConfig(prediction_type="v")
# Target: v
```

[Salimans and Ho (2022)](https://arxiv.org/abs/2202.00512) introduced it because a noise prediction says nothing about the clean data where the data is almost all noise.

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

Trains the middle timesteps most. A negative `logit_normal_loc` moves the preference to less noise:

```python
config = DiffusionTrainingConfig(
    timestep_sampling="logit_normal",
    logit_normal_loc=-0.5,
    logit_normal_scale=1.0,
)
```

[Esser et al. (2024)](https://arxiv.org/abs/2403.03206) compare its settings for rectified flow models.

### Mode-Seeking Sampling

Trains the high-noise timesteps most:

```python
config = DiffusionTrainingConfig(timestep_sampling="mode")
# t = (1 - u^2) * num_timesteps, with u uniform in [0, 1]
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
average = nnx.EMA(model, decay=0.99, only=nnx.Param)


@nnx.jit
def averaged_step(model, optimizer, average, batch, key):
    """Take a training step and move the average towards the model."""
    loss, metrics = trainer.train_step(model, optimizer, batch, key)
    average.update(model)
    return loss, metrics


for key in jax.random.split(jax.random.key(2), 200):
    loss, metrics = averaged_step(model, optimizer, average, {"data": points[:128]}, key)

# After training, sample from a model that holds the averaged parameters
averaged_model = average.apply_to(model)
```

The average starts at the parameters the model has when `nnx.EMA` is created. A decay of 0.99
averages over about the last 100 steps and 0.999 over about the last 1,000, so choose one that is
short against the run.

## API Reference

::: artifex.generative_models.training.trainers.diffusion_trainer.DiffusionTrainer
    options:
      show_root_heading: true
      members_order: source

## Noise Schedule Protocol

The trainer works with any noise schedule that has these members:

::: artifex.generative_models.core.protocols.NoiseScheduleProtocol
    options:
      show_root_heading: true
      members_order: source

`create_noise_schedule` builds the schedules of artifex:

```python
# Linear schedule (DDPM default)
schedule = create_noise_schedule(NoiseScheduleConfig(name="linear", schedule_type="linear"))

# Cosine schedule
schedule = create_noise_schedule(NoiseScheduleConfig(name="cosine", schedule_type="cosine"))
```

## Integration with the Shared Trainer

`create_loss_fn()` gives the loss in the form [`Trainer`](index.md#shared-trainer) takes. `Trainer` adds callbacks, checkpoints and the learning-rate schedule:

```python
from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    EarlyStoppingCallback,
    EarlyStoppingConfig,
)

shared_trainer = Trainer(
    Denoiser(noise_schedule.num_timesteps, rngs=nnx.Rngs(3)),
    TrainingConfig(
        name="circle",
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
    ),
    rng=jax.random.key(0),
    loss_fn=trainer.create_loss_fn(),
    callbacks=CallbackList([EarlyStoppingCallback(EarlyStoppingConfig(monitor="loss", patience=5))]),
)
metrics = shared_trainer.train({"data": points}, num_epochs=20, batch_size=128)
print(f"Step {shared_trainer.step}: loss={metrics['loss']:.3f}")
```

## Model Requirements

The trainer calls the model as `model(x_noisy, t)`:

- `x_noisy` has the shape of the data, `(batch, ...)`.
- `t` holds integer timesteps. `t` must have shape `(batch,)` or `(1,)`. The helpers of the noise
  schedule broadcast a single timestep across the batch. Otherwise the timesteps
  must match the data batch size or contain one element.
- The result has the shape of the data, or is a dictionary that names the prediction, as the
  diffusion models of artifex return it. It holds the noise, `x_0` or `v`, as `prediction_type` says.

## Training Metrics

| Metric | Description |
|--------|-------------|
| `loss` | Weighted loss (affected by loss_weighting) |
| `loss_unweighted` | Raw MSE loss without weighting |

## References

- [DDPM: Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [V-Prediction: Progressive Distillation](https://arxiv.org/abs/2202.00512)
- [Min-SNR Weighting](https://arxiv.org/abs/2303.09556)
- [EDM: Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)
