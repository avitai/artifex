# Diffusion Models API Reference

This page documents the live top-level diffusion package surface.

## Public Imports

```python
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.models.diffusion import (
    ClassifierGuidance,
    ConditionalDiffusionMixin,
    DDPMModel,
    DiTModel,
    DiffusionModel,
    GuidedDiffusionModel,
    LDMModel,
    ScoreDiffusionModel,
    cosine_guidance_schedule,
    linear_guidance_schedule,
)
```

## Shared Runtime Contract

The live base diffusion surface uses stored module RNG state and NNX train/eval
mode management.

- `DiffusionModel.__call__(x, timesteps, *, conditioning=None, **kwargs)`
- `DiffusionModel.q_sample(x_start, t, noise=None)`
- `DiffusionModel.prediction(x, timesteps, *, conditioning=None, guidance=None)` is the
  backbone's prediction in the model's `prediction_type` space, guided when `guidance` is set
- `DiffusionModel.sample(n_samples=1, *, rngs=None, shape=None, conditioning=None, guidance=None)`
  runs the ancestral sampler and projects the predicted clean signal with
  `DiffusionConfig.x0_projection` when it is set
- `guidance=ClassifierFreeGuidance(unconditional_conditioning=..., scale=...)` runs the
  backbone once per step on the conditional and unconditional batch together and returns
  `u + scale * (c - u)`; the scale is traced, so a new scale reuses the compiled sampler
- `model.train()`
- `model.eval()`

## DDPMModel

`DDPMModel` is the canonical denoising diffusion implementation currently
exported from the top-level package.

- `DDPMModel.sample(n_samples=1, *, rngs=None, shape=None, scheduler="ddpm", steps=None, eta=0.0, conditioning=None, guidance=None)`
- `DDPMConfig.input_shape` uses the public HWC convention and must match the
  configured backbone channel count
- `DiffusionConfig.x0_projection` (default `None`) maps the clean-signal estimate at
  each sampling step: `StaticThresholdConfig(min_value, max_value)` clips it,
  `DynamicThresholdConfig(percentile)` rescales each sample by that percentile of its
  absolute values; the noise estimate is recomputed from the projected estimate

## Other Live Exports

- `ScoreDiffusionModel`
- `LDMModel`
- `DiTModel`
- `ClassifierGuidance`
- `GuidedDiffusionModel`
- `ConditionalDiffusionMixin`
- `linear_guidance_schedule(...)`
- `cosine_guidance_schedule(...)`

## Minimal Example

```python
import jax.numpy as jnp
from flax import nnx
from artifex.generative_models.core.configuration import (
    DDPMConfig,
    NoiseScheduleConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.models.diffusion import DDPMModel

config = DDPMConfig(
    name="ddpm",
    input_shape=(32, 32, 3),
    backbone=UNetBackboneConfig(
        name="unet",
        hidden_dims=(64, 128),
        activation="silu",
        in_channels=3,
        out_channels=3,
        channel_mult=(1, 2),
    ),
    noise_schedule=NoiseScheduleConfig(name="schedule", num_timesteps=1000),
)
x = jnp.zeros((4, 32, 32, 3))

model = DDPMModel(config=config, rngs=nnx.Rngs(0))
model.train()
losses = model.loss_fn({'x': x})
model.eval()
samples = model.sample(4)
```

`loss_fn` runs the forward diffusion and the denoising pass itself. A prediction
alone does not identify the timestep and noise it was produced from, so there is
nothing meaningful to score in a finished output dictionary; the objective has to
draw the pair and evaluate the model on that exact corruption. The reconstruction
loss it applies comes from `DDPMConfig.loss_type` (`mse`, `l1`, or `huber`).

Call the model directly when you want its outputs:

```python
outputs = model(x, timesteps)
```
