# Diffusion Models API Reference

This page documents the live top-level diffusion package surface.

## Public Imports

```python
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.extensions import PotentialGuidanceExtension
from artifex.generative_models.models.diffusion import (
    ClassifierPotential,
    DDPMModel,
    DiTModel,
    DiffusionModel,
    LDMModel,
    ScoreDiffusionModel,
)
```

## Shared Runtime Contract

The live base diffusion surface uses call-time `rngs` for stochastic methods and NNX train/eval
mode management.

- `DiffusionModel.__call__(x, timesteps, *, conditioning=None, **kwargs)`
- `DiffusionModel.q_sample(x_start, t, noise)`
- `DiffusionModel.prediction(x, timesteps, *, conditioning=None, guidance=None, potential_guidance=None)`
  is the backbone's prediction in the model's `prediction_type` space, guided when `guidance` or
  `potential_guidance` is set
- `DiffusionModel.sample(n_samples=1, *, rngs, shape=None, conditioning=None, guidance=None, potential_guidance=None, x0_projection=None)`
  runs the ancestral sampler and projects the predicted clean signal with the call-time
  `x0_projection`, or `DiffusionConfig.x0_projection` when that is `None`
- `guidance=ClassifierFreeGuidance(unconditional_conditioning=..., scale=...)` runs the
  backbone once per step on the conditional and unconditional batch together and returns
  `u + scale * (c - u)`; the scale is traced, so a new scale reuses the compiled sampler
- `potential_guidance=PotentialGuidanceExtension(config, potential=..., scale=...)` moves the
  epsilon prediction by `-sigma_t * w_t * g`, where `g` is the gradient of the potential at the
  state or, with `evaluated_at="clean_estimate"`, at the clean estimate through the denoiser
  (diffusion posterior sampling); x0 and v predictions move by the same amount after conversion.
  The sampler then calls its `post_process_sample` once on the samples it returns
- `model.train()`
- `model.eval()`

## DDPMModel

`DDPMModel` is the canonical denoising diffusion implementation currently
exported from the top-level package.

- `DDPMModel.sample(n_samples=1, *, rngs, shape=None, scheduler="ddpm", steps=None, eta=0.0, conditioning=None, guidance=None, potential_guidance=None, x0_projection=None)`
- `DDPMConfig.input_shape` uses the public HWC convention and must match the
  configured backbone channel count
- `DiffusionConfig.x0_projection` (default `None`) maps the clean-signal estimate at
  each sampling step: `StaticThresholdConfig(min_value, max_value)` clips it,
  `DynamicThresholdConfig(percentile)` rescales each sample by that percentile of its
  absolute values; the noise estimate is recomputed from the projected estimate
- A call-time `x0_projection` may also be a `CleanEstimateProjector`, called as
  `projector(x0, *, t, alpha, sigma)` with the step's timestep and the two scales of
  `x_t = alpha * x0 + sigma * eps`, each `(batch,)`. The ancestral and DDIM samplers pass
  `alpha = sqrt_alphas_cumprod[t]` and `sigma = sqrt_one_minus_alphas_cumprod[t]`, each read
  from its own table; the variance-exploding samplers (`ScoreDiffusionModel`,
  `ConsistencyModel`) pass `alpha = 1`, and `FlowMatchingModel` passes `alpha = t` and
  `sigma = 1 - t`. `ConsistencyModel` has no timestep and passes `t=None`. The projector's
  arrays are traced, so a new projector of the same structure compiles nothing

## Other Live Exports

- `ScoreDiffusionModel`
- `LDMModel`
- `DiTModel`
- `ClassifierPotential(classifier, labels)`: `log softmax(classifier(z, t))` at each sample's
  label, a potential for `PotentialGuidanceExtension`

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
    input_shape=(16, 16, 3),
    backbone=UNetBackboneConfig(
        name="unet",
        hidden_dims=(16, 32),
        activation="silu",
        in_channels=3,
        out_channels=3,
        channel_mult=(1, 2),
    ),
    noise_schedule=NoiseScheduleConfig(name="schedule", num_timesteps=10),
)
x = jnp.zeros((2, 16, 16, 3))

model = DDPMModel(config=config, rngs=nnx.Rngs(0))
model.train()
losses = model.loss_fn({"x": x}, rngs=nnx.Rngs(1))
model.eval()
samples = model.sample(2, rngs=nnx.Rngs(2), steps=4)
```

`loss_fn` runs the forward diffusion and the denoising pass itself. A prediction
alone does not identify the timestep and noise it was produced from, so there is
nothing meaningful to score in a finished output dictionary; the objective has to
draw the pair and evaluate the model on that exact corruption. The reconstruction
loss it applies comes from `DDPMConfig.loss_type` (`mse`, `l1`, or `huber`).

Call the model directly when you want its outputs:

```python
timesteps = jnp.zeros((2,), dtype=jnp.int32)
outputs = model(x, timesteps)
```

## API Reference

::: artifex.generative_models.models.diffusion.DiffusionModel
    options:
      show_root_heading: true

::: artifex.generative_models.models.diffusion.DDPMModel
    options:
      show_root_heading: true

::: artifex.generative_models.models.diffusion.ScoreDiffusionModel
    options:
      show_root_heading: true

::: artifex.generative_models.models.diffusion.LDMModel
    options:
      show_root_heading: true

::: artifex.generative_models.models.diffusion.DiTModel
    options:
      show_root_heading: true

::: artifex.generative_models.models.diffusion.ClassifierPotential
    options:
      show_root_heading: true
