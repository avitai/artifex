# Sampling Methods

Artifex combines a shared, model-independent diffusion sampling layer in
`artifex.generative_models.core.sampling.diffusion` with family-owned entry points on each model
package.

## Live Sampling Surface

| Family | Live owners | Supported entry points |
| --- | --- | --- |
| Diffusion (shared) | `artifex.generative_models.core.sampling.diffusion` | `DiffusionSampler`, `DiffusionSamplerWithEarlyStopping`, `SamplerStep` (`DDPMStep`, `DDIMStep`, `DPMSolver2MStep`, `EDMEulerStep`, `EDMHeunStep`, `EulerAncestralStep`, `VESDEStep`, `FlowEulerStep`), `make_cfg_inference_fn`, `make_scaled_sigma_inference_fn` |
| Diffusion (models) | `artifex.generative_models.models.diffusion` | `DDPMModel.sample(...)`, `DDIMModel.sample(...)`, `LDMModel.sample(...)`, `DiTModel.sample(...)`, `ScoreDiffusionModel.sample(...)` |
| VAE | `artifex.generative_models.models.vae` | `sample(...)`, `reconstruct(...)`, `decode(...)` |
| GAN | `artifex.generative_models.models.gan` | `generate(...)` |
| Flow | `artifex.generative_models.models.flow` | `sample(...)`, `generate(...)`, `log_prob(...)` |
| MCMC / SDE / Tokens | `artifex.generative_models.core.sampling` | `hmc_sampling`, `nuts_sampling`, `mala_sampling`, `mcmc_sampling`, `sde_sampling`, `decode_tokens` |

## Imports

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.core.sampling import (
    ClassifierFreeGuidance,
    DDIMStep,
    DPMSolver2MStep,
    DiffusionSampler,
    DiscreteTimeSchedule,
    EDMHeunStep,
    KarrasTimeSchedule,
    make_cfg_inference_fn,
    make_scaled_sigma_inference_fn,
)
from artifex.generative_models.models.diffusion import DDPMModel
from artifex.generative_models.models.flow import NormalizingFlow
from artifex.generative_models.models.gan import GAN
from artifex.generative_models.models.vae import VAE
```

## Model-Independent Diffusion Sampling

Any denoiser or score function matching `InferenceFn` (`(xt, t, *, conditioning=None) -> pred`)
can be paired with any `TimeSchedule` and `SamplerStep` inside `DiffusionSampler`, which runs the
reverse chain inside a single `jax.lax.scan` followed by `stepper.finalize`:

```python
schedule = create_noise_schedule(
    NoiseScheduleConfig(
        name="linear_100",
        schedule_type="linear",
        num_timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
    )
)
time_schedule = DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing")

ddim_sampler = DiffusionSampler(
    time_schedule=time_schedule,
    stepper=DDIMStep(noise_schedule=schedule, eta=0.0, prediction_type="epsilon"),
    num_steps=20,
)
dpm_sampler = DiffusionSampler(
    time_schedule=time_schedule,
    stepper=DPMSolver2MStep(noise_schedule=schedule, prediction_type="epsilon"),
    num_steps=20,
)

# For second-order EDM Heun on a Karras sigma grid (2 * M - 1 evaluations):
heun_sampler = DiffusionSampler(
    time_schedule=KarrasTimeSchedule(sigma_min=0.002, sigma_max=80.0, rho=7.0, num_substeps=2),
    stepper=EDMHeunStep(prediction_type="x0"),
    num_steps=19,
)
```

Wrap classifier-free guidance or EDM input scaling around the inference function rather than inside
a stepper:

```python
guided_fn = make_cfg_inference_fn(
    backbone_fn,
    ClassifierFreeGuidance(unconditional_conditioning=jnp.zeros((1,)), scale=3.0),
    limited_interval=(10.0, 90.0),
)
scaled_fn = make_scaled_sigma_inference_fn(sigma_backbone_fn, sigma_data=0.5)
```

For custom per-step operators (such as measurement consistency or projection), drive the
`SamplerStep` protocol directly (`initialize`, `update`, `finalize`) inside a caller-owned
`jax.lax.scan`.

## Diffusion Model Methods

The diffusion model classes delegate their `sample(...)` methods to `DiffusionSampler` and accept
call-time `steps`, `scheduler`, and `guidance`:

```python
def sample_ddpm(ddpm: DDPMModel, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    full_schedule = ddpm.sample(4, rngs=nnx.Rngs(sample=key))
    fast_schedule = ddpm.sample(4, scheduler="ddim", steps=50, rngs=nnx.Rngs(sample=key))
    return full_schedule, fast_schedule
```

## VAE Sampling And Reconstruction

```python
def sample_vae(vae: VAE, batch: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    samples = vae.sample(8, temperature=0.8, rngs=nnx.Rngs(sample=key))
    reconstructions = vae.reconstruct(batch, deterministic=True)
    return samples, reconstructions
```

## GAN Generation

```python
def sample_gan(gan: GAN, rngs: nnx.Rngs) -> jax.Array:
    return gan.generate(8, rngs=rngs)
```

## Flow Sampling And Scoring

Flows keep both generation and density evaluation on the model itself.

```python
def sample_flow(flow: NormalizingFlow, batch: jax.Array) -> tuple[jax.Array, jax.Array]:
    samples = flow.sample(8, rngs=nnx.Rngs(3))
    log_probs = flow.log_prob(batch)
    return samples, log_probs
```
