# Sampling API Reference

This page documents the live top-level `artifex.generative_models.core.sampling`
package exports.

## Public Imports

```python
from artifex.generative_models.core.sampling import (
    ClassifierFreeGuidance,
    CleanEstimateProjector,
    ContinuousTimeSchedule,
    DDIMStep,
    DDPMStep,
    DPMSolver2MStep,
    DiffusionSampler,
    DiffusionSamplerWithEarlyStopping,
    DiffusionStep,
    DiscreteTimeSchedule,
    EDMEulerStep,
    EDMHeunStep,
    EulerAncestralStep,
    FlowEulerStep,
    KarrasTimeSchedule,
    SamplerStep,
    StepInfo,
    TimeSchedule,
    VESDEStep,
    build_diffusion_sampler,
    convert_discrete_prediction,
    convert_sigma_prediction,
    decode_tokens,
    discrete_timesteps,
    effective_sample_size,
    euler_maruyama_step,
    hmc_sampling,
    inference_view,
    make_cfg_inference_fn,
    make_scaled_sigma_inference_fn,
    mala_sampling,
    mcmc_sampling,
    milstein_step,
    nuts_sampling,
    project_clean_estimate,
    run_in_inference_mode,
    sample_batch_normal,
    sample_token,
    scale_sigma_model_input,
    sde_sampling,
)
```

## The Call Contract

Every function here is a pure JAX function. Each takes its randomness as
`key=`, a JAX key passed by keyword, with no default:

```python
import jax
import jax.numpy as jnp

from artifex.generative_models.core.sampling import hmc_sampling


def log_density(x):
    return -0.5 * jnp.sum(x**2)


draws = hmc_sampling(log_density, jnp.zeros(2), 20, key=jax.random.key(0), step_size=0.3)
```

Anything that is not one key, an `nnx.Rngs` or a batch of keys included, is
refused with a `TypeError` that names what was passed. Two runs with one key are
the same run. For several chains, map a run over
keys and starting positions with `jax.vmap`; wrap a repeated run in `jax.jit`.

A target is a callable that returns the scalar log-density of one position, in
the space the chain moves in. For a distribution with independent coordinates
that is `lambda x: dist.log_prob(x).sum()`; a variable with a constrained
support is sampled in an unconstrained parameterisation, with the log-Jacobian
added to the target; a complex parameter is two real coordinates. A target that
returns one value per coordinate or a complex value, and a distribution object
passed in place of a function, are refused.

Each chain function takes `return_info=True` to return `(positions, info)`,
where `info` is BlackJAX's own step information for the sampling steps: the
acceptance rate, and for NUTS and HMC whether a step diverged.

```python
draws, info = nuts_sampling(
    log_density, jnp.zeros(2), 20, key=jax.random.key(0), step_size=0.3, return_info=True
)
divergent_steps = int(info.is_divergent.sum())
```

## Current Top-Level Surface

### Markov chains

- `hmc_sampling(log_density_fn, init_state, n_samples, *, key, ...)`
- `nuts_sampling(log_density_fn, init_state, n_samples, *, key, step_size, ...)`
- `mala_sampling(log_density_fn, init_state, n_samples, *, key, ...)`
- `mcmc_sampling(log_density_fn, init_state, n_samples, *, key, ...)`
- `effective_sample_size(...)`

The chains run BlackJAX's kernels. For another kernel, an adaptation scheme or
the diagnostics of burn-in steps, use BlackJAX directly.

### Diffusion sampling

- `DiffusionSampler(time_schedule, stepper, num_steps, store_trajectory=False, update_conditioning_fn=None)`
  runs a model-independent reverse diffusion chain inside a single `jax.lax.scan` with a
  wide PRNG split (`jax.random.split(key, num_steps)`).
- `DiffusionSamplerWithEarlyStopping(...)` runs the same stepper protocol inside
  `jax.lax.while_loop` with per-sample convergence freezing.
- Time schedules: `DiscreteTimeSchedule` (`leading`, `linspace`, `trailing`, `quadratic`),
  `KarrasTimeSchedule`, `ContinuousTimeSchedule`, and `discrete_timesteps`.
- Swappable steppers (`SamplerStep`): `DDPMStep` (`fixed_small`, `fixed_large`, `learned`,
  `learned_range`), `DDIMStep`, `EDMEulerStep`, `EDMHeunStep`, `EulerAncestralStep`,
  `DPMSolver2MStep` (`midpoint` and `heun`), `VESDEStep`, and `FlowEulerStep`.
- Helpers: `convert_discrete_prediction`, `convert_sigma_prediction`,
  `scale_sigma_model_input`, `make_scaled_sigma_inference_fn`, `make_cfg_inference_fn` (with
  optional limited-interval guidance), `sample_batch_normal`, and
  `build_diffusion_sampler(config, noise_schedule)`.

### Stochastic differential equations

- `sde_sampling(drift_fn, diffusion_fn, init_state, t_span, *, key, ...)`
- `euler_maruyama_step(state, t, dt, drift_fn, diffusion_fn, *, key)`
- `milstein_step(state, t, dt, drift_fn, diffusion_fn, diffusion_grad_fn=None, *, key)`

### Token decoding

- `sample_token(logits, key, *, temperature=1.0, top_k=None, top_p=None)` draws one token per
  row from filtered logits (temperature, then `top_k`, then nucleus `top_p`).
- `decode_tokens(logits_of, sequences, start, key, *, ...)` runs left-to-right ancestral token
  decoding inside `jax.lax.while_loop`, shared by all autoregressive models and trainers.

### Guidance

- `ClassifierFreeGuidance(unconditional_conditioning, scale)` guides a prediction towards its
  conditioning. It is a JAX pytree whose two fields are traced, so it passes through
  `jax.jit`, `jax.vmap`, `jax.grad` and `jax.lax.scan`, and a new scale reuses the compiled
  program. It is the `guidance` argument of the diffusion models' `prediction` and `sample`
  and of the flow-matching model's `velocity`, `integrate` and `sample`. See the
  [guidance reference](../models/guidance.md).

### Where ancestral sampling lives

There is no standalone `core.sampling.ancestral` or `inference.ancestral` module. Ancestral
sampling (drawing each variable from its conditional given its parents in topological order)
lives with the model families that define the factorization: diffusion reverse chains,
autoregressive token decoding (`decode_tokens`), and latent prior-to-decoder sampling.

## Submodule Note

Helpers that are not exported from the top-level package are imported from
their owning submodules directly, for example `core.sampling.ode`.

## API Reference

::: artifex.generative_models.core.sampling.ClassifierFreeGuidance
    options:
      show_root_heading: true

::: artifex.generative_models.core.sampling.DiffusionSampler
    options:
      show_root_heading: true

::: artifex.generative_models.core.sampling.hmc_sampling
    options:
      show_root_heading: true

::: artifex.generative_models.core.sampling.mala_sampling
    options:
      show_root_heading: true

::: artifex.generative_models.core.sampling.nuts_sampling
    options:
      show_root_heading: true

::: artifex.generative_models.core.sampling.mcmc_sampling
    options:
      show_root_heading: true

::: artifex.generative_models.core.sampling.sde_sampling
    options:
      show_root_heading: true
