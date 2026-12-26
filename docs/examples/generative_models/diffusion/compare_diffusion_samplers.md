# Swapping Diffusion Samplers at Fixed NFE

> Ran in 3.3 s on 1 cpu (python 3.12.14, jax 0.12.1, substrax 0.1.54, avitai-artifex 0.1.27), from [`examples/generative_models/diffusion/compare_diffusion_samplers.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/diffusion/compare_diffusion_samplers.py) ([notebook](https://github.com/avitai/artifex/blob/main/examples/generative_models/diffusion/compare_diffusion_samplers.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/generative_models/diffusion/compare_diffusion_samplers.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Diffusion noise schedules, JAX `lax.scan` |

## Overview

A trained denoiser does not have to stay coupled to a single sampling algorithm. This example pairs
one closed-form Gaussian denoiser with four swappable `SamplerStep` implementations inside
`DiffusionSampler` (`DDPMStep`, `DDIMStep`, `DPMSolver2MStep`, and `EDMHeunStep`) at a matched
budget of 15 function evaluations (NFE) and compares their sample distributions against the exact
target Gaussian.

## Learning Goals

1. Build a shared `NoiseSchedule` and `DiscreteTimeSchedule` / `KarrasTimeSchedule`
2. Swap `DDPMStep`, `DDIMStep`, `DPMSolver2MStep`, and `EDMHeunStep` on one denoiser
3. Measure how close each sampler's empirical mean and standard deviation are to the exact target

## Setup


```python
from typing import Any

import jax
import jax.numpy as jnp

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.core.sampling.diffusion import (
    DDIMStep,
    DDPMStep,
    DiffusionSampler,
    DiscreteTimeSchedule,
    DPMSolver2MStep,
    EDMHeunStep,
    KarrasTimeSchedule,
)
```

    An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.


## Core Concepts

Every stepper in `artifex.generative_models.core.sampling.diffusion` implements the three-method
`SamplerStep` protocol (`initialize`, `update`, `finalize`). Because `DiffusionSampler` compiles a
single `jax.lax.scan` over any stepper, swapping between ancestral DDPM, deterministic DDIM,
second-order multistep DPM-Solver++ 2M, and two-stage EDM Heun requires changing only the stepper
and time schedule.

## Implementation

### Step 1: Define the target distribution and exact Bayes denoiser

For a target Gaussian $\\mathcal{N}(\\mu, \\sigma_0^2 I)$, the Bayes-optimal noise prediction under
$x_t = \\sqrt{\\bar{\\alpha}_t} x_0 + \\sqrt{1 - \\bar{\\alpha}_t} \\epsilon$ and the Bayes-optimal
clean denoiser under $x = x_0 + \\sigma \\epsilon$ both have closed forms.


```python
TARGET_MEAN = 1.5
TARGET_STD = 0.6
NFE = 15
NUM_SAMPLES = 2048
DIM = 4

schedule = create_noise_schedule(
    NoiseScheduleConfig(
        name="linear_100",
        schedule_type="linear",
        num_timesteps=100,
        beta_start=1e-4,
        beta_end=0.1,
    )
)


def exact_discrete_eps(xt: jax.Array, t: jax.Array, *, conditioning: Any = None) -> jax.Array:
    """Return the Bayes-optimal epsilon prediction for a Gaussian target.

    Args:
        xt: Noisy states of shape ``(batch, dim)``.
        t: Integer timesteps of shape ``(batch,)``.
        conditioning: Unused conditioning argument.

    Returns:
        Predicted noise matching ``xt.shape``.
    """
    del conditioning
    t_idx = jnp.asarray(t, dtype=jnp.int32)
    abar = schedule.alphas_cumprod[t_idx][:, None]
    sqrt_abar = schedule.sqrt_alphas_cumprod[t_idx][:, None]
    sqrt_one_minus = schedule.sqrt_one_minus_alphas_cumprod[t_idx][:, None]
    var_q = abar * (TARGET_STD**2) + (1.0 - abar)
    return sqrt_one_minus * (xt - sqrt_abar * TARGET_MEAN) / var_q


def exact_sigma_denoiser(x: jax.Array, sigma: jax.Array, *, conditioning: Any = None) -> jax.Array:
    """Return the Bayes-optimal clean estimate for ``x = x0 + sigma * eps``.

    Args:
        x: Noisy states of shape ``(batch, dim)``.
        sigma: Noise levels of shape ``(batch,)``.
        conditioning: Unused conditioning argument.

    Returns:
        Denoised estimate matching ``x.shape``.
    """
    del conditioning
    s2 = (jnp.asarray(sigma, dtype=x.dtype) ** 2)[:, None]
    v0 = jnp.asarray(TARGET_STD**2, dtype=x.dtype)
    return (v0 * x + s2 * TARGET_MEAN) / (v0 + s2)
```

## Results

### Sample mean and standard deviation at 15 NFE

For two-stage `EDMHeunStep`, `M = 8` Karras sigma levels with `num_substeps=2` produce
`2 * M - 1 = 15` evaluations, matching the 15-step discrete samplers.


```python
def main() -> dict[str, dict[str, float]]:
    """Run all four steppers at 15 NFE and report mean and standard deviation errors.

    Returns:
        Mapping from stepper name to measured mean, std, and absolute errors.
    """
    noise_key, sample_key = jax.random.split(jax.random.key(0))
    init_unit = jax.random.normal(noise_key, (NUM_SAMPLES, DIM), dtype=jnp.float32)

    discrete_ts = DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing")
    karras_ts = KarrasTimeSchedule(sigma_min=0.002, sigma_max=80.0, rho=7.0, num_substeps=2)

    runs = [
        (
            "ddpm",
            DiffusionSampler(
                time_schedule=discrete_ts,
                stepper=DDPMStep(noise_schedule=schedule, variance_type="fixed_small"),
                num_steps=NFE,
            ),
            exact_discrete_eps,
            init_unit,
        ),
        (
            "ddim",
            DiffusionSampler(
                time_schedule=discrete_ts,
                stepper=DDIMStep(noise_schedule=schedule, eta=0.0),
                num_steps=NFE,
            ),
            exact_discrete_eps,
            init_unit,
        ),
        (
            "dpmpp_2m",
            DiffusionSampler(
                time_schedule=discrete_ts,
                stepper=DPMSolver2MStep(noise_schedule=schedule),
                num_steps=NFE,
            ),
            exact_discrete_eps,
            init_unit,
        ),
        (
            "edm_heun",
            DiffusionSampler(
                time_schedule=karras_ts,
                stepper=EDMHeunStep(s_churn=0.0, prediction_type="x0"),
                num_steps=NFE,
            ),
            exact_sigma_denoiser,
            init_unit * jnp.float32(80.0),
        ),
    ]

    results: dict[str, dict[str, float]] = {}
    for name, sampler, infer_fn, x_init in runs:
        step, _ = jax.jit(lambda x, s=sampler, f=infer_fn: s(f, x, key=sample_key))(x_init)
        mean_val = float(jnp.mean(step.xt))
        std_val = float(jnp.std(step.xt))
        results[name] = {
            "mean": mean_val,
            "std": std_val,
            "mean_err": abs(mean_val - TARGET_MEAN),
            "std_err": abs(std_val - TARGET_STD),
        }
        print(
            f"{name:>10}: mean={mean_val:.4f} (err {results[name]['mean_err']:.4f}), "
            f"std={std_val:.4f} (err {results[name]['std_err']:.4f})"
        )
    return results


if __name__ == "__main__":
    main()
```

          ddpm: mean=1.5002 (err 0.0002), std=0.4902 (err 0.1098)
          ddim: mean=1.4409 (err 0.0591), std=0.5407 (err 0.0593)
      dpmpp_2m: mean=1.4343 (err 0.0657), std=0.6008 (err 0.0008)
      edm_heun: mean=1.4862 (err 0.0138), std=0.8263 (err 0.2263)


## Troubleshooting

### `EDMHeunStep` expects an odd `num_steps`

Symptom: `KarrasTimeSchedule(..., num_substeps=2)` raises `ValueError`. Cause: two-stage Heun
pairs `M - 1` predictor-corrector stages with one final Euler step, so the total evaluation count
is `2 * M - 1` (odd). Solution: pass `num_steps = 2 * num_sigma_levels - 1`.

## Next Steps

- [Wrapping classifier-free guidance around any denoiser](cfg_inference_wrapper.md)
- [Running a caller-owned sampling loop with a per-step operator](caller_owned_sampling_loop.md)
- [Sampling guide](../../../user-guide/inference/sampling.md)

### Experiments to Try

- Switch `spacing="trailing"` to `spacing="leading"` or `spacing="linspace"` and compare errors.
- Enable `s_churn=4.0` on `EDMHeunStep` to add stochastic Langevin churn during sampling.

<!-- substrax-notebooks: {"page": {"body": "73eea065e43824c15a0a1e1887df5be23e604b59e4f33620d9cccb14413ffa33", "figures": {}, "record": "c66bb97872ce5a03fca179662510ee088219519fb1e73c7cc1de6ccb3c556ce6"}, "provenance": {"device": "1 cpu", "outputs": [[], [], ["text"]], "seconds": 3.3, "sha256": "61d10ad6009913aa18de8346a3c1ce2b8cd197c5202985f7f1b1c0766f7a100d", "source": "examples/generative_models/diffusion/compare_diffusion_samplers.py", "versions": {"avitai-artifex": "0.1.27", "jax": "0.12.1", "python": "3.12.14", "substrax": "0.1.54"}}} -->
