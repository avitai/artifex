# %% [markdown]
"""
# Classifier-Free Guidance as an Inference Wrapper

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Diffusion sampling, JAX pytrees and `jax.jit` |

## Overview

Classifier-free guidance (CFG) belongs on the inference function rather than inside a model class
or a sampler stepper. This example wraps a conditional denoiser with `make_cfg_inference_fn` and
`ClassifierFreeGuidance`, demonstrates limited-interval guidance (Kynkaanniemi et al., NeurIPS
2024), and shows that sweeping guidance scales under `jax.jit` reuses a single compiled XLA
program.

## Learning Goals

1. Wrap any conditional inference function with `make_cfg_inference_fn`
2. Restrict guidance to an intermediate noise window with `limited_interval`
3. Sweep guidance scale as a traced `ClassifierFreeGuidance` pytree without recompiling
"""

# %% [markdown]
"""
## Setup
"""

# %%
import jax
import jax.numpy as jnp

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.core.sampling.diffusion import (
    DDIMStep,
    DiffusionSampler,
    DiscreteTimeSchedule,
    make_cfg_inference_fn,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance


# %% [markdown]
"""
## Core Concepts

`ClassifierFreeGuidance` is a registered JAX pytree holding `unconditional_conditioning` and
`scale`. `make_cfg_inference_fn` batches the conditional and unconditional inputs along the batch
axis in a single `2 * B` call and combines them as `uncond + scale * (cond - uncond)` whenever the
timestep lies inside `limited_interval`.

## Implementation

### Step 1: Define a conditional denoiser and schedule
"""

# %%
schedule = create_noise_schedule(
    NoiseScheduleConfig(
        name="cfg_linear",
        schedule_type="linear",
        num_timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
    )
)
sampler = DiffusionSampler(
    time_schedule=DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing"),
    stepper=DDIMStep(noise_schedule=schedule, eta=0.0, prediction_type="x0"),
    num_steps=12,
)


def conditional_denoiser(
    xt: jax.Array,
    t: jax.Array,
    *,
    conditioning: jax.Array | None = None,
) -> jax.Array:
    """Predict a class-shifted clean target from ``xt``, ``t``, and ``conditioning``.

    Args:
        xt: Noisy states of shape ``(batch, dim)``.
        t: Integer timesteps of shape ``(batch,)``.
        conditioning: Class shift vector of shape ``(batch, dim)``, or ``None``.

    Returns:
        Predicted clean states matching ``xt.shape``.
    """
    del t
    shift = jnp.zeros_like(xt) if conditioning is None else conditioning
    return 0.2 * xt + shift


# %% [markdown]
"""
## Results

### Guided sample means across scales and intervals

Passing `ClassifierFreeGuidance` as a traced argument to a jitted sampling function lets callers
sweep `scale` without triggering XLA recompilation.
"""


# %%
def main() -> dict[str, float]:
    """Compare unguided, full-interval CFG, and limited-interval CFG on one batch.

    Returns:
        Summary norms for each guidance scale and limited-interval configuration.
    """
    batch_size, dim = 16, 4
    init_noise = jax.random.normal(jax.random.key(7), (batch_size, dim), dtype=jnp.float32)
    sample_key = jax.random.key(8)
    cond = jnp.ones((batch_size, dim), dtype=jnp.float32) * 0.5
    uncond = jnp.zeros((batch_size, dim), dtype=jnp.float32)

    @jax.jit
    def sample_with_guidance(guidance: ClassifierFreeGuidance) -> jax.Array:
        guided_fn = make_cfg_inference_fn(conditional_denoiser, guidance)
        step, _ = sampler(guided_fn, init_noise, key=sample_key, conditioning=cond)
        return step.xt

    @jax.jit
    def sample_with_interval_guidance(guidance: ClassifierFreeGuidance) -> jax.Array:
        guided_fn = make_cfg_inference_fn(
            conditional_denoiser,
            guidance,
            limited_interval=(20.0, 80.0),
        )
        step, _ = sampler(guided_fn, init_noise, key=sample_key, conditioning=cond)
        return step.xt

    results: dict[str, float] = {}
    for scale in (1.0, 2.0, 4.0):
        cfg = ClassifierFreeGuidance(unconditional_conditioning=uncond, scale=jnp.float32(scale))
        out = sample_with_guidance(cfg)
        label = f"full_scale_{scale:.1f}"
        results[label] = float(jnp.mean(out))
        print(f"{label:>20}: mean={results[label]:.4f}")

    limited_cfg = ClassifierFreeGuidance(unconditional_conditioning=uncond, scale=jnp.float32(4.0))
    limited_out = sample_with_interval_guidance(limited_cfg)
    results["interval_20_80_scale_4.0"] = float(jnp.mean(limited_out))
    print(f"{'interval_20_80':>20}: mean={results['interval_20_80_scale_4.0']:.4f}")
    return results


if __name__ == "__main__":
    main()


# %% [markdown]
"""
## Troubleshooting

### Guidance triggers recompilation on every scale

Symptom: each new `scale` value compiles a new XLA executable. Cause: passing `scale` as a Python
`float` captured in a closure instead of inside a traced `ClassifierFreeGuidance` argument.
Solution: pass `ClassifierFreeGuidance(..., scale=jnp.float32(scale))` as a dynamic `jax.jit`
argument.

## Next Steps

- [Swapping diffusion samplers at fixed NFE](compare_diffusion_samplers.md)
- [Running a caller-owned sampling loop with a per-step operator](caller_owned_sampling_loop.md)
- [Guidance reference](../../../models/guidance.md)

### Experiments to Try

- Measure `sample_with_guidance._cache_size()` across several scales to confirm a single compile.
- Combine `make_cfg_inference_fn` with `DPMSolver2MStep` or `EDMHeunStep`.
"""
