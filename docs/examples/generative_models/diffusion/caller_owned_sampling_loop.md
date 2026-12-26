# Caller-Owned Sampling Loop with a Per-Step Operator

> Ran in 1.8 s on 1 cpu (python 3.12.14, jax 0.12.1, substrax 0.1.54, avitai-artifex 0.1.27), from [`examples/generative_models/diffusion/caller_owned_sampling_loop.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/diffusion/caller_owned_sampling_loop.py) ([notebook](https://github.com/avitai/artifex/blob/main/examples/generative_models/diffusion/caller_owned_sampling_loop.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/generative_models/diffusion/caller_owned_sampling_loop.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | `SamplerStep` protocol, `jax.lax.scan` |

## Overview

Inverse problems, inpainting, and constrained scientific generation often need a custom per-step
operator (such as data-consistency projection onto known measurements) interleaved with reverse
diffusion updates. Because every Artifex stepper exposes `initialize`, `update`, and `finalize`
directly, callers can run a custom `jax.lax.scan` loop without subclassing or modifying any
stepper.

## Learning Goals

1. Build per-step `StepInfo` arrays from a `TimeSchedule`
2. Drive `DDIMStep` through `initialize`, `update`, and `finalize` inside a caller-owned scan
3. Interleave a linear measurement-consistency projection at every reverse step

## Setup


```python
import jax
import jax.numpy as jnp

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.core.sampling.diffusion import (
    DDIMStep,
    DiffusionStep,
    DiscreteTimeSchedule,
    StepInfo,
)
```

    An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.


## Core Concepts

`TimeSchedule.all_step_infos(key, num_steps, data_spec)` returns a stacked `StepInfo` pytree with
leading axis `num_steps`. Taking slice `0` for `initialize`, iterating `jax.lax.scan` over indices
`0 .. num_steps - 2` with `stepper.update`, and finishing with `stepper.finalize` matches
`DiffusionSampler` while giving full control over the state between steps.

## Implementation

### Step 1: Define the schedule, denoiser, and measurement operator

Here the first two coordinates of each 4D vector are observed (`mask = [True, True, False, False]`)
and enforced via a noisy-level consistency projection after every reverse step.


```python
schedule = create_noise_schedule(
    NoiseScheduleConfig(
        name="loop_linear",
        schedule_type="linear",
        num_timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
    )
)
time_schedule = DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing")
stepper = DDIMStep(noise_schedule=schedule, eta=0.0, prediction_type="x0")


def simple_denoiser(xt: jax.Array, t: jax.Array) -> jax.Array:
    """Predict a smooth shrinkage clean estimate from ``xt`` and ``t``.

    Args:
        xt: Noisy states of shape ``(batch, dim)``.
        t: Integer timesteps of shape ``(batch,)``.

    Returns:
        Predicted clean states matching ``xt.shape``.
    """
    del t
    return 0.5 * jnp.tanh(xt)


def run_constrained_loop(
    initial_noise: jax.Array,
    observed: jax.Array,
    mask: jax.Array,
    *,
    num_steps: int,
    key: jax.Array,
) -> jax.Array:
    """Run a caller-owned reverse scan with per-step observation projection.

    Args:
        initial_noise: Starting Gaussian noise of shape ``(batch, dim)``.
        observed: Known clean values for masked coordinates of shape ``(batch, dim)``.
        mask: Boolean mask of observed coordinates of shape ``(1, dim)``.
        num_steps: Number of reverse diffusion steps.
        key: JAX PRNG key.

    Returns:
        Final constrained samples matching ``initial_noise.shape``.
    """
    all_infos = time_schedule.all_step_infos(key, num_steps, initial_noise)
    first_info = jax.tree.map(lambda a: a[0], all_infos)
    next_infos = jax.tree.map(lambda a: a[1:], all_infos)
    init_step = stepper.initialize(initial_noise, first_info)

    def scan_body(step: DiffusionStep, next_info: StepInfo) -> tuple[DiffusionStep, None]:
        t_batch = jnp.broadcast_to(step.step_info.time, (step.xt.shape[0],))
        pred = simple_denoiser(step.xt, t_batch)
        updated = stepper.update(pred, step, next_info)
        # Project observed coordinates onto the known clean signal at the next noise level.
        t_next = jnp.maximum(jnp.asarray(next_info.time, dtype=jnp.int32), 0)
        sqrt_a = schedule.sqrt_alphas_cumprod[t_next]
        sqrt_1ma = schedule.sqrt_one_minus_alphas_cumprod[t_next]
        noisy_obs = sqrt_a * observed + sqrt_1ma * initial_noise
        projected_xt = jnp.where(mask, noisy_obs, updated.xt)
        return DiffusionStep(xt=projected_xt, step_info=updated.step_info, aux=updated.aux), None

    carry, _ = jax.lax.scan(scan_body, init_step, next_infos)
    last_info = jax.tree.map(lambda a: a[-1], all_infos)
    t_last = jnp.broadcast_to(carry.step_info.time, (carry.xt.shape[0],))
    final_step = stepper.finalize(simple_denoiser(carry.xt, t_last), carry, last_info)
    return jnp.where(mask, observed, final_step.xt)
```

## Results

### Observation consistency and free-coordinate summary


```python
def main() -> dict[str, float]:
    """Run the constrained sampling loop and report observation and free-coordinate metrics.

    Returns:
        Maximum absolute error on observed coordinates and mean norm on free coordinates.
    """
    init_noise = jax.random.normal(jax.random.key(11), (8, 4), dtype=jnp.float32)
    observed = jnp.broadcast_to(jnp.array([[1.25, -0.75, 0.0, 0.0]], dtype=jnp.float32), (8, 4))
    mask = jnp.array([[True, True, False, False]])

    samples = jax.jit(
        lambda x: run_constrained_loop(x, observed, mask, num_steps=12, key=jax.random.key(12))
    )(init_noise)

    obs_err = float(jnp.max(jnp.abs(samples[:, :2] - observed[:, :2])))
    free_mean = float(jnp.mean(jnp.abs(samples[:, 2:])))
    print(f"observed max abs error: {obs_err:.2e}, free coord mean abs: {free_mean:.4f}")
    return {"observed_max_abs_error": obs_err, "free_mean_abs": free_mean}


if __name__ == "__main__":
    main()
```

    observed max abs error: 0.00e+00, free coord mean abs: 0.1166


## Troubleshooting

### Scan carry pytree structure mismatch

Symptom: `jax.lax.scan` raises a pytree mismatch error between `init_step` and `scan_body`.
Cause: returning a `DiffusionStep` that drops `updated.aux`. Solution: always forward
`aux=updated.aux` when constructing a modified `DiffusionStep` inside a caller-owned scan.

## Next Steps

- [Swapping diffusion samplers at fixed NFE](compare_diffusion_samplers.md)
- [Wrapping classifier-free guidance around any denoiser](cfg_inference_wrapper.md)
- [Sampling API reference](../../../api/sampling.md)

### Experiments to Try

- Swap `DDIMStep` for `DPMSolver2MStep(noise_schedule=schedule)` without changing `scan_body`.
- Replace hard coordinate replacement with a soft gradient step toward a measurement loss.

<!-- substrax-notebooks: {"page": {"body": "0782a1c7cc7462643e5c03b808d91e086d84f7fcbfe63d4c379e29049d09ffaf", "figures": {}, "record": "4fc913f5e0887798b6a8f74c4b6cc070a0a67d6891a0820bb9608d1b5fb19d8f"}, "provenance": {"device": "1 cpu", "outputs": [[], [], ["text"]], "seconds": 1.8, "sha256": "0435798631e4aa13b2d70c2d5b4a318aa3e6b972f608b3247b2d10ae35bb6f50", "source": "examples/generative_models/diffusion/caller_owned_sampling_loop.py", "versions": {"avitai-artifex": "0.1.27", "jax": "0.12.1", "python": "3.12.14", "substrax": "0.1.54"}}} -->
