"""JAX transform contracts for diffusion noise schedules."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import (
    create_noise_schedule,
    extract_timesteps_into_tensor,
)


def test_extract_timesteps_into_tensor_is_jittable_and_differentiable() -> None:
    schedule_values = jnp.linspace(0.1, 0.9, 8, dtype=jnp.float32)
    timesteps = jnp.array([0, 3], dtype=jnp.int32)
    values = jnp.ones((4, 2, 3), dtype=jnp.float32)

    def scalar_loss(inputs):
        coefficients = extract_timesteps_into_tensor(schedule_values, timesteps, inputs.shape)
        return jnp.sum(coefficients * inputs)

    compiled_value = jax.jit(scalar_loss)(values)
    gradients = jax.grad(scalar_loss)(values)

    assert compiled_value.shape == ()
    assert jnp.isfinite(compiled_value)
    assert gradients.shape == values.shape
    assert jnp.all(jnp.isfinite(gradients))


@pytest.mark.parametrize("schedule_type", ["linear", "cosine", "quadratic", "sqrt"])
def test_noise_schedule_methods_are_nnx_jittable_and_differentiable(
    schedule_type: str,
) -> None:
    config = NoiseScheduleConfig(
        name=f"{schedule_type}_schedule",
        schedule_type=schedule_type,
        num_timesteps=16,
        beta_start=1e-4,
        beta_end=0.02,
    )
    schedule = create_noise_schedule(config)
    values = jnp.linspace(-1.0, 1.0, 4 * 3 * 2, dtype=jnp.float32).reshape(4, 3, 2)
    noise = jnp.full_like(values, 0.15)
    timesteps = jnp.array([0, 4, 8, 15], dtype=jnp.int32)

    def scalar_schedule_path(module, inputs):
        noisy = module.q_sample(inputs, timesteps, noise)
        alias_noisy = module.add_noise(inputs, noise, timesteps)
        predicted_start = module.predict_start_from_noise(noisy, timesteps, noise)
        posterior_mean, posterior_variance, posterior_log_variance = (
            module.q_posterior_mean_variance(predicted_start, noisy, timesteps)
        )
        return (
            jnp.sum(noisy)
            + 0.5 * jnp.sum(alias_noisy)
            + 0.25 * jnp.sum(predicted_start)
            + 0.1 * jnp.sum(posterior_mean)
            + 0.01 * jnp.sum(posterior_variance)
            + 0.01 * jnp.sum(posterior_log_variance)
        )

    compiled_value = nnx.jit(scalar_schedule_path)(schedule, values)
    gradients = nnx.grad(scalar_schedule_path, argnums=1)(schedule, values)

    assert compiled_value.shape == ()
    assert jnp.isfinite(compiled_value)
    assert gradients.shape == values.shape
    assert jnp.all(jnp.isfinite(gradients))


@pytest.mark.parametrize("schedule_type", ["linear", "cosine", "quadratic", "sqrt"])
@pytest.mark.parametrize("num_timesteps", [50, 1000, 4000])
def test_noise_schedule_tables_match_float64_derivation_to_half_ulp(
    schedule_type: str,
    num_timesteps: int,
) -> None:
    """Every stored float32 schedule table must be correctly rounded from float64 betas."""
    config = NoiseScheduleConfig(
        name=f"{schedule_type}_{num_timesteps}",
        schedule_type=schedule_type,
        num_timesteps=num_timesteps,
        beta_start=1e-4,
        beta_end=0.02,
    )
    schedule = create_noise_schedule(config)
    betas_64 = schedule._compute_betas(config.beta_start, config.beta_end, num_timesteps)
    alphas_64 = 1.0 - betas_64
    ac_64 = np.cumprod(alphas_64)
    ac_prev_64 = np.append(1.0, ac_64[:-1])
    oma_64 = 1.0 - ac_64
    oma_prev_64 = 1.0 - ac_prev_64
    post_var_64 = betas_64 * oma_prev_64 / oma_64
    head_64 = post_var_64[min(1, num_timesteps - 1)]

    expected_64 = {
        "betas": betas_64,
        "alphas": alphas_64,
        "alphas_cumprod": ac_64,
        "alphas_cumprod_prev": ac_prev_64,
        "one_minus_alphas_cumprod": oma_64,
        "one_minus_alphas_cumprod_prev": oma_prev_64,
        "sqrt_alphas_cumprod": np.sqrt(ac_64),
        "sqrt_one_minus_alphas_cumprod": np.sqrt(oma_64),
        "log_one_minus_alphas_cumprod": np.log(np.clip(oma_64, config.clip_min, None)),
        "sqrt_recip_alphas_cumprod": np.sqrt(1.0 / ac_64),
        "sqrt_recipm1_alphas_cumprod": np.sqrt(1.0 / ac_64 - 1.0),
        "posterior_variance": post_var_64,
        "posterior_log_variance_clipped": np.log(np.append(head_64, post_var_64[1:])),
        "posterior_mean_coef1": betas_64 * np.sqrt(ac_prev_64) / oma_64,
        "posterior_mean_coef2": oma_prev_64 * np.sqrt(alphas_64) / oma_64,
    }
    half_ulp = float(np.finfo(np.float32).eps) / 2.0
    for name, ref in expected_64.items():
        got = np.asarray(getattr(schedule, name), dtype=np.float64)
        denom = np.where(ref == 0.0, 1.0, np.abs(ref))
        rel_err = np.max(np.abs(got - ref) / denom)
        assert rel_err <= half_ulp, (
            f"{schedule_type} T={num_timesteps} {name}: max rel err {rel_err:.3e} > {half_ulp:.3e}"
        )
