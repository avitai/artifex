"""Tests for DDIM (Denoising Diffusion Implicit Models) implementation."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    NoiseScheduleConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.core.sampling.diffusion import (
    DDIMStep,
    DiffusionStep,
    sample_batch_normal,
    StepInfo,
)
from artifex.generative_models.models.diffusion.ddim import DDIMModel


class TestDDIM:
    """Test DDIM model implementation."""

    @pytest.fixture
    def rngs(self):
        """Create RNGs for testing with all required streams."""
        return nnx.Rngs(default=jax.random.PRNGKey(42))

    @pytest.fixture
    def ddim_config(self):
        """Create DDIM configuration."""
        backbone = UNetBackboneConfig(
            name="test_unet",
            hidden_dims=(32, 64, 128),
            activation="relu",
            in_channels=3,
            out_channels=3,
            channel_mult=(1, 2, 4),
            num_res_blocks=2,
        )
        noise_schedule = NoiseScheduleConfig(
            name="test_schedule",
            num_timesteps=1000,
            schedule_type="linear",
            beta_start=0.0001,
            beta_end=0.02,
        )
        return DDIMConfig(
            name="test_ddim",
            backbone=backbone,
            noise_schedule=noise_schedule,
            input_shape=(32, 32, 3),  # (H, W, C) format - JAX convention
            eta=0.0,  # Deterministic sampling
            num_inference_steps=50,
            skip_type="uniform",
        )

    def test_ddim_initialization(self, ddim_config, rngs):
        """Test DDIM model initialization."""
        model = DDIMModel(config=ddim_config, rngs=rngs)

        assert model is not None
        assert hasattr(model, "get_ddim_timesteps")
        assert model.eta == 0.0
        assert model.noise_steps == 1000

    def test_ddim_timestep_generation(self, ddim_config, rngs):
        """Test DDIM timestep generation."""
        model = DDIMModel(config=ddim_config, rngs=rngs)

        # Test uniform spacing
        timesteps = model.get_ddim_timesteps(50)
        assert len(timesteps) == 50
        assert jnp.all(timesteps >= 0)
        assert jnp.all(timesteps < 1000)
        # Should be in reverse order (high to low)
        assert jnp.all(timesteps[:-1] >= timesteps[1:])

    def test_ddim_deterministic_sampling(self, ddim_config):
        """Test deterministic DDIM sampling."""
        # Create two models with same seed for deterministic comparison
        rngs1 = nnx.Rngs(default=jax.random.PRNGKey(123))
        rngs2 = nnx.Rngs(default=jax.random.PRNGKey(123))

        model1 = DDIMModel(config=ddim_config, rngs=rngs1)
        model2 = DDIMModel(config=ddim_config, rngs=rngs2)

        # Generate samples with eta=0 (deterministic)
        samples1 = model1.sample(2, steps=20, eta=0.0, rngs=nnx.Rngs(default=jax.random.key(123)))
        samples2 = model2.sample(2, steps=20, eta=0.0, rngs=nnx.Rngs(default=jax.random.key(123)))

        # Should be identical for deterministic sampling with same seed
        assert jnp.allclose(samples1, samples2)

    def test_ddim_stochastic_sampling(self, rngs):
        """Test stochastic DDIM sampling."""
        # Create config with eta=1 for stochastic sampling
        backbone = UNetBackboneConfig(
            name="test_unet_stochastic",
            hidden_dims=(32, 64, 128),
            activation="relu",
            in_channels=3,
            out_channels=3,
            channel_mult=(1, 2, 4),
            num_res_blocks=2,
        )
        noise_schedule = NoiseScheduleConfig(
            name="test_schedule_stochastic",
            num_timesteps=1000,
            schedule_type="linear",
            beta_start=0.0001,
            beta_end=0.02,
        )
        config = DDIMConfig(
            name="test_ddim_stochastic",
            backbone=backbone,
            noise_schedule=noise_schedule,
            input_shape=(32, 32, 3),  # (H, W, C) format - JAX convention
            eta=1.0,  # Stochastic sampling (equivalent to DDPM)
            num_inference_steps=50,
            skip_type="uniform",
        )
        model = DDIMModel(config=config, rngs=rngs)

        # Generate samples
        samples = model.sample(2, steps=20, rngs=rngs)

        assert samples.shape == (2, 32, 32, 3)
        # Check samples are in reasonable range
        assert jnp.all(jnp.isfinite(samples))

    def test_ddim_vs_ddpm_compatibility(self, rngs):
        """Test that DDIM with eta=1 behaves like DDPM."""
        # Create config with eta=1
        backbone = UNetBackboneConfig(
            name="test_unet_compat",
            hidden_dims=(32, 64, 128),
            activation="relu",
            in_channels=3,
            out_channels=3,
            channel_mult=(1, 2, 4),
            num_res_blocks=2,
        )
        noise_schedule = NoiseScheduleConfig(
            name="test_schedule_compat",
            num_timesteps=1000,
            schedule_type="linear",
            beta_start=0.0001,
            beta_end=0.02,
        )
        config = DDIMConfig(
            name="test_ddim_compat",
            backbone=backbone,
            noise_schedule=noise_schedule,
            input_shape=(32, 32, 3),  # (H, W, C) format - JAX convention
            eta=1.0,
            num_inference_steps=50,
            skip_type="uniform",
        )
        model = DDIMModel(config=config, rngs=rngs)

        # Sample with DDIM eta=1 (should be similar to DDPM)
        samples_ddim = model.sample(2, scheduler="ddim", steps=50, rngs=rngs)

        # Sample with DDPM
        samples_ddpm = model.sample(2, scheduler="ddpm", steps=50, rngs=rngs)

        # Both should produce valid samples
        assert samples_ddim.shape == samples_ddpm.shape
        assert jnp.all(jnp.isfinite(samples_ddim))
        assert jnp.all(jnp.isfinite(samples_ddpm))

    def test_ddim_reverse_process(self, ddim_config, rngs):
        """Test DDIM reverse process (encoding).

        Following industry-standard testing patterns (huggingface/diffusers):
        - Test shape preservation
        - Test finite values
        - Test that transformation occurred (output != input)
        - Note: variance comparisons require trained models and aren't reliable for unit tests
        """
        model = DDIMModel(config=ddim_config, rngs=rngs)

        # Create a clean image
        key = jax.random.PRNGKey(42)
        x0 = jax.random.normal(key, (2, 32, 32, 3))
        x0 = jnp.clip(x0, -1.0, 1.0)

        # Encode to noise - rngs stored at init, not passed here
        encoded = model.ddim_reverse(x0, ddim_steps=50)

        # Shape preservation
        assert encoded.shape == x0.shape

        # All values should be finite
        assert jnp.all(jnp.isfinite(encoded))

        # Transformation should have occurred (output differs from input)
        assert not jnp.allclose(encoded, x0)

    def test_sample_runs_ddim_with_the_configured_steps_and_eta(self, ddim_config):
        """By default, sample(...) runs DDIM with the configured steps and eta."""
        model_generate = DDIMModel(config=ddim_config, rngs=nnx.Rngs(default=jax.random.PRNGKey(7)))
        model_ddim = DDIMModel(config=ddim_config, rngs=nnx.Rngs(default=jax.random.PRNGKey(7)))

        generated = model_generate.sample(n_samples=2, rngs=nnx.Rngs(default=jax.random.key(7)))
        direct_ddim = model_ddim.sample(
            2,
            steps=model_ddim.ddim_steps,
            eta=model_ddim.eta,
            rngs=nnx.Rngs(default=jax.random.key(7)),
        )

        assert generated.shape == direct_ddim.shape
        assert jnp.allclose(generated, direct_ddim)

    def test_sample_accepts_rng_override(self, ddim_config):
        """DDIM sample(...) draws from the rngs given at the call."""
        model_generate = DDIMModel(
            config=ddim_config, rngs=nnx.Rngs(default=jax.random.PRNGKey(11))
        )
        model_ddim = DDIMModel(config=ddim_config, rngs=nnx.Rngs(default=jax.random.PRNGKey(11)))

        generated = model_generate.sample(
            n_samples=2,
            rngs=nnx.Rngs(default=jax.random.PRNGKey(99)),
        )
        direct_ddim = model_ddim.sample(
            2,
            steps=model_ddim.ddim_steps,
            eta=model_ddim.eta,
            rngs=nnx.Rngs(default=jax.random.PRNGKey(99)),
        )

        assert generated.shape == direct_ddim.shape
        assert jnp.allclose(generated, direct_ddim)

    def test_ddim_different_step_counts(self, ddim_config, rngs):
        """Test DDIM with different numbers of sampling steps."""
        model = DDIMModel(config=ddim_config, rngs=rngs)

        for steps in [10, 25, 50, 100]:
            samples = model.sample(1, steps=steps, rngs=rngs)
            assert samples.shape == (1, 32, 32, 3)
            assert jnp.all(jnp.isfinite(samples))

    def test_ddim_forward_and_reverse_steps_avoid_early_timestep_cancellation(
        self, ddim_config, rngs
    ) -> None:
        """DDIM forward/reverse steps use precomputed complements instead of 1 - alpha_t."""
        model = DDIMModel(config=ddim_config, rngs=rngs)
        x_t = jax.random.normal(jax.random.key(1), (2, 32, 32, 3), dtype=jnp.float32)
        pred_eps = jax.random.normal(jax.random.key(2), x_t.shape, dtype=jnp.float32)
        t0 = jnp.zeros((2,), dtype=jnp.int32)
        t1 = jnp.ones((2,), dtype=jnp.int32)

        step_f32 = model._ddim_step(x_t, t1, t0, pred_eps, eta=0.0)
        rev_f32 = model._ddim_reverse_step(x_t, t0, t1, pred_eps)

        betas_64 = np.linspace(
            ddim_config.noise_schedule.beta_start,
            ddim_config.noise_schedule.beta_end,
            ddim_config.noise_schedule.num_timesteps,
            dtype=np.float64,
        )
        alphas_cumprod_64 = np.cumprod(1.0 - betas_64)
        one_minus_64 = 1.0 - alphas_cumprod_64
        x_64 = np.asarray(x_t, dtype=np.float64)
        eps_64 = np.asarray(pred_eps, dtype=np.float64)

        x0_from_t1 = (x_64 - np.sqrt(one_minus_64[1]) * eps_64) / np.sqrt(alphas_cumprod_64[1])
        expected_step = (
            np.sqrt(alphas_cumprod_64[0]) * x0_from_t1 + np.sqrt(one_minus_64[0]) * eps_64
        )
        assert_forward_error(
            step_f32,
            expected_step,
            condition=2.0,
            what="DDIM deterministic forward step t=1->0",
        )

        x0_from_t0 = (x_64 - np.sqrt(one_minus_64[0]) * eps_64) / np.sqrt(alphas_cumprod_64[0])
        expected_rev = (
            np.sqrt(alphas_cumprod_64[1]) * x0_from_t0 + np.sqrt(one_minus_64[1]) * eps_64
        )
        assert_forward_error(
            rev_f32,
            expected_rev,
            condition=2.0,
            what="DDIM reverse encoding step t=0->1",
        )

        # Exercise eta=1.0 (ratio_prev, ratio_step, dir_radicand, sigma_t) at t=1->0 via DDIMStep.
        step_key = jax.random.key(3)
        stepper = DDIMStep(noise_schedule=model.noise_schedule, eta=1.0)
        info = StepInfo(step=jnp.int32(0), time=t1, next_time=t0, key=step_key)
        next_info = StepInfo(step=jnp.int32(1), time=t0, next_time=t0, key=step_key)
        stoch_f32 = stepper.update(pred_eps, DiffusionStep(xt=x_t, step_info=info), next_info).xt
        stoch_det_part_f32 = stepper.finalize(
            pred_eps, DiffusionStep(xt=x_t, step_info=info), next_info
        ).xt
        noise_64 = np.asarray(
            sample_batch_normal(step_key, x_t.shape, dtype=jnp.float32), dtype=np.float64
        )
        ratio_prev_64 = one_minus_64[0] / one_minus_64[1]
        ratio_step_64 = (one_minus_64[1] - one_minus_64[0]) / alphas_cumprod_64[0]
        sigma_t_64 = np.sqrt(ratio_prev_64 * ratio_step_64)
        dir_coeff_64 = np.sqrt(max(one_minus_64[0] - sigma_t_64**2, 0.0))
        expected_stoch_det = np.sqrt(alphas_cumprod_64[0]) * x0_from_t1 + dir_coeff_64 * eps_64
        expected_stoch = expected_stoch_det + sigma_t_64 * noise_64
        assert_forward_error(
            stoch_det_part_f32,
            expected_stoch_det,
            condition=4.0,
            what="DDIM stochastic direction term (eta=1.0, t=1->0)",
        )
        assert_forward_error(
            stoch_f32,
            expected_stoch,
            condition=4.0,
            what="DDIM stochastic forward step (eta=1.0, t=1->0)",
        )
        assert_forward_error(
            stoch_f32 - stoch_det_part_f32,
            sigma_t_64 * noise_64,
            condition=8.0,
            what="DDIM posterior noise scale sigma_t * z (eta=1.0, t=1->0)",
        )

    def test_ddim_high_timestep_eta_one_avoids_dir_coeff_cancellation(
        self, ddim_config, rngs
    ) -> None:
        """At t=999->998 with eta=1.0 on a cosine schedule, dir_coeff stays accurate in float32."""
        cosine_schedule = replace(
            ddim_config.noise_schedule,
            schedule_type="cosine",
            num_timesteps=1000,
        )
        cosine_cfg = replace(ddim_config, noise_schedule=cosine_schedule)
        model = DDIMModel(config=cosine_cfg, rngs=rngs)

        x_t = jax.random.normal(jax.random.key(11), (2, 32, 32, 3), dtype=jnp.float32)
        pred_eps = jax.random.normal(jax.random.key(12), x_t.shape, dtype=jnp.float32)
        t_cur = jnp.full((2,), 999, dtype=jnp.int32)
        t_prev = jnp.full((2,), 998, dtype=jnp.int32)

        step_key = jax.random.key(13)
        stepper_stoch = DDIMStep(noise_schedule=model.noise_schedule, eta=1.0)
        stepper_det = DDIMStep(noise_schedule=model.noise_schedule, eta=0.0)
        info = StepInfo(step=jnp.int32(0), time=t_cur, next_time=t_prev, key=step_key)
        next_info = StepInfo(step=jnp.int32(1), time=t_prev, next_time=t_prev, key=step_key)
        det_part_f32 = stepper_stoch.finalize(
            pred_eps, DiffusionStep(xt=x_t, step_info=info), next_info
        ).xt
        full_f32 = stepper_stoch.update(
            pred_eps, DiffusionStep(xt=x_t, step_info=info), next_info
        ).xt

        betas_64 = model.noise_schedule._compute_betas(
            cosine_schedule.beta_start,
            cosine_schedule.beta_end,
            cosine_schedule.num_timesteps,
        )
        alphas_64 = np.cumprod(1.0 - betas_64)
        oma_64 = 1.0 - alphas_64
        x_64 = np.asarray(x_t, dtype=np.float64)
        eps_64 = np.asarray(pred_eps, dtype=np.float64)
        x0_64 = (x_64 - np.sqrt(oma_64[999]) * eps_64) / np.sqrt(alphas_64[999])
        dir_64 = np.sqrt(
            oma_64[998] * (alphas_64[999] / alphas_64[998]) * (oma_64[998] / oma_64[999])
        )
        sigma_64 = np.sqrt(
            (oma_64[998] / oma_64[999]) * ((alphas_64[998] - alphas_64[999]) / alphas_64[998])
        )
        expected_det = np.sqrt(alphas_64[998]) * x0_64 + dir_64 * eps_64
        noise_64 = np.asarray(
            sample_batch_normal(step_key, x_t.shape, dtype=jnp.float32), dtype=np.float64
        )
        assert_forward_error(
            det_part_f32,
            expected_det,
            condition=2.0,
            what="DDIM high-timestep deterministic direction (cosine, eta=1.0, t=999->998)",
        )
        assert_forward_error(
            full_f32 - det_part_f32,
            sigma_64 * noise_64,
            condition=2.0,
            what="DDIM high-timestep noise scale sigma_t * z (cosine, eta=1.0, t=999->998)",
        )

        # Deterministic fast path (eta=0.0) matches float64 ODE transition including terminal
        # t_prev=-1, ignores live step_key, and yields exact reverse-mode grads w.r.t. (x_t, eps).
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            ode_f32 = stepper_det.update(
                pred_eps, DiffusionStep(xt=x_t, step_info=info), next_info
            ).xt
            t_zero = jnp.zeros((2,), dtype=jnp.int32)
            t_term = jnp.full((2,), -1, dtype=jnp.int32)
            info_term = StepInfo(step=jnp.int32(0), time=t_zero, next_time=t_term, key=step_key)
            next_term = StepInfo(step=jnp.int32(1), time=t_term, next_time=t_term, key=step_key)
            term_f32 = stepper_det.finalize(
                pred_eps, DiffusionStep(xt=x_t, step_info=info_term), next_term
            ).xt
            grad_term_x, grad_term_eps = jax.grad(
                lambda x, eps: jnp.sum(
                    stepper_det.finalize(
                        eps, DiffusionStep(xt=x, step_info=info_term), next_term
                    ).xt
                ),
                argnums=(0, 1),
            )(x_t, pred_eps)
            grad_stoch_x, grad_stoch_eps = jax.grad(
                lambda x, eps: jnp.sum(
                    stepper_stoch.update(eps, DiffusionStep(xt=x, step_info=info), next_info).xt
                ),
                argnums=(0, 1),
            )(x_t, pred_eps)
        expected_ode = np.sqrt(alphas_64[998]) * x0_64 + np.sqrt(oma_64[998]) * eps_64
        assert_forward_error(
            ode_f32,
            expected_ode,
            condition=2.0,
            what="DDIM deterministic ODE fast path (cosine, eta=0.0, t=999->998)",
        )
        expected_term = (x_64 - np.sqrt(oma_64[0]) * eps_64) / np.sqrt(alphas_64[0])
        assert_forward_error(
            term_f32,
            expected_term,
            condition=2.0,
            what="DDIM deterministic terminal transition (cosine, eta=0.0, t=0->-1)",
        )
        expected_grad_term_x = np.full(x_t.shape, 1.0 / np.sqrt(alphas_64[0]), dtype=np.float64)
        expected_grad_term_eps = np.full(
            x_t.shape, -np.sqrt(oma_64[0] / alphas_64[0]), dtype=np.float64
        )
        assert_forward_error(
            grad_term_x,
            expected_grad_term_x,
            condition=2.0,
            what="DDIM deterministic terminal d/dx_t (eta=0.0, t=0->-1)",
        )
        assert_forward_error(
            grad_term_eps,
            expected_grad_term_eps,
            condition=2.0,
            what="DDIM deterministic terminal d/dpred_eps (eta=0.0, t=0->-1)",
        )
        expected_grad_stoch_x = np.full(
            x_t.shape, np.sqrt(alphas_64[998] / alphas_64[999]), dtype=np.float64
        )
        expected_grad_stoch_eps = np.full(
            x_t.shape,
            dir_64 - np.sqrt(alphas_64[998] * oma_64[999] / alphas_64[999]),
            dtype=np.float64,
        )
        assert_forward_error(
            grad_stoch_x,
            expected_grad_stoch_x,
            condition=2.0,
            what="DDIM stochastic d/dx_t (eta=1.0, t=999->998)",
        )
        assert_forward_error(
            grad_stoch_eps,
            expected_grad_stoch_eps,
            condition=4.0,
            what="DDIM stochastic d/dpred_eps (eta=1.0, t=999->998)",
        )
