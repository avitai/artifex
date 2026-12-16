"""TDD tests for Diffusion-specific trainer.

These tests define the expected behavior for diffusion model training based on
advanced techniques (2024-2025):
- Prediction types (epsilon, v-prediction, x-prediction)
- Timestep sampling strategies (uniform, logit-normal, mode)
- Loss weighting (uniform, SNR, min-SNR, EDM)
- EMA model updates

References:
    - DDPM: https://arxiv.org/abs/2006.11239
    - v-prediction: https://arxiv.org/abs/2202.00512
    - min-SNR: https://arxiv.org/abs/2303.09556
    - EDM: https://arxiv.org/abs/2206.00364
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule, NoiseSchedule


# =============================================================================
# Test Fixtures
# =============================================================================


class SimpleDiffusionModel(nnx.Module):
    """Simple diffusion model for testing trainer functionality."""

    def __init__(self, dim: int = 16, *, rngs: nnx.Rngs):
        super().__init__()
        self.fc1 = nnx.Linear(dim, 32, rngs=rngs)
        self.time_embed = nnx.Linear(1, 32, rngs=rngs)
        self.fc2 = nnx.Linear(32, dim, rngs=rngs)

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        # Simple architecture: concat time embedding with features
        h = nnx.relu(self.fc1(x))
        t_embed = nnx.relu(self.time_embed(t[:, None].astype(jnp.float32)))
        h = h + t_embed
        return self.fc2(h)


def _float64_schedule(schedule: NoiseSchedule) -> tuple[np.ndarray, np.ndarray]:
    """Return ``alphas_cumprod`` and its complement in float64, derived from the betas."""
    log_alphas_cumprod = np.cumsum(np.log1p(-np.asarray(schedule.betas, dtype=np.float64)))
    return np.exp(log_alphas_cumprod), -np.expm1(log_alphas_cumprod)


@pytest.fixture
def diffusion_model() -> SimpleDiffusionModel:
    """Create a simple diffusion model for testing."""
    return SimpleDiffusionModel(rngs=nnx.Rngs(0))


@pytest.fixture
def noise_schedule() -> NoiseSchedule:
    """Return the linear schedule of DDPM."""
    return create_noise_schedule(NoiseScheduleConfig(name="linear", schedule_type="linear"))


@pytest.fixture
def sample_batch() -> dict[str, jax.Array]:
    """Create a sample batch for testing."""
    return {"image": jax.random.normal(jax.random.key(0), (8, 16))}


@pytest.fixture
def rng_key() -> jax.Array:
    """Create PRNG key for testing."""
    return jax.random.key(42)


# =============================================================================
# DiffusionTrainingConfig Tests
# =============================================================================


class TestDiffusionTrainingConfig:
    """Tests for DiffusionTrainingConfig dataclass."""

    def test_config_exists(self) -> None:
        """DiffusionTrainingConfig should be importable."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        assert DiffusionTrainingConfig is not None

    def test_config_default_values(self) -> None:
        """DiffusionTrainingConfig should have SOTA defaults."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig()
        # 2025 SOTA defaults
        assert config.prediction_type == "epsilon"
        assert config.timestep_sampling == "uniform"
        assert config.loss_weighting == "uniform"
        assert config.snr_gamma == 5.0
        assert config.ema_decay == 0.9999
        assert config.ema_update_every == 10

    def test_config_custom_values(self) -> None:
        """DiffusionTrainingConfig should accept custom values."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(
            prediction_type="v",
            timestep_sampling="logit_normal",
            loss_weighting="min_snr",
            snr_gamma=3.0,
            ema_decay=0.999,
        )
        assert config.prediction_type == "v"
        assert config.timestep_sampling == "logit_normal"
        assert config.loss_weighting == "min_snr"
        assert config.snr_gamma == 3.0
        assert config.ema_decay == 0.999

    def test_config_all_prediction_types(self) -> None:
        """DiffusionTrainingConfig should support all prediction types."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        for pred_type in ["epsilon", "v", "x0"]:
            config = DiffusionTrainingConfig(prediction_type=pred_type)
            assert config.prediction_type == pred_type

    def test_config_all_timestep_sampling(self) -> None:
        """DiffusionTrainingConfig should support all timestep sampling strategies."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        for sampling in ["uniform", "logit_normal", "mode"]:
            config = DiffusionTrainingConfig(timestep_sampling=sampling)
            assert config.timestep_sampling == sampling

    @pytest.mark.parametrize("option", ["prediction_type", "timestep_sampling", "loss_weighting"])
    def test_config_refuses_unknown_options(self, option: str) -> None:
        """An option outside the vocabulary is an error, not the default behaviour."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        with pytest.raises(ValueError, match=option):
            DiffusionTrainingConfig(**{option: "unknown"})

    @pytest.mark.parametrize("option", ["snr_gamma", "sigma_data"])
    def test_config_refuses_non_positive_scales(self, option: str) -> None:
        """Both scales divide or bound a positive weight."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        with pytest.raises(ValueError, match=option):
            DiffusionTrainingConfig(**{option: 0.0})

    def test_config_all_loss_weighting(self) -> None:
        """DiffusionTrainingConfig should support all loss weighting schemes."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainingConfig,
        )

        for weighting in ["uniform", "snr", "min_snr", "edm"]:
            config = DiffusionTrainingConfig(loss_weighting=weighting)
            assert config.loss_weighting == weighting


# =============================================================================
# Timestep Sampling Tests
# =============================================================================


class TestTimestepSampling:
    """Tests for timestep sampling strategies."""

    def test_uniform_sampling_range(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
        rng_key: jax.Array,
    ) -> None:
        """Uniform sampling should return timesteps in valid range."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(timestep_sampling="uniform")
        trainer = DiffusionTrainer(noise_schedule, config)

        t = trainer.sample_timesteps(100, rng_key)

        assert t.shape == (100,)
        assert jnp.all(t >= 0)
        assert jnp.all(t < noise_schedule.num_timesteps)

    def test_logit_normal_sampling_range(
        self,
        noise_schedule: NoiseSchedule,
        rng_key: jax.Array,
    ) -> None:
        """Logit-normal sampling should return timesteps in valid range."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(timestep_sampling="logit_normal")
        trainer = DiffusionTrainer(noise_schedule, config)

        t = trainer.sample_timesteps(100, rng_key)

        assert t.shape == (100,)
        assert jnp.all(t >= 0)
        assert jnp.all(t < noise_schedule.num_timesteps)

    def test_logit_normal_favors_middle_timesteps(
        self,
        noise_schedule: NoiseSchedule,
        rng_key: jax.Array,
    ) -> None:
        """Logit-normal should favor middle timesteps over edges."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(timestep_sampling="logit_normal")
        trainer = DiffusionTrainer(noise_schedule, config)

        # Sample many timesteps
        t = trainer.sample_timesteps(10000, rng_key)

        # Count samples in middle vs edges
        mid = noise_schedule.num_timesteps // 2
        mid_range = noise_schedule.num_timesteps // 4
        mid_count = jnp.sum((t > mid - mid_range) & (t < mid + mid_range))
        edge_count = jnp.sum((t < mid_range) | (t > noise_schedule.num_timesteps - mid_range))

        # Middle should have more samples than edges
        assert mid_count > edge_count

    def test_mode_sampling_range(
        self,
        noise_schedule: NoiseSchedule,
        rng_key: jax.Array,
    ) -> None:
        """Mode sampling should return timesteps in valid range."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(timestep_sampling="mode")
        trainer = DiffusionTrainer(noise_schedule, config)

        t = trainer.sample_timesteps(100, rng_key)

        assert t.shape == (100,)
        assert jnp.all(t >= 0)
        assert jnp.all(t < noise_schedule.num_timesteps)


# =============================================================================
# Loss Weighting Tests
# =============================================================================


class TestLossWeighting:
    """Tests for loss weighting schemes."""

    def test_uniform_weighting_returns_ones(
        self,
        noise_schedule: NoiseSchedule,
    ) -> None:
        """Uniform weighting should return ones for all timesteps."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(loss_weighting="uniform")
        trainer = DiffusionTrainer(noise_schedule, config)

        t = jnp.array([0, 100, 500, 900, 999])
        weights = trainer.get_loss_weight(t)

        assert jnp.allclose(weights, 1.0)

    def test_snr_weighting_decreases_with_noise(
        self,
        noise_schedule: NoiseSchedule,
    ) -> None:
        """SNR weighting should decrease as noise increases (higher timesteps)."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(prediction_type="x0", loss_weighting="snr")
        trainer = DiffusionTrainer(noise_schedule, config)

        t_low = jnp.array([10])  # Low noise
        t_high = jnp.array([900])  # High noise

        weight_low = trainer.get_loss_weight(t_low)
        weight_high = trainer.get_loss_weight(t_high)

        # SNR is higher at low noise, so weight should be higher
        assert weight_low > weight_high

    def test_min_snr_clamps_high_snr(
        self,
        noise_schedule: NoiseSchedule,
    ) -> None:
        """Min-SNR weighting should clamp weights at high SNR (low noise)."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(loss_weighting="min_snr", snr_gamma=5.0)
        trainer = DiffusionTrainer(noise_schedule, config)

        # At very low noise (high SNR), min-SNR should clamp
        t_low_noise = jnp.array([10])
        weight = trainer.get_loss_weight(t_low_noise)

        # Weight should be <= 1.0 due to clamping
        assert weight[0] <= 1.0

    def test_min_snr_preserves_low_snr(
        self,
        noise_schedule: NoiseSchedule,
    ) -> None:
        """Min-SNR weighting should preserve weights at low SNR (high noise)."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(loss_weighting="min_snr", snr_gamma=5.0)
        trainer = DiffusionTrainer(noise_schedule, config)

        # At high noise (low SNR < gamma), weight should be ~1
        t_high_noise = jnp.array([900])
        weight = trainer.get_loss_weight(t_high_noise)

        # Weight should be close to 1.0
        assert weight[0] > 0.5  # Should be reasonably close to 1

    @pytest.mark.parametrize("prediction_type", ["epsilon", "x0", "v"])
    @pytest.mark.parametrize("weighting", ["snr", "min_snr", "edm"])
    def test_weights_match_the_published_formulas_at_every_timestep(
        self,
        noise_schedule: NoiseSchedule,
        weighting: Literal["snr", "min_snr", "edm"],
        prediction_type: Literal["epsilon", "x0", "v"],
    ) -> None:
        """Each weight is its clean-data form over ``SNR`` for noise and ``SNR + 1`` for velocity.

        Hang et al. (2023), sections 3.4 and 4.2, give the two SNR weights and the divisors;
        Karras et al. (2022), table 1, give the EDM weight with ``sigma**2 = 1 / SNR``. A relative
        change of the ratio changes every weight by at most as much, and the ratio has two inputs,
        so the condition number is at most two.
        """
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(
            prediction_type=prediction_type, loss_weighting=weighting, sigma_data=0.5
        )
        trainer = DiffusionTrainer(noise_schedule, config)
        alphas_cumprod, one_minus = _float64_schedule(noise_schedule)
        snr = alphas_cumprod / one_minus
        sigma = np.sqrt(one_minus / alphas_cumprod)
        clean_data_weight = {
            "snr": snr,
            "min_snr": np.minimum(snr, config.snr_gamma),
            "edm": (sigma**2 + 0.5**2) / (sigma * 0.5) ** 2,
        }[weighting]
        expected = clean_data_weight / {"epsilon": snr, "x0": 1.0, "v": snr + 1.0}[prediction_type]

        weights = np.asarray(
            jax.jit(trainer.get_loss_weight)(jnp.arange(noise_schedule.num_timesteps))
        )

        for step, (weight, reference) in enumerate(zip(weights, expected, strict=True)):
            assert_forward_error(
                weight,
                reference,
                condition=2.0,
                what=f"{weighting} weight of {prediction_type} at {step}",
            )


# =============================================================================
# Prediction Target Tests
# =============================================================================


class TestPredictionTargets:
    """Tests for prediction target computation."""

    def test_epsilon_target_is_noise(
        self,
        noise_schedule: NoiseSchedule,
        rng_key: jax.Array,
    ) -> None:
        """Epsilon prediction target should be the added noise."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(prediction_type="epsilon")
        trainer = DiffusionTrainer(noise_schedule, config)

        x0 = jnp.ones((2, 16))
        noise = jax.random.normal(rng_key, x0.shape)
        t = jnp.array([500, 500])

        target = trainer.compute_target(x0, noise, t)

        assert jnp.allclose(target, noise)

    @pytest.mark.parametrize(("x0_scale", "noise_scale"), [(1.0, 0.0), (0.0, 1.0), (-1.0, 1.0)])
    def test_v_prediction_target_matches_float64_at_every_timestep(
        self,
        noise_schedule: NoiseSchedule,
        x0_scale: float,
        noise_scale: float,
    ) -> None:
        """The velocity is ``sqrt(alpha) * noise - sqrt(1 - alpha) * x0`` to float32 accuracy.

        The two terms never have opposite signs here, so the sum does not cancel and its relative
        condition number is at most two, one for each factor of a term.
        """
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        trainer = DiffusionTrainer(noise_schedule, DiffusionTrainingConfig(prediction_type="v"))
        steps = jnp.arange(noise_schedule.num_timesteps)
        ones = jnp.ones((noise_schedule.num_timesteps, 2, 3))
        alphas_cumprod, one_minus = _float64_schedule(noise_schedule)
        expected = np.sqrt(alphas_cumprod) * noise_scale - np.sqrt(one_minus) * x0_scale

        target = np.asarray(trainer.compute_target(x0_scale * ones, noise_scale * ones, steps))

        assert target.shape == ones.shape
        for step in range(noise_schedule.num_timesteps):
            assert_forward_error(
                target[step],
                np.full((2, 3), expected[step]),
                condition=2.0,
                what=f"velocity at {step}",
            )

    def test_x_start_target_is_original(
        self,
        noise_schedule: NoiseSchedule,
        rng_key: jax.Array,
    ) -> None:
        """X-start prediction target should be the original clean data."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(prediction_type="x0")
        trainer = DiffusionTrainer(noise_schedule, config)

        x0 = jnp.ones((2, 16)) * 0.5
        noise = jax.random.normal(rng_key, x0.shape)
        t = jnp.array([500, 500])

        target = trainer.compute_target(x0, noise, t)

        assert jnp.allclose(target, x0)


# =============================================================================
# Loss Computation Tests
# =============================================================================


class TestDiffusionLossComputation:
    """Tests for diffusion loss computation."""

    def test_compute_loss_returns_scalar(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
        sample_batch: dict,
        rng_key: jax.Array,
    ) -> None:
        """compute_loss should return scalar loss."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig()
        trainer = DiffusionTrainer(noise_schedule, config)

        loss, _ = trainer.compute_loss(diffusion_model, sample_batch, rng_key)

        assert loss.shape == ()
        assert jnp.isfinite(loss)

    def test_compute_loss_refuses_a_model_with_another_prediction_type(
        self,
        noise_schedule: NoiseSchedule,
        sample_batch: dict,
        rng_key: jax.Array,
    ) -> None:
        """A model that reads its output as noise cannot be trained to predict the velocity."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        model = SimpleDiffusionModel(rngs=nnx.Rngs(0))
        model.config = SimpleNamespace(prediction_type="epsilon")
        trainer = DiffusionTrainer(noise_schedule, DiffusionTrainingConfig(prediction_type="v"))

        with pytest.raises(ValueError, match="disagrees with model.config.prediction_type"):
            trainer.compute_loss(model, sample_batch, rng_key)

    def test_compute_loss_returns_metrics(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
        sample_batch: dict,
        rng_key: jax.Array,
    ) -> None:
        """compute_loss should return loss and metrics dict."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig()
        trainer = DiffusionTrainer(noise_schedule, config)

        _, metrics = trainer.compute_loss(diffusion_model, sample_batch, rng_key)

        assert "loss" in metrics
        assert "loss_unweighted" in metrics


# =============================================================================
# Training Step Tests
# =============================================================================


class TestDiffusionTrainStep:
    """Tests for diffusion training step."""

    def test_train_step_updates_model(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
        sample_batch: dict,
        rng_key: jax.Array,
    ) -> None:
        """train_step should update model parameters."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig()
        optimizer = nnx.Optimizer(diffusion_model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = DiffusionTrainer(noise_schedule, config)

        # Get initial params
        initial_params = nnx.state(diffusion_model, nnx.Param)
        initial_fc1_kernel = initial_params["fc1"]["kernel"][...].copy()

        # Run train step with new signature
        trainer.train_step(diffusion_model, optimizer, sample_batch, rng_key)

        # Get updated params
        updated_params = nnx.state(diffusion_model, nnx.Param)
        updated_fc1_kernel = updated_params["fc1"]["kernel"][...]

        # Params should have changed
        assert not jnp.allclose(initial_fc1_kernel, updated_fc1_kernel)

    def test_train_step_returns_metrics(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
        sample_batch: dict,
        rng_key: jax.Array,
    ) -> None:
        """train_step should return loss and metrics."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig()
        optimizer = nnx.Optimizer(diffusion_model, optax.adam(1e-4), wrt=nnx.Param)
        trainer = DiffusionTrainer(noise_schedule, config)

        loss, metrics = trainer.train_step(diffusion_model, optimizer, sample_batch, rng_key)

        assert isinstance(loss, jax.Array)
        assert "loss" in metrics


# =============================================================================
# EMA Tests
# =============================================================================


class TestEMAUpdates:
    """Tests for EMA model updates."""

    def test_ema_initialized_on_first_update(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
    ) -> None:
        """EMA params should be initialized on first update call."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(ema_update_every=1)
        trainer = DiffusionTrainer(noise_schedule, config)

        assert trainer._ema_params is None

        # EMA now takes model as argument
        trainer.update_ema(diffusion_model)

        assert trainer._ema_params is not None

    def test_ema_respects_update_frequency(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
    ) -> None:
        """EMA should only update every N steps."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig(ema_update_every=5)
        trainer = DiffusionTrainer(noise_schedule, config)

        # First 4 calls shouldn't initialize EMA
        for _ in range(4):
            trainer.update_ema(diffusion_model)
        assert trainer._ema_params is None

        # 5th call should initialize
        trainer.update_ema(diffusion_model)
        assert trainer._ema_params is not None


# =============================================================================
# DRY Integration Tests
# =============================================================================


class TestDiffusionDRYIntegration:
    """Tests for DRY integration with base Trainer."""

    def test_create_loss_fn_signature(
        self,
        diffusion_model: SimpleDiffusionModel,
        noise_schedule: NoiseSchedule,
        sample_batch: dict,
        rng_key: jax.Array,
    ) -> None:
        """DiffusionTrainer should provide loss_fn compatible with base Trainer."""
        from artifex.generative_models.training.trainers.diffusion_trainer import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        config = DiffusionTrainingConfig()
        trainer = DiffusionTrainer(noise_schedule, config)

        # Should be able to create a loss function for the base Trainer
        loss_fn = trainer.create_loss_fn()

        # Loss function should have correct signature: (model, batch, rng, step)
        loss, metrics = loss_fn(diffusion_model, sample_batch, rng_key, jnp.array(0))

        assert isinstance(loss, jax.Array)
        assert "loss" in metrics


# =============================================================================
# Module Exports Tests
# =============================================================================


class TestDiffusionTrainerExports:
    """Tests for Diffusion trainer exports."""

    def test_exports_from_trainers_init(self) -> None:
        """Diffusion trainer classes should be exported from trainers __init__."""
        from artifex.generative_models.training.trainers import (
            DiffusionTrainer,
            DiffusionTrainingConfig,
        )

        assert DiffusionTrainer is not None
        assert DiffusionTrainingConfig is not None
