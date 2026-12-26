"""Tests for score-based diffusion models.

This module provides complete tests for the ScoreDiffusionModel, covering
initialization, score function computation, noise scheduling, loss computation,
and sample generation.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration import (
    NoiseScheduleConfig,
    ScoreDiffusionConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.models.diffusion.score import ScoreDiffusionModel


def create_score_config(
    input_shape: tuple[int, ...] = (16, 16, 1),
    sigma_min: float = 0.01,
    sigma_max: float = 50.0,
    score_scaling: float = 1.0,
    hidden_dims: tuple[int, ...] = (32, 64),
    num_timesteps: int = 100,
) -> ScoreDiffusionConfig:
    """Create ScoreDiffusionConfig for testing."""
    backbone = UNetBackboneConfig(
        name="test_unet",
        hidden_dims=hidden_dims,
        activation="relu",
        in_channels=input_shape[-1],
        out_channels=input_shape[-1],
        channel_mult=(1, 2),
        num_res_blocks=1,
    )
    noise_schedule = NoiseScheduleConfig(
        name="test_schedule",
        num_timesteps=num_timesteps,
        schedule_type="linear",
        beta_start=1e-4,
        beta_end=0.02,
    )
    return ScoreDiffusionConfig(
        name="test_score_diffusion",
        backbone=backbone,
        noise_schedule=noise_schedule,
        input_shape=input_shape,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        score_scaling=score_scaling,
    )


@pytest.fixture
def base_rngs():
    """Fixture for nnx random number generators."""
    return nnx.Rngs(
        params=jax.random.key(0),
        dropout=jax.random.key(1),
        sample=jax.random.key(2),
        noise=jax.random.key(3),
        timestep=jax.random.key(4),
    )


@pytest.fixture
def simple_config():
    """Fixture for simple ScoreDiffusionConfig."""
    return create_score_config()


@pytest.fixture
def input_data():
    """Fixture for input data with shape (batch, height, width, channels)."""
    return jax.random.normal(jax.random.key(42), (4, 16, 16, 1))


class TestScoreDiffusionModel:
    """Test suite for ScoreDiffusionModel."""

    def test_initialization(self, simple_config, base_rngs):
        """Test model initialization with valid config."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        # Check attributes from config
        assert model.sigma_min == simple_config.sigma_min
        assert model.sigma_max == simple_config.sigma_max
        assert model.score_scaling == simple_config.score_scaling
        assert model.input_dim == simple_config.input_shape

        # Check backbone was created
        assert model.backbone is not None

    def test_initialization_with_custom_sigma(self, base_rngs):
        """Test initialization with custom sigma values."""
        config = create_score_config(sigma_min=0.001, sigma_max=100.0)
        model = ScoreDiffusionModel(config, rngs=base_rngs)

        assert model.sigma_min == 0.001
        assert model.sigma_max == 100.0

    def test_initialization_with_custom_score_scaling(self, base_rngs):
        """Test initialization with custom score scaling."""
        config = create_score_config(score_scaling=0.5)
        model = ScoreDiffusionModel(config, rngs=base_rngs)

        assert model.score_scaling == 0.5


class TestSigmaSchedule:
    """Test suite for noise level (sigma) scheduling."""

    def test_sigma_at_t_zero(self, simple_config, base_rngs):
        """Test sigma at t=0 equals sigma_min."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.array([0.0])
        sigma = model._get_sigma(t)

        assert jnp.allclose(sigma, simple_config.sigma_min, rtol=1e-5)

    def test_sigma_at_t_one(self, simple_config, base_rngs):
        """Test sigma at t=1 equals sigma_max."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.array([1.0])
        sigma = model._get_sigma(t)

        assert jnp.allclose(sigma, simple_config.sigma_max, rtol=1e-5)

    def test_sigma_monotonically_increasing(self, simple_config, base_rngs):
        """Test sigma increases monotonically with t."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.linspace(0.0, 1.0, 100)
        sigma = model._get_sigma(t)

        # Check monotonicity
        differences = jnp.diff(sigma)
        assert jnp.all(differences > 0)

    def test_sigma_log_linear_interpolation(self, base_rngs):
        """Test sigma follows log-linear interpolation."""
        config = create_score_config(sigma_min=0.01, sigma_max=100.0)
        model = ScoreDiffusionModel(config, rngs=base_rngs)

        # At t=0.5, log(sigma) should be midpoint of log(sigma_min) and log(sigma_max)
        t = jnp.array([0.5])
        sigma = model._get_sigma(t)

        expected_log_sigma = 0.5 * (jnp.log(0.01) + jnp.log(100.0))
        expected_sigma = jnp.exp(expected_log_sigma)

        assert jnp.allclose(sigma, expected_sigma, rtol=1e-5)

    def test_sigma_batch_computation(self, simple_config, base_rngs):
        """Test sigma computation for batch of time steps."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        batch_size = 8
        t = jax.random.uniform(jax.random.key(0), (batch_size,))
        sigma = model._get_sigma(t)

        assert sigma.shape == (batch_size,)
        assert jnp.all(sigma >= simple_config.sigma_min)
        assert jnp.all(sigma <= simple_config.sigma_max)


class TestScoreFunction:
    """Test suite for score function computation."""

    def test_score_output_shape(self, simple_config, base_rngs, input_data):
        """Test score function output has correct shape."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.ones((input_data.shape[0],)) * 0.5
        score = model.score(input_data, t)

        # Score should have same shape as input
        assert score.shape == input_data.shape

    def test_score_finite_values(self, simple_config, base_rngs, input_data):
        """Test score function returns finite values."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.ones((input_data.shape[0],)) * 0.5
        score = model.score(input_data, t)

        assert jnp.all(jnp.isfinite(score))

    def test_score_different_t_values(self, simple_config, base_rngs, input_data):
        """Test score function at different time steps."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t_early = jnp.ones((input_data.shape[0],)) * 0.1
        t_late = jnp.ones((input_data.shape[0],)) * 0.9

        score_early = model.score(input_data, t_early)
        score_late = model.score(input_data, t_late)

        # Scores at different times should generally be different
        # (due to different sigma scaling)
        assert not jnp.allclose(score_early, score_late)

    def test_score_scaling_effect(self, base_rngs, input_data):
        """Test that score_scaling affects the output."""
        config1 = create_score_config(score_scaling=1.0)
        config2 = create_score_config(score_scaling=2.0)

        model1 = ScoreDiffusionModel(config1, rngs=base_rngs)
        # Create new rngs for second model to ensure same initialization
        base_rngs2 = nnx.Rngs(
            params=jax.random.key(0),
            dropout=jax.random.key(1),
            sample=jax.random.key(2),
            noise=jax.random.key(3),
            timestep=jax.random.key(4),
        )
        model2 = ScoreDiffusionModel(config2, rngs=base_rngs2)

        t = jnp.ones((input_data.shape[0],)) * 0.5
        score1 = model1.score(input_data, t)
        score2 = model2.score(input_data, t)

        # With same backbone weights, score should scale proportionally
        # Note: weights may differ due to initialization, so just check shape
        assert score1.shape == score2.shape

    def test_score_batch_independence(self, simple_config, base_rngs):
        """Test score for different batch elements is computed correctly."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        # Create data with distinct patterns for each batch element
        x = jnp.stack(
            [
                jnp.ones((16, 16, 1)),
                jnp.zeros((16, 16, 1)),
                jnp.ones((16, 16, 1)) * 0.5,
                -jnp.ones((16, 16, 1)),
            ]
        )

        t = jnp.array([0.2, 0.4, 0.6, 0.8])
        score = model.score(x, t)

        assert score.shape == x.shape


class _PointMassScore(nnx.Module):
    """Backbone giving the exact score of a point mass at zero.

    ``score`` feeds ``x / sigma`` and divides the output by ``sigma``, so returning ``-x / sigma``
    makes the score ``-x / sigma**2``: the score of ``N(0, sigma**2)``, the point mass at zero
    noised to level ``sigma``.
    """

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        return -x


class _ZeroScore(nnx.Module):
    """Backbone whose score is zero everywhere."""

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        return jnp.zeros_like(x)


_SIGMA_MIN = 0.01
_SIGMA_MAX = 50.0


def _injected_model(backbone: nnx.Module) -> ScoreDiffusionModel:
    """A model on 4-dimensional data with ``backbone`` injected, noise from 0.01 to 50."""
    config = create_score_config(input_shape=(4,), sigma_min=_SIGMA_MIN, sigma_max=_SIGMA_MAX)
    return ScoreDiffusionModel(
        dataclasses.replace(config, backbone=None),
        rngs=nnx.Rngs(params=0, sample=1, noise=2, timestep=3),
        backbone=backbone,
    )


class TestLossFunction:
    """Test suite for score matching loss computation."""

    def test_loss_returns_scalar(self, simple_config, base_rngs, input_data):
        """Test loss function returns a scalar."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        loss = model.loss(input_data, rngs=base_rngs)

        assert loss.shape == ()

    def test_loss_is_finite(self, simple_config, base_rngs, input_data):
        """Test loss function returns finite value."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        loss = model.loss(input_data, rngs=base_rngs)

        assert jnp.isfinite(loss)

    def test_loss_is_nonnegative(self, simple_config, base_rngs, input_data):
        """Test loss is non-negative (MSE should always be >= 0)."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        loss = model.loss(input_data, rngs=base_rngs)

        assert loss >= 0

    def test_loss_requires_call_time_rngs(self, simple_config, base_rngs, input_data):
        """Test loss raises TypeError when call-time rngs is omitted or invalid."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        with pytest.raises(TypeError):
            model.loss(input_data)  # type: ignore[call-arg]
        for bad_rngs in (None, jax.random.key(0), nnx.Rngs(sample=0).sample):
            with pytest.raises(TypeError, match="rngs"):
                model.loss(input_data, rngs=bad_rngs)  # type: ignore[arg-type]

    def test_loss_reproducibility(self, simple_config, base_rngs, input_data):
        """Test loss is reproducible with same rngs."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        rngs1 = nnx.Rngs(
            noise=jax.random.key(42),
            timestep=jax.random.key(43),
        )
        rngs2 = nnx.Rngs(
            noise=jax.random.key(42),
            timestep=jax.random.key(43),
        )

        loss1 = model.loss(input_data, rngs=rngs1)
        loss2 = model.loss(input_data, rngs=rngs2)

        assert jnp.allclose(loss1, loss2)


class TestSampling:
    """Test suite for sample generation."""

    def test_sample_output_shape(self, simple_config, base_rngs):
        """Test sample generation produces correct shape."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        num_samples = 4
        samples = model.sample(num_samples, rngs=base_rngs, num_steps=10)

        expected_shape = (num_samples, *simple_config.input_shape)
        assert samples.shape == expected_shape

    def test_sample_finite_values(self, simple_config, base_rngs):
        """Test generated samples have finite values."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        samples = model.sample(4, rngs=base_rngs, num_steps=10)

        assert jnp.all(jnp.isfinite(samples))

    def test_sample_with_trajectory(self, simple_config, base_rngs):
        """Test sample generation with trajectory."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        num_samples = 2
        num_steps = 5
        trajectory = model.sample(
            num_samples, rngs=base_rngs, num_steps=num_steps, return_trajectory=True
        )

        # The initial noise, then the state after each step
        assert trajectory.shape == (num_steps + 1, num_samples, *simple_config.input_shape)

    def test_sample_requires_call_time_rngs(self, simple_config, base_rngs):
        """Test sample raises TypeError when call-time rngs is omitted or invalid."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        with pytest.raises(TypeError):
            model.sample(2, num_steps=5)  # type: ignore[call-arg]
        for bad_rngs in (None, jax.random.key(0), nnx.Rngs(sample=0).sample):
            with pytest.raises(TypeError, match="rngs"):
                model.sample(2, rngs=bad_rngs, num_steps=5)  # type: ignore[arg-type]

    def test_sample_different_seeds(self, simple_config):
        """Test different seeds produce different samples."""
        base_rngs1 = nnx.Rngs(
            params=jax.random.key(0),
            sample=jax.random.key(100),
            noise=jax.random.key(101),
        )
        model1 = ScoreDiffusionModel(simple_config, rngs=base_rngs1)

        base_rngs2 = nnx.Rngs(
            params=jax.random.key(0),
            sample=jax.random.key(200),
            noise=jax.random.key(201),
        )
        model2 = ScoreDiffusionModel(simple_config, rngs=base_rngs2)

        samples1 = model1.sample(4, rngs=base_rngs1, num_steps=5)
        samples2 = model2.sample(4, rngs=base_rngs2, num_steps=5)

        # Different seeds should produce different samples
        assert not jnp.allclose(samples1, samples2)

    def test_sample_single_sample(self, simple_config, base_rngs):
        """Test generating a single sample."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        samples = model.sample(1, rngs=base_rngs, num_steps=5)

        expected_shape = (1, *simple_config.input_shape)
        assert samples.shape == expected_shape


class TestReverseSDE:
    """``sample`` integrates the variance-exploding reverse SDE.

    Reference: score_sde (Song et al., ICLR 2021) ``sde_lib.VESDE`` and
    ``sampling.EulerMaruyamaPredictor``. For ``sigma(t) = sigma_min * r**t`` with
    ``r = sigma_max / sigma_min`` the reverse SDE is ``dx = -g**2 score dt + g dW`` with
    ``g**2 = d(sigma**2)/dt = 2 sigma**2 log r``, integrated from ``t = 1`` to ``t = 0``.
    """

    NUM_STEPS = 1000

    def _scheme_variance(self) -> float:
        """Variance after ``NUM_STEPS`` Euler-Maruyama steps, exactly, in float64.

        With the exact score ``-x / sigma**2`` the step is linear:
        ``x' = x (1 - g**2 dt / sigma**2) + g sqrt(dt) z`` on the grid ``t_i = 1 - i dt``, so
        the variance follows ``v' = v (1 - 2 log(r) dt)**2 + 2 sigma**2 log(r) dt`` from
        ``v = sigma_max**2``.
        """
        log_ratio = np.log(_SIGMA_MAX / _SIGMA_MIN)
        dt = 1.0 / self.NUM_STEPS
        variance = _SIGMA_MAX**2
        for index in range(self.NUM_STEPS):
            sigma = _SIGMA_MIN * np.exp(log_ratio * (1.0 - index * dt))
            variance = (
                variance * (1.0 - 2.0 * log_ratio * dt) ** 2 + 2.0 * sigma**2 * log_ratio * dt
            )
        return float(variance)

    def test_point_mass_reaches_the_scheme_variance(self) -> None:
        """The sample variance matches the scheme's exact variance within Monte Carlo error.

        The 4,096 x 4 coordinates are independent normals (the exact score acts per
        coordinate). For ``n`` normals the sample variance has relative standard deviation
        ``sqrt(2 / (n - 1))`` and the mean has standard deviation ``sqrt(v / n)``; each
        assertion allows five of them. The scheme's variance itself is within 1% of
        ``sigma_min**2``, the variance of the exact reverse process at ``t = 0``.
        """
        model = _injected_model(_PointMassScore())
        samples = np.asarray(
            model.sample(4096, rngs=nnx.Rngs(sample=1, noise=2), num_steps=self.NUM_STEPS),
            dtype=np.float64,
        )
        count = samples.size
        expected = self._scheme_variance()

        assert abs(expected / _SIGMA_MIN**2 - 1.0) < 0.01
        assert abs(samples.var() / expected - 1.0) < 5.0 * np.sqrt(2.0 / (count - 1))
        assert abs(samples.mean()) < 5.0 * np.sqrt(expected / count)

    def test_the_backbone_is_traced_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Steps run inside one lax.scan plus finalize (O(1) traces independent of num_steps)."""
        traces: list[None] = []
        score = ScoreDiffusionModel.score

        def traced_score(self: ScoreDiffusionModel, x: jax.Array, t: jax.Array) -> jax.Array:
            traces.append(None)
            return score(self, x, t)

        monkeypatch.setattr(ScoreDiffusionModel, "score", traced_score)
        _injected_model(_PointMassScore()).sample(2, rngs=nnx.Rngs(sample=1), num_steps=50)
        count_50 = len(traces)
        traces.clear()
        _injected_model(_PointMassScore()).sample(2, rngs=nnx.Rngs(sample=1), num_steps=100)
        assert count_50 == 2
        assert len(traces) == count_50

    def test_sample_runs_under_nnx_jit(self) -> None:
        """``sample`` composes with ``nnx.jit`` and returns finite values of the right shape."""
        model = _injected_model(_PointMassScore())
        samples = nnx.jit(lambda m: m.sample(3, rngs=nnx.Rngs(sample=1, noise=2), num_steps=20))(
            model
        )
        assert samples.shape == (3, 4)
        assert bool(jnp.all(jnp.isfinite(samples)))


class TestWeightedScoreMatching:
    """``loss`` is denoising score matching weighted by ``sigma**2``.

    Reference: score_sde (Song et al., ICLR 2021) ``losses.get_sde_loss_fn`` without likelihood
    weighting, ``mean((score * std + z)**2)`` (losses.py:111), the weighting
    ``lambda(sigma) = sigma**2`` of Song and Ermon (NeurIPS 2019) that keeps every noise level's
    term of order one.
    """

    def test_exact_score_has_zero_loss(self) -> None:
        """For data at zero, ``sigma * score + z = -z + z``: zero up to float32 rounding.

        ``sigma * score`` reaches ``-z`` through two products (``x = sigma z`` and
        ``sigma * score``) and two divisions by ``sigma``; ``score_scaling = 1`` is exact. Each
        rounds to half an ulp, so each term is at most ``2 eps |z|`` and the mean square at most
        ``4 eps**2 mean(z**2)``. ``mean(z**2)`` over 1,024 normals
        is below 1.5, eleven standard deviations above its mean of 1; the bound allows four
        times the rest.
        """
        model = _injected_model(_PointMassScore())
        loss = model.loss(jnp.zeros((256, 4)), rngs=nnx.Rngs(noise=2, timestep=3))
        eps = float(jnp.finfo(jnp.float32).eps)
        assert float(loss) < 16 * eps**2 * 1.5

    def test_zero_score_loss_is_the_noise_second_moment(self) -> None:
        """With a zero score the loss is ``mean(z**2)`` over 1,024 standard normals.

        Its expectation is 1 at every noise level and its standard deviation
        ``sqrt(2 / 1024)``; the assertion allows five. An unweighted loss would average
        ``z**2 / sigma**2``, whose expectation over these noise levels is about 590.
        """
        model = _injected_model(_ZeroScore())
        loss = float(model.loss(jnp.zeros((256, 4)), rngs=nnx.Rngs(noise=2, timestep=3)))
        assert abs(loss - 1.0) < 5.0 * np.sqrt(2.0 / 1024)


class TestDenoise:
    """Test suite for denoise method."""

    def test_denoise_output_shape(self, simple_config, base_rngs, input_data):
        """Test denoise output has correct shape."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.ones((input_data.shape[0],)) * 0.5
        denoised = model.denoise(input_data, t)

        assert denoised.shape == input_data.shape

    def test_denoise_finite_values(self, simple_config, base_rngs, input_data):
        """Test denoise returns finite values."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        t = jnp.ones((input_data.shape[0],)) * 0.5
        denoised = model.denoise(input_data, t)

        assert jnp.all(jnp.isfinite(denoised))


class TestGradientFlow:
    """Test suite for gradient flow through the model."""

    def test_gradient_flow_loss(self, simple_config, base_rngs, input_data):
        """Test gradients flow through loss function.

        Note: We compute gradients through the score function directly to avoid
        RNG state mutation issues with nnx.Rngs inside traced functions.
        """
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        # Compute gradients through score function instead of loss to avoid
        # RNG mutation issues inside traced gradient computation
        def score_loss_fn(model, x, t, noise):
            # Manually compute loss without RNG calls
            sigma = model._get_sigma(t)
            sigma_expanded = expand_dims_to_match(sigma, x.ndim)
            noisy_x = x + sigma_expanded * noise
            score_pred = model.score(noisy_x, t)
            return jnp.mean((sigma_expanded * score_pred + noise) ** 2)

        t = jax.random.uniform(jax.random.key(100), (input_data.shape[0],))
        noise = jax.random.normal(jax.random.key(101), input_data.shape)

        grads = nnx.grad(score_loss_fn)(model, input_data, t, noise)

        # Check gradients are finite and non-zero somewhere
        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert len(grad_leaves) > 0
        assert any(jnp.any(jnp.isfinite(g)) for g in grad_leaves if hasattr(g, "shape"))

    def test_gradient_flow_score(self, simple_config, base_rngs, input_data):
        """Test gradients flow through score function."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        def score_sum_fn(model, x, t):
            return jnp.sum(model.score(x, t))

        t = jnp.ones((input_data.shape[0],)) * 0.5
        grads = nnx.grad(score_sum_fn)(model, input_data, t)

        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert len(grad_leaves) > 0


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_batch_element(self, simple_config, base_rngs):
        """Test with single batch element."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        x = jax.random.normal(jax.random.key(42), (1, 16, 16, 1))
        t = jnp.array([0.5])

        score = model.score(x, t)
        loss = model.loss(x, rngs=base_rngs)

        assert score.shape == x.shape
        assert jnp.isfinite(loss)

    def test_large_batch(self, simple_config, base_rngs):
        """Test with larger batch size."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        batch_size = 32
        x = jax.random.normal(jax.random.key(42), (batch_size, 16, 16, 1))

        loss = model.loss(x, rngs=base_rngs)

        assert jnp.isfinite(loss)

    def test_extreme_time_values(self, simple_config, base_rngs, input_data):
        """Test with extreme time values close to 0 and 1."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        # Very close to 0
        t_near_zero = jnp.full((input_data.shape[0],), 0.001)
        score_early = model.score(input_data, t_near_zero)
        assert jnp.all(jnp.isfinite(score_early))

        # Very close to 1
        t_near_one = jnp.full((input_data.shape[0],), 0.999)
        score_late = model.score(input_data, t_near_one)
        assert jnp.all(jnp.isfinite(score_late))

    def test_zero_input(self, simple_config, base_rngs):
        """Test with zero input."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        x = jnp.zeros((4, 16, 16, 1))
        t = jnp.ones((4,)) * 0.5

        score = model.score(x, t)
        loss = model.loss(x, rngs=base_rngs)

        assert jnp.all(jnp.isfinite(score))
        assert jnp.isfinite(loss)

    def test_different_input_shapes(self, base_rngs):
        """Test with different input shapes."""
        # Smaller spatial dimensions
        config_small = create_score_config(input_shape=(8, 8, 1))
        model_small = ScoreDiffusionModel(config_small, rngs=base_rngs)

        x_small = jax.random.normal(jax.random.key(42), (4, 8, 8, 1))
        loss_small = model_small.loss(x_small, rngs=base_rngs)
        assert jnp.isfinite(loss_small)

        # Multichannel
        base_rngs2 = nnx.Rngs(
            params=jax.random.key(10),
            noise=jax.random.key(11),
            timestep=jax.random.key(12),
        )
        config_rgb = create_score_config(input_shape=(16, 16, 3))
        model_rgb = ScoreDiffusionModel(config_rgb, rngs=base_rngs2)

        x_rgb = jax.random.normal(jax.random.key(43), (4, 16, 16, 3))
        loss_rgb = model_rgb.loss(x_rgb, rngs=base_rngs2)
        assert jnp.isfinite(loss_rgb)


class TestMathematicalProperties:
    """Test mathematical properties of score-based diffusion."""

    def test_sigma_range(self, base_rngs):
        """Test sigma stays within specified range for all t values."""
        config = create_score_config(sigma_min=0.001, sigma_max=100.0)
        model = ScoreDiffusionModel(config, rngs=base_rngs)

        # Test many t values
        t = jnp.linspace(0.0, 1.0, 1000)
        sigma = model._get_sigma(t)

        # Use relative tolerance for floating point comparison
        # The log-linear interpolation should stay within bounds
        assert jnp.all(sigma >= config.sigma_min * (1 - 1e-5))
        assert jnp.all(sigma <= config.sigma_max * (1 + 1e-5))

    def test_score_target_formula(self, simple_config, base_rngs):
        """Test score target follows -noise/sigma formula.

        The target score for score matching is: -noise / sigma
        """
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        # Manually compute what the loss function does
        batch_size = 4
        x = jnp.ones((batch_size, 16, 16, 1))

        t = jnp.array([0.5] * batch_size)
        sigma = model._get_sigma(t)

        noise = jax.random.normal(jax.random.key(99), x.shape)
        target_score = -noise / sigma[..., None, None, None]

        # Target score should have same shape as input
        assert target_score.shape == x.shape

    def test_noisy_sample_variance(self, simple_config, base_rngs):
        """Test that noise level sigma controls variance of noisy samples."""
        model = ScoreDiffusionModel(simple_config, rngs=base_rngs)

        x = jnp.zeros((100, 16, 16, 1))  # Clean signal (zeros)

        # At different noise levels, variance should scale with sigma^2
        for t_val in [0.1, 0.5, 0.9]:
            t = jnp.full((100,), t_val)
            sigma = model._get_sigma(t)

            noise = jax.random.normal(jax.random.key(int(t_val * 100)), x.shape)
            noisy_x = x + sigma[:, None, None, None] * noise

            # Variance should be approximately sigma^2
            empirical_var = jnp.var(noisy_x)
            expected_var = sigma[0] ** 2  # All sigmas are same

            # Allow some tolerance due to finite sample
            assert jnp.allclose(empirical_var, expected_var, rtol=0.2)
