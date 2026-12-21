"""Tests for noise schedule implementations.

Following TDD approach - tests define the expected behavior.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import (
    assert_forward_error,
    assert_ulp_against_reference,
    THRESHOLD,
    unit_roundoff,
)


class TestNoiseScheduleConfig:
    """Tests for NoiseScheduleConfig dataclass."""

    def test_create_linear_schedule_config(self):
        """Test creating a linear noise schedule config."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        config = NoiseScheduleConfig(
            name="linear_schedule",
            schedule_type="linear",
            num_timesteps=1000,
            beta_start=1e-4,
            beta_end=2e-2,
        )

        assert config.name == "linear_schedule"
        assert config.schedule_type == "linear"
        assert config.num_timesteps == 1000
        assert config.beta_start == 1e-4
        assert config.beta_end == 2e-2

    def test_create_cosine_schedule_config(self):
        """Test creating a cosine noise schedule config."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        config = NoiseScheduleConfig(
            name="cosine_schedule",
            schedule_type="cosine",
            num_timesteps=1000,
        )

        assert config.schedule_type == "cosine"

    def test_create_quadratic_schedule_config(self):
        """Test creating a quadratic noise schedule config."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        config = NoiseScheduleConfig(
            name="quad_schedule",
            schedule_type="quadratic",
            num_timesteps=500,
        )

        assert config.schedule_type == "quadratic"

    def test_invalid_schedule_type_raises_error(self):
        """Test that invalid schedule_type raises ValueError."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        with pytest.raises(ValueError, match="schedule_type must be one of"):
            NoiseScheduleConfig(
                name="invalid",
                schedule_type="unknown",
            )

    def test_beta_start_must_be_less_than_beta_end(self):
        """Test that beta_start must be less than beta_end."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        with pytest.raises(ValueError, match="beta_start must be less than beta_end"):
            NoiseScheduleConfig(
                name="invalid",
                beta_start=0.02,
                beta_end=0.0001,
            )


class TestNoiseScheduleBase:
    """Tests for the base NoiseSchedule class."""

    @pytest.fixture
    def linear_config(self):
        """Create a linear schedule config for testing."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        return NoiseScheduleConfig(
            name="test_linear",
            schedule_type="linear",
            num_timesteps=100,
            beta_start=1e-4,
            beta_end=2e-2,
        )

    def test_schedule_is_nnx_module(self, linear_config):
        """Test that NoiseSchedule is an nnx.Module."""
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        schedule = create_noise_schedule(linear_config)
        assert isinstance(schedule, nnx.Module)

    def test_schedule_has_required_attributes(self, linear_config):
        """Test that schedule has all required attributes."""
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        schedule = create_noise_schedule(linear_config)

        # Required attributes
        assert hasattr(schedule, "num_timesteps")
        assert hasattr(schedule, "betas")
        assert hasattr(schedule, "alphas")
        assert hasattr(schedule, "alphas_cumprod")
        assert hasattr(schedule, "alphas_cumprod_prev")
        assert hasattr(schedule, "sqrt_alphas_cumprod")
        assert hasattr(schedule, "sqrt_one_minus_alphas_cumprod")
        assert hasattr(schedule, "posterior_variance")
        assert hasattr(schedule, "posterior_mean_coef1")
        assert hasattr(schedule, "posterior_mean_coef2")

    def test_schedule_shapes_match_num_timesteps(self, linear_config):
        """Test that all schedule arrays have correct shape."""
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        schedule = create_noise_schedule(linear_config)
        num_t = linear_config.num_timesteps

        assert schedule.betas.shape == (num_t,)
        assert schedule.alphas.shape == (num_t,)
        assert schedule.alphas_cumprod.shape == (num_t,)
        assert schedule.sqrt_alphas_cumprod.shape == (num_t,)
        assert schedule.sqrt_one_minus_alphas_cumprod.shape == (num_t,)


class TestLinearNoiseSchedule:
    """Tests for LinearNoiseSchedule."""

    @pytest.fixture
    def config(self):
        """Create a linear schedule config."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        return NoiseScheduleConfig(
            name="linear",
            schedule_type="linear",
            num_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
        )

    def test_betas_are_linearly_spaced(self, config):
        """Test that betas follow linear interpolation."""
        from artifex.generative_models.core.noise_schedule import LinearNoiseSchedule

        schedule = LinearNoiseSchedule(config)

        expected_betas = jnp.linspace(config.beta_start, config.beta_end, config.num_timesteps)
        assert jnp.allclose(schedule.betas, expected_betas)

    def test_betas_start_and_end_values(self, config):
        """Test that betas start and end at correct values."""
        from artifex.generative_models.core.noise_schedule import LinearNoiseSchedule

        schedule = LinearNoiseSchedule(config)

        assert jnp.isclose(schedule.betas[0], config.beta_start, rtol=1e-5)
        assert jnp.isclose(schedule.betas[-1], config.beta_end, rtol=1e-5)

    def test_alphas_equal_one_minus_betas(self, config):
        """Test that alphas = 1 - betas."""
        from artifex.generative_models.core.noise_schedule import LinearNoiseSchedule

        schedule = LinearNoiseSchedule(config)

        expected_alphas = 1.0 - schedule.betas
        assert jnp.allclose(schedule.alphas, expected_alphas)

    def test_extract_into_tensor_rejects_non_broadcastable_timestep_batch(self, config):
        """Timestep extraction should fail on mismatched non-singleton batches."""
        from artifex.generative_models.core.noise_schedule import LinearNoiseSchedule

        schedule = LinearNoiseSchedule(config)
        arr = jnp.arange(10, dtype=jnp.float32)
        timesteps = jnp.array([1, 3], dtype=jnp.int32)

        with pytest.raises(ValueError, match="timesteps batch"):
            schedule._extract_into_tensor(arr, timesteps, (3, 2, 2))


class TestCosineNoiseSchedule:
    """Tests for CosineNoiseSchedule."""

    @pytest.fixture
    def config(self):
        """Create a cosine schedule config."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        return NoiseScheduleConfig(
            name="cosine",
            schedule_type="cosine",
            num_timesteps=100,
        )

    def test_cosine_betas_are_clipped(self, config):
        """Test that cosine betas are clipped to valid range."""
        from artifex.generative_models.core.noise_schedule import CosineNoiseSchedule

        schedule = CosineNoiseSchedule(config)

        # Betas should be in valid range
        assert jnp.all(schedule.betas >= 0.0001)
        assert jnp.all(schedule.betas <= 0.9999)

    def test_cosine_alpha_cumprod_starts_near_one(self, config):
        """Test that cosine alpha_cumprod starts near 1."""
        from artifex.generative_models.core.noise_schedule import CosineNoiseSchedule

        schedule = CosineNoiseSchedule(config)

        # First alpha_cumprod should be close to 1
        assert schedule.alphas_cumprod[0] > 0.99

    def test_cosine_alpha_cumprod_ends_near_zero(self, config):
        """Test that cosine alpha_cumprod ends near 0."""
        from artifex.generative_models.core.noise_schedule import CosineNoiseSchedule

        schedule = CosineNoiseSchedule(config)

        # Last alpha_cumprod should be close to 0
        assert schedule.alphas_cumprod[-1] < 0.1

    @pytest.mark.parametrize("num_timesteps", [1, 10, 100, 1000])
    def test_cosine_betas_float32_match_float64_nichol_dhariwal_reference(
        self, num_timesteps: int
    ) -> None:
        """Pure-float32 trig formula avoids cancellation and matches Nichol & Dhariwal Eq. 17."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import CosineNoiseSchedule

        schedule = CosineNoiseSchedule(
            NoiseScheduleConfig(
                name="cosine_ref",
                schedule_type="cosine",
                num_timesteps=num_timesteps,
            )
        )
        assert schedule.betas.dtype == jnp.float32
        assert bool(jnp.all(schedule.betas <= 0.999))
        assert bool(jnp.all(schedule.betas > 0.0))

        s = 0.008
        steps64 = np.linspace(0, num_timesteps, num_timesteps + 1, dtype=np.float64)
        ab64 = np.cos((steps64 / num_timesteps + s) / (1.0 + s) * (np.pi / 2.0)) ** 2
        betas64 = np.clip(1.0 - ab64[1:] / ab64[:-1], 0.0, 0.999)
        # Verify elementwise relative accuracy in float32 (no early-step cancellation).
        rel_err = np.abs(np.asarray(schedule.betas, dtype=np.float64) - betas64) / betas64
        assert float(np.max(rel_err)) < THRESHOLD * unit_roundoff(jnp.float32)
        assert_forward_error(
            schedule.betas,
            betas64,
            condition=1.0,
            what=f"cosine float32 betas at T={num_timesteps}",
        )


class TestQuadraticNoiseSchedule:
    """Tests for QuadraticNoiseSchedule."""

    @pytest.fixture
    def config(self):
        """Create a quadratic schedule config."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig

        return NoiseScheduleConfig(
            name="quadratic",
            schedule_type="quadratic",
            num_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
        )

    def test_quadratic_betas_are_squared(self, config):
        """Test that quadratic betas follow squared interpolation."""
        from artifex.generative_models.core.noise_schedule import QuadraticNoiseSchedule

        schedule = QuadraticNoiseSchedule(config)

        expected_betas = (
            jnp.linspace(config.beta_start**0.5, config.beta_end**0.5, config.num_timesteps) ** 2
        )
        assert jnp.allclose(schedule.betas, expected_betas)

    def test_quadratic_differs_from_linear(self, config):
        """Test that quadratic schedule differs from linear."""
        from artifex.generative_models.core.noise_schedule import (
            LinearNoiseSchedule,
            QuadraticNoiseSchedule,
        )

        linear = LinearNoiseSchedule(config)
        quadratic = QuadraticNoiseSchedule(config)

        # They should have different values (except possibly at endpoints)
        assert not jnp.allclose(linear.betas, quadratic.betas)


class TestCreateNoiseSchedule:
    """Tests for create_noise_schedule factory function."""

    def test_creates_linear_schedule(self):
        """Test factory creates LinearNoiseSchedule for 'linear' type."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import (
            create_noise_schedule,
            LinearNoiseSchedule,
        )

        config = NoiseScheduleConfig(name="linear", schedule_type="linear")
        schedule = create_noise_schedule(config)

        assert isinstance(schedule, LinearNoiseSchedule)

    def test_creates_cosine_schedule(self):
        """Test factory creates CosineNoiseSchedule for 'cosine' type."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import (
            CosineNoiseSchedule,
            create_noise_schedule,
        )

        config = NoiseScheduleConfig(name="cosine", schedule_type="cosine")
        schedule = create_noise_schedule(config)

        assert isinstance(schedule, CosineNoiseSchedule)

    def test_creates_quadratic_schedule(self):
        """Test factory creates QuadraticNoiseSchedule for 'quadratic' type."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import (
            create_noise_schedule,
            QuadraticNoiseSchedule,
        )

        config = NoiseScheduleConfig(name="quad", schedule_type="quadratic")
        schedule = create_noise_schedule(config)

        assert isinstance(schedule, QuadraticNoiseSchedule)

    def test_raises_for_unknown_schedule_type(self):
        """Test that factory raises ValueError for unknown schedule type."""
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        # Create a mock config with invalid schedule_type
        # Note: This tests the factory, not config validation
        class MockConfig:
            name = "mock"
            schedule_type = "invalid_type"
            num_timesteps = 100
            beta_start = 1e-4
            beta_end = 2e-2
            clip_min = 1e-20

        with pytest.raises(ValueError, match="Unknown schedule_type"):
            create_noise_schedule(MockConfig())


class TestNoiseScheduleQSample:
    """Tests for q_sample method (forward diffusion)."""

    @pytest.fixture
    def schedule(self):
        """Create a linear schedule for testing."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        config = NoiseScheduleConfig(
            name="test",
            schedule_type="linear",
            num_timesteps=100,
        )
        return create_noise_schedule(config)

    def test_q_sample_returns_correct_shape(self, schedule):
        """Test q_sample returns same shape as input."""
        x_start = jnp.ones((4, 32, 32, 3))
        t = jnp.array([10, 20, 30, 40])
        noise = jnp.zeros_like(x_start)

        x_t = schedule.q_sample(x_start, t, noise)

        assert x_t.shape == x_start.shape

    def test_q_sample_at_t0_returns_original(self, schedule):
        """Test that q_sample at t=0 returns input (minimal noise)."""
        x_start = jnp.ones((2, 8, 8, 3))
        t = jnp.array([0, 0])
        noise = jnp.zeros_like(x_start)

        x_t = schedule.q_sample(x_start, t, noise)

        # At t=0, sqrt_alpha_cumprod is close to 1, so x_t ≈ x_start
        assert jnp.allclose(x_t, x_start, atol=1e-2)

    def test_q_sample_formula(self, schedule):
        """Test that q_sample follows the correct formula."""
        x_start = jnp.ones((2, 8, 8, 3))
        t = jnp.array([50, 50])
        noise = jnp.ones_like(x_start) * 0.5

        x_t = schedule.q_sample(x_start, t, noise)

        # x_t = sqrt(alpha_cumprod_t) * x_start + sqrt(1 - alpha_cumprod_t) * noise
        sqrt_alpha = schedule.sqrt_alphas_cumprod[50]
        sqrt_one_minus_alpha = schedule.sqrt_one_minus_alphas_cumprod[50]
        expected = sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

        assert jnp.allclose(x_t, expected)


class TestNoiseSchedulePosterior:
    """Tests for posterior computation methods."""

    @pytest.fixture
    def schedule(self):
        """Create a linear schedule for testing."""
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        config = NoiseScheduleConfig(
            name="test",
            schedule_type="linear",
            num_timesteps=100,
        )
        return create_noise_schedule(config)

    def test_posterior_mean_coefs_shape(self, schedule):
        """Test posterior mean coefficients have correct shape."""
        assert schedule.posterior_mean_coef1.shape == (100,)
        assert schedule.posterior_mean_coef2.shape == (100,)

    def test_posterior_variance_shape(self, schedule):
        """Test posterior variance has correct shape."""
        assert schedule.posterior_variance.shape == (100,)

    def test_posterior_variance_is_non_negative(self, schedule):
        """Test posterior variance is non-negative."""
        assert jnp.all(schedule.posterior_variance >= 0)


class TestSchedulePrecision:
    """Derived schedule quantities must not lose precision to cancellation.

    ``1 - alphas_cumprod`` is close to zero at low timesteps while
    ``alphas_cumprod`` is close to one. Forming it by subtraction discards most
    of the float32 significand exactly where diffusion sampling spends its final,
    quality-determining steps.
    """

    @staticmethod
    def _schedule(num_timesteps: int = 100, beta_start: float = 1e-4):
        from artifex.generative_models.core.configuration import NoiseScheduleConfig
        from artifex.generative_models.core.noise_schedule import create_noise_schedule

        return create_noise_schedule(
            NoiseScheduleConfig(
                name="precision_schedule",
                schedule_type="linear",
                num_timesteps=num_timesteps,
                beta_start=beta_start,
                beta_end=0.02,
            )
        )

    def test_one_minus_alphas_cumprod_matches_beta_at_first_step(self):
        """At t=0, alphas_cumprod is 1 - beta_0, so 1 - alphas_cumprod is beta_0."""
        schedule = self._schedule()

        assert schedule.one_minus_alphas_cumprod[0] == pytest.approx(
            float(schedule.betas[0]), rel=1e-6
        )

    def test_posterior_coefficients_collapse_exactly_at_first_step(self):
        """At t=0 the posterior is a point mass at x_0, so coef1=1 and coef2=0."""
        schedule = self._schedule()

        assert float(schedule.posterior_mean_coef1[0]) == pytest.approx(1.0, rel=1e-6)
        assert float(schedule.posterior_mean_coef2[0]) == pytest.approx(0.0, abs=1e-9)

    def test_sqrt_recipm1_matches_stable_ratio(self):
        """sqrt(1/a - 1) must be computed as sqrt((1 - a) / a) to stay accurate."""
        schedule = self._schedule()

        expected = jnp.sqrt(schedule.one_minus_alphas_cumprod / schedule.alphas_cumprod)
        assert jnp.allclose(schedule.sqrt_recipm1_alphas_cumprod, expected, rtol=1e-6)

    def test_precision_holds_for_very_small_beta_start(self):
        """The cancellation worsens as beta_start shrinks; the identity must hold."""
        schedule = self._schedule(beta_start=1e-6)

        assert schedule.one_minus_alphas_cumprod[0] == pytest.approx(
            float(schedule.betas[0]), rel=1e-5
        )
        assert float(schedule.posterior_mean_coef1[0]) == pytest.approx(1.0, rel=1e-5)


TABLE_ULP = 1
"""How far a stored table may sit from the float64 derivation rounded to float32.

The tables are derived in float64 and rounded once. A second float64 derivation of the same
quantity differs from the first by a few units of float64 rounding, so the two rounded values
agree unless that difference straddles a float32 rounding boundary, where they are one unit
apart. Nothing about how the tables are computed enters the number. The argument needs both
derivations to start from the same betas, so the reference takes the schedule's stored
float32 betas, widened exactly, and never builds its own.
"""


def _sum_condition(terms: list[np.ndarray], result: np.ndarray) -> float:
    """Condition number of a sum: the 1-norm of its terms' magnitudes over that of the result.

    A relative perturbation of size ``u`` in each term moves the sum by at most ``u`` times the
    summed magnitudes (Higham, *Accuracy and Stability of Numerical Algorithms*, section 4.2).
    It is computed from the float64 quantities that define the problem.

    A condition number is at least 1; one computed in float64 can come out a rounding below
    it, which is clamped. Anything further below 1 is a defect in this function, so it is
    refused first.
    """
    magnitude = sum(float(np.abs(term).sum()) for term in terms)
    condition = magnitude / float(np.abs(result).sum())
    assert condition > 1.0 - THRESHOLD * unit_roundoff(np.float64), condition
    return max(1.0, condition)


def _linear_schedule(num_timesteps: int = 100, beta_start: float = 1e-4):
    from artifex.generative_models.core.configuration import NoiseScheduleConfig
    from artifex.generative_models.core.noise_schedule import create_noise_schedule

    return create_noise_schedule(
        NoiseScheduleConfig(
            name="identities",
            schedule_type="linear",
            num_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=0.02,
        )
    )


def _float64_tables(schedule) -> dict[str, np.ndarray]:
    """The schedule's defining quantities, derived in float64 from its betas alone."""
    betas = np.asarray(schedule.betas, dtype=np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
    }


class TestScheduleIdentities:
    """Each stored table is the quantity its name states, to float32 rounding."""

    def test_alphas_lie_strictly_between_zero_and_one(self):
        alphas = np.asarray(_linear_schedule().alphas)
        assert np.all(alphas > 0.0)
        assert np.all(alphas < 1.0)

    def test_alphas_cumprod_is_the_running_product_and_strictly_decreases(self):
        schedule = _linear_schedule()
        expected = _float64_tables(schedule)["alphas_cumprod"]
        assert_ulp_against_reference(
            schedule.alphas_cumprod, expected, max_ulp=TABLE_ULP, what="alphas_cumprod"
        )
        stored = np.asarray(schedule.alphas_cumprod, dtype=np.float64)
        assert np.all(np.diff(stored) < 0.0)
        assert np.all(stored > 0.0)
        assert np.all(stored <= 1.0)

    def test_alphas_cumprod_prev_is_one_then_the_product_shifted_by_a_step(self):
        schedule = _linear_schedule()
        expected = _float64_tables(schedule)["alphas_cumprod_prev"]
        assert float(schedule.alphas_cumprod_prev[0]) == 1.0
        assert_ulp_against_reference(
            schedule.alphas_cumprod_prev, expected, max_ulp=TABLE_ULP, what="alphas_cumprod_prev"
        )

    def test_the_square_root_tables_are_square_roots(self):
        schedule = _linear_schedule()
        alphas_cumprod = _float64_tables(schedule)["alphas_cumprod"]
        assert_ulp_against_reference(
            schedule.sqrt_alphas_cumprod,
            np.sqrt(alphas_cumprod),
            max_ulp=TABLE_ULP,
            what="sqrt_alphas_cumprod",
        )
        # The complement is formed in float64: in float32 it loses digits at low timesteps.
        assert_ulp_against_reference(
            schedule.sqrt_one_minus_alphas_cumprod,
            np.sqrt(1.0 - alphas_cumprod),
            max_ulp=TABLE_ULP,
            what="sqrt_one_minus_alphas_cumprod",
        )

    def test_the_posterior_variance_is_beta_times_the_ratio_of_complements(self):
        schedule = _linear_schedule()
        tables = _float64_tables(schedule)
        expected = (
            tables["betas"]
            * (1.0 - tables["alphas_cumprod_prev"])
            / (1.0 - tables["alphas_cumprod"])
        )
        assert expected[0] == 0.0
        assert float(schedule.posterior_variance[0]) == 0.0
        assert_ulp_against_reference(
            schedule.posterior_variance, expected, max_ulp=TABLE_ULP, what="posterior_variance"
        )

    def test_a_single_step_schedule_builds_and_its_posterior_is_a_point_mass(self):
        """With one step, x_{t-1} is x_0: the mean is the predicted start and the variance zero."""
        schedule = _linear_schedule(num_timesteps=1)
        assert schedule.betas.shape == (1,)
        assert float(schedule.posterior_mean_coef1[0]) == 1.0
        assert float(schedule.posterior_mean_coef2[0]) == 0.0
        assert float(schedule.posterior_variance[0]) == 0.0

    def test_a_ten_thousand_step_schedule_has_finite_tables(self):
        schedule = _linear_schedule(num_timesteps=10_000)
        for name in ("alphas_cumprod", "sqrt_recipm1_alphas_cumprod", "posterior_variance"):
            assert bool(jnp.isfinite(getattr(schedule, name)).all()), name


class TestPosteriorAgainstClosedForm:
    """The x_0 prediction and the posterior mean, against closed forms written in float64.

    The posterior mean has two algebraically equal forms: the mixture of the predicted x_0 and
    x_t that ``q_posterior_mean_variance`` computes, and the noise form
    ``(x_t - beta_t / sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_t)`` of Ho et al. 2020, eq. 11.
    The reference here is the noise form, which shares no coefficient with the implementation, so
    swapped or mis-scaled posterior coefficients change the result.
    """

    @staticmethod
    def _inputs() -> tuple[jnp.ndarray, jnp.ndarray]:
        x_t = jax.random.normal(jax.random.key(3), (4, 16))
        noise = jax.random.normal(jax.random.key(4), (4, 16))
        return x_t, noise

    @pytest.mark.parametrize("t", [1, 25, 50, 99])
    def test_the_posterior_mean_equals_the_noise_form(self, t: int):
        schedule = _linear_schedule()
        tables = _float64_tables(schedule)
        x_t, noise = self._inputs()
        timesteps = jnp.full((x_t.shape[0],), t, dtype=jnp.int32)

        predicted_start = schedule.predict_start_from_noise(x_t, timesteps, noise)
        mean, _, _ = schedule.q_posterior_mean_variance(predicted_start, x_t, timesteps)

        x64, eps64 = np.asarray(x_t, np.float64), np.asarray(noise, np.float64)
        beta, alpha = tables["betas"][t], tables["alphas"][t]
        complement = 1.0 - tables["alphas_cumprod"][t]
        expected = (x64 - beta / np.sqrt(complement) * eps64) / np.sqrt(alpha)

        # The problem is the noise form itself: a difference of two terms, scaled.
        scale = 1.0 / np.sqrt(alpha)
        condition = _sum_condition(
            [scale * x64, scale * beta / np.sqrt(complement) * eps64], expected
        )
        assert_forward_error(mean, expected, condition=condition, what=f"posterior mean at t={t}")

    def test_swapped_posterior_coefficients_break_the_noise_form(self):
        """Control: the comparison above tells the two coefficients apart."""
        schedule = _linear_schedule()
        tables = _float64_tables(schedule)
        x_t, noise = self._inputs()
        t = 50
        timesteps = jnp.full((x_t.shape[0],), t, dtype=jnp.int32)
        predicted_start = schedule.predict_start_from_noise(x_t, timesteps, noise)
        swapped = schedule.posterior_mean_coef2[t] * predicted_start + (
            schedule.posterior_mean_coef1[t] * x_t
        )
        x64, eps64 = np.asarray(x_t, np.float64), np.asarray(noise, np.float64)
        complement = 1.0 - tables["alphas_cumprod"][t]
        expected = (x64 - tables["betas"][t] / np.sqrt(complement) * eps64) / np.sqrt(
            tables["alphas"][t]
        )
        assert np.max(np.abs(np.asarray(swapped, np.float64) - expected)) > 0.1

    @pytest.mark.parametrize("t", [0, 1, 25, 50, 99])
    def test_predicting_the_start_inverts_the_forward_process(self, t: int):
        schedule = _linear_schedule()
        tables = _float64_tables(schedule)
        x_start, noise = self._inputs()
        timesteps = jnp.full((x_start.shape[0],), t, dtype=jnp.int32)

        x_t = schedule.q_sample(x_start, timesteps, noise)
        recovered = schedule.predict_start_from_noise(x_t, timesteps, noise)

        alpha_bar = tables["alphas_cumprod"][t]
        start64, eps64 = np.asarray(x_start, np.float64), np.asarray(noise, np.float64)
        # Recovering x_0 from x_t and the noise is the difference
        # (x_t - sqrt(1 - alpha_bar) eps) / sqrt(alpha_bar), whose terms are x_0 and the noise
        # term over sqrt(alpha_bar): the less of x_0 the noised sample holds, the worse.
        noise_term = np.sqrt(1.0 - alpha_bar) / np.sqrt(alpha_bar) * eps64
        condition = _sum_condition([start64, noise_term, noise_term], start64)
        assert_forward_error(
            recovered, start64, condition=condition, what=f"x_0 recovered at t={t}"
        )

    def test_at_the_first_timestep_the_posterior_mean_is_the_predicted_start(self):
        schedule = _linear_schedule()
        x_t, noise = self._inputs()
        timesteps = jnp.zeros((x_t.shape[0],), dtype=jnp.int32)
        predicted_start = schedule.predict_start_from_noise(x_t, timesteps, noise)
        mean, variance, _ = schedule.q_posterior_mean_variance(predicted_start, x_t, timesteps)
        np.testing.assert_array_equal(np.asarray(mean), np.asarray(predicted_start))
        assert float(jnp.max(variance)) == 0.0
