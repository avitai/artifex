"""Tests for guiding a diffusion model's prediction.

Classifier-free guidance combines two predictions of one model. Potential guidance adds the
gradient of a log-potential to the score, written in epsilon form as
``eps' = eps - sigma_t w_t g`` (Dhariwal and Nichol 2021, Algorithm 2), where ``g`` is the
gradient of the potential at the state ``x_t`` or, through the denoiser, at the clean estimate.
Reference values are computed in float64 from the schedule's betas and compared with the float32
result in units of float32 rounding (``substrax.testing.accuracy``).
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.compiles import expect_compiles

from artifex.configs import PotentialGuidanceConfig
from artifex.generative_models.core.configuration import (
    DDIMConfig,
    DDPMConfig,
    DiffusionConfig,
    NoiseScheduleConfig,
    UNet2DConditionBackboneConfig,
)
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.extensions import PotentialGuidanceExtension
from artifex.generative_models.models.diffusion.base import DiffusionModel
from artifex.generative_models.models.diffusion.ddim import DDIMModel
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.diffusion.guidance import ClassifierPotential


FEATURES = 3
STEPS = 10
CLASSES = 4


def create_cfg_test_config() -> DiffusionConfig:
    """A DiffusionConfig whose UNet2DCondition backbone reads the conditioning."""
    backbone = UNet2DConditionBackboneConfig(
        name="test_unet2d_condition",
        hidden_dims=(32, 64),
        in_channels=1,
        out_channels=1,
        cross_attention_dim=8,
        num_heads=2,
        num_res_blocks=1,
        attention_levels=(0,),
        time_embedding_dim=32,
    )
    noise_schedule = NoiseScheduleConfig(
        name="test_schedule",
        num_timesteps=100,
        schedule_type="linear",
        beta_start=1e-4,
        beta_end=0.02,
    )
    return DiffusionConfig(
        name="test_cfg_diffusion",
        backbone=backbone,
        noise_schedule=noise_schedule,
        input_shape=(1, 28, 28),
    )


class TestClassifierFreeGuidance:
    """Classifier-free guidance of a diffusion model's prediction."""

    @pytest.fixture
    def cfg_model(self, base_rngs):
        """A diffusion model whose UNet2DCondition backbone reads the conditioning."""
        return DiffusionModel(create_cfg_test_config(), rngs=base_rngs)

    def test_guided_prediction_combines_the_two_predictions(self, cfg_model):
        """``prediction`` with guidance is ``u + s (c - u)`` of the two unguided predictions."""
        x = jax.random.normal(jax.random.key(0), (2, 28, 28, 1))
        t = jnp.array([50, 20])
        conditioning = jax.random.normal(jax.random.key(1), (2, 4, 8))
        unconditional = jnp.zeros_like(conditioning)
        guidance = ClassifierFreeGuidance(unconditional_conditioning=unconditional, scale=3.0)

        guided = cfg_model.prediction(x, t, conditioning=conditioning, guidance=guidance)
        conditional = cfg_model.prediction(x, t, conditioning=conditioning)
        unguided = cfg_model.prediction(x, t, conditioning=unconditional)

        assert not jnp.allclose(conditional, unguided)
        with jax.enable_x64(True):
            conditional_64 = conditional.astype(jnp.float64)
            unconditional_64 = unguided.astype(jnp.float64)
            combine = lambda c, u: u + 3.0 * (c - u)
            expected = combine(conditional_64, unconditional_64)
            condition = mixed_condition_number(combine, conditional_64, unconditional_64)
        assert_forward_error(
            guided, expected, condition=condition, what="guided diffusion prediction"
        )

    def test_guided_prediction_works_in_train_and_eval_mode(self, cfg_model):
        """Guidance reads the backbone the same way in either mode."""
        x = jnp.ones((2, 28, 28, 1))
        t = jnp.array([25, 25])
        conditioning = jnp.ones((2, 4, 8))
        guidance = ClassifierFreeGuidance(
            unconditional_conditioning=jnp.zeros_like(conditioning), scale=7.5
        )

        cfg_model.train()
        output_train = cfg_model.prediction(x, t, conditioning=conditioning, guidance=guidance)
        cfg_model.eval()
        output_eval = cfg_model.prediction(x, t, conditioning=conditioning, guidance=guidance)

        assert output_train.shape == x.shape
        assert jnp.all(jnp.isfinite(output_train))
        assert jnp.all(jnp.isfinite(output_eval))


# ---------------------------------------------------------------------------------------------
# Potential guidance
# ---------------------------------------------------------------------------------------------


class _LinearDenoiser(nnx.Module):
    """``x K + b`` at every timestep, so its float64 evaluation has a closed form."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(FEATURES, FEATURES, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        del timesteps, conditioning, kwargs
        return self.linear(x)


class _Target(nnx.Module):
    """``-|z - target|^2 / 2`` per sample; the target is the per-draw data, an array field."""

    def __init__(self, target: jax.Array) -> None:
        self.target = nnx.Variable(target)

    def __call__(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        del t
        return -0.5 * jnp.sum(jnp.square(z - self.target[...]), axis=-1)


class _Measurement(nnx.Module):
    """DPS's ``-|y - z A|`` per sample (Chung et al. 2023), the norm, not its square."""

    def __init__(self, operator: jax.Array, measurement: jax.Array) -> None:
        self.operator = nnx.Variable(operator)
        self.measurement = nnx.Variable(measurement)

    def __call__(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        del t
        residual = self.measurement[...] - z @ self.operator[...]
        return -jnp.linalg.norm(residual, axis=-1)


class _Classifier(nnx.Module):
    """A noise-aware classifier: logits of ``x`` and the timestep."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(FEATURES + 1, CLASSES, rngs=rngs)

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        return self.linear(jnp.concatenate([x, t.astype(x.dtype)[:, None] / STEPS], axis=-1))


def _schedule() -> NoiseScheduleConfig:
    return NoiseScheduleConfig(
        name="schedule",
        schedule_type="linear",
        num_timesteps=STEPS,
        beta_start=1e-4,
        beta_end=2e-2,
    )


def _ddpm(prediction_type: str = "epsilon", seed: int = 0) -> DDPMModel:
    config = DDPMConfig(
        name="ddpm",
        backbone=None,
        noise_schedule=_schedule(),
        input_shape=(FEATURES,),
        prediction_type=prediction_type,
    )
    rngs = nnx.Rngs(seed)
    return DDPMModel(config, rngs=rngs, backbone=_LinearDenoiser(rngs=rngs))


def _ddim(seed: int = 0) -> DDIMModel:
    config = DDIMConfig(
        name="ddim",
        backbone=None,
        noise_schedule=_schedule(),
        input_shape=(FEATURES,),
        eta=0.5,
        num_inference_steps=4,
    )
    rngs = nnx.Rngs(seed)
    return DDIMModel(config, rngs=rngs, backbone=_LinearDenoiser(rngs=rngs))


def _guidance(
    potential: Callable[..., jax.Array],
    *,
    scale: jax.Array | float = 1.0,
    evaluated_at: str = "state",
    gradient_clip: float | None = None,
    step_scale: float | None = None,
) -> PotentialGuidanceExtension:
    config = PotentialGuidanceConfig(
        name="guidance", evaluated_at=evaluated_at, gradient_clip=gradient_clip
    )
    return PotentialGuidanceExtension(
        config, potential=potential, scale=scale, step_scale=step_scale
    )


def _schedule_64(model: DDPMModel) -> dict[str, np.ndarray]:
    """The schedule quantities a step reads, in float64 from the model's betas."""
    betas = np.asarray(model.noise_schedule.betas, dtype=np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
    return {
        "betas": betas,
        "alphas": alphas,
        "sqrt_alphas_cumprod": np.sqrt(alphas_cumprod),
        "sigma": np.sqrt(1.0 - alphas_cumprod),
        "coef1": betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        "coef2": (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod),
    }


def _in_float64(model: DDPMModel) -> DDPMModel:
    """The model with every float32 array widened; call inside ``jax.enable_x64``."""
    graphdef, state = nnx.split(model)
    widened = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float64) if leaf.dtype == jnp.float32 else leaf, state
    )
    return nnx.merge(graphdef, widened)


def _weights_64(model: DDPMModel) -> tuple[np.ndarray, np.ndarray]:
    kernel = np.asarray(model.backbone.linear.kernel[...], dtype=np.float64)
    bias = np.asarray(model.backbone.linear.bias[...], dtype=np.float64)
    return kernel, bias


_STATE = jnp.array([[0.3, -1.2, 0.8], [1.5, 0.4, -0.6]], dtype=jnp.float32)
_TIMESTEPS = jnp.array([7, 2], dtype=jnp.int32)
_TARGET = jnp.array([[1.0, 0.5, -0.5], [-1.0, 0.0, 2.0]], dtype=jnp.float32)


class TestPotentialGuidedPrediction:
    """``prediction`` with ``potential_guidance`` moves epsilon by ``sigma_t w_t g``."""

    def test_a_state_potential_moves_epsilon_by_its_gradient_at_the_state(self):
        """At ``x_t``, ``eps' = eps - sigma_t w g`` with ``g`` the potential's gradient."""
        model = _ddpm()
        guidance = _guidance(_Target(_TARGET), scale=2.5)

        guided = model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance)

        schedule = _schedule_64(model)
        kernel, bias = _weights_64(model)
        sigma = schedule["sigma"][np.asarray(_TIMESTEPS)][:, None]
        with jax.enable_x64(True):

            def expected_of(x, kernel, bias, target, sigma):
                return x @ kernel + bias - sigma * 2.5 * (target - x)

            inputs = (
                jnp.asarray(np.asarray(_STATE, dtype=np.float64)),
                jnp.asarray(kernel),
                jnp.asarray(bias),
                jnp.asarray(np.asarray(_TARGET, dtype=np.float64)),
                jnp.asarray(sigma),
            )
            expected = np.asarray(expected_of(*inputs))
            condition = mixed_condition_number(expected_of, *inputs)
        assert_forward_error(
            guided, expected, condition=condition, what="epsilon guided at the state"
        )

    @pytest.mark.parametrize("prediction_type", ["epsilon", "x0", "v"])
    def test_every_prediction_type_carries_the_same_epsilon_shift(self, prediction_type):
        """The guided prediction of any type is the type of ``eps - sigma_t w g``."""
        model = _ddpm(prediction_type)
        guidance = _guidance(_Target(_TARGET), scale=2.5)

        guided = model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance)
        unguided = model.prediction(_STATE, _TIMESTEPS)

        schedule = _schedule_64(model)
        index = np.asarray(_TIMESTEPS)
        signal = schedule["sqrt_alphas_cumprod"][index][:, None]
        sigma = schedule["sigma"][index][:, None]
        to_noise = {
            "epsilon": lambda p, x, a, s: p,
            "x0": lambda p, x, a, s: (x - a * p) / s,
            "v": lambda p, x, a, s: a * p + s * x,
        }[prediction_type]
        from_noise = {
            "epsilon": lambda e, x, a, s: e,
            "x0": lambda e, x, a, s: (x - s * e) / a,
            "v": lambda e, x, a, s: a * e - s * (x - s * e) / a,
        }[prediction_type]
        with jax.enable_x64(True):

            def expected_of(prediction, x, target, signal, sigma):
                noise = to_noise(prediction, x, signal, sigma)
                return from_noise(noise - sigma * 2.5 * (target - x), x, signal, sigma)

            inputs = (
                jnp.asarray(np.asarray(unguided, dtype=np.float64)),
                jnp.asarray(np.asarray(_STATE, dtype=np.float64)),
                jnp.asarray(np.asarray(_TARGET, dtype=np.float64)),
                jnp.asarray(signal),
                jnp.asarray(sigma),
            )
            expected = np.asarray(expected_of(*inputs))
            condition = mixed_condition_number(expected_of, *inputs)
        assert_forward_error(
            guided,
            expected,
            condition=condition,
            what=f"guided {prediction_type} prediction",
        )

    def test_a_clean_estimate_potential_differentiates_through_the_denoiser(self):
        """At the clean estimate, ``g`` is the gradient in ``x_t`` of ``r(x0_hat(x_t))``."""
        model = _ddpm()
        guidance = _guidance(_Target(_TARGET), scale=2.5, evaluated_at="clean_estimate")

        guided = model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance)

        schedule = _schedule_64(model)
        kernel, bias = _weights_64(model)
        index = np.asarray(_TIMESTEPS)
        signal = schedule["sqrt_alphas_cumprod"][index][:, None]
        sigma = schedule["sigma"][index][:, None]
        with jax.enable_x64(True):

            def expected_of(x, kernel, bias, target, signal, sigma):
                def potential_of_state(state):
                    clean = (state - sigma * (state @ kernel + bias)) / signal
                    return -0.5 * jnp.sum(jnp.square(clean - target))

                gradient = jax.grad(potential_of_state)(x)
                return x @ kernel + bias - sigma * 2.5 * gradient

            inputs = (
                jnp.asarray(np.asarray(_STATE, dtype=np.float64)),
                jnp.asarray(kernel),
                jnp.asarray(bias),
                jnp.asarray(np.asarray(_TARGET, dtype=np.float64)),
                jnp.asarray(signal),
                jnp.asarray(sigma),
            )
            expected = np.asarray(expected_of(*inputs))
            condition = mixed_condition_number(expected_of, *inputs)
        assert_forward_error(
            guided, expected, condition=condition, what="epsilon guided at the clean estimate"
        )

    def test_a_weight_table_is_read_at_each_samples_timestep(self):
        """A ``(num_timesteps,)`` table weights each sample by its own timestep's entry."""
        model = _ddpm()
        table = jnp.linspace(0.5, 5.0, STEPS, dtype=jnp.float32)
        unguided = model.prediction(_STATE, _TIMESTEPS)
        tabled = model.prediction(
            _STATE, _TIMESTEPS, potential_guidance=_guidance(_Target(_TARGET), scale=table)
        )
        for row, step in enumerate(np.asarray(_TIMESTEPS)):
            scalar = model.prediction(
                _STATE,
                _TIMESTEPS,
                potential_guidance=_guidance(_Target(_TARGET), scale=table[step]),
            )
            assert jnp.array_equal(tabled[row], scalar[row])
            assert not jnp.array_equal(tabled[row], unguided[row])

    def test_a_disabled_extension_leaves_the_prediction_unchanged(self):
        """``enabled=False`` reads the unguided prediction."""
        model = _ddpm()
        guidance = _guidance(_Target(_TARGET), scale=2.5)
        guidance.enabled = False
        assert jnp.array_equal(
            model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance),
            model.prediction(_STATE, _TIMESTEPS),
        )

    def test_a_potential_returns_one_value_per_sample(self):
        """A potential summed over the batch is refused: per-sample values keep rows apart."""
        model = _ddpm()
        guidance = _guidance(lambda z, *, t: jnp.sum(z))
        with pytest.raises(ValueError, match="one value per sample"):
            model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance)

    def test_a_weight_table_has_one_entry_per_timestep(self):
        """A table of the wrong length is refused before it is indexed."""
        model = _ddpm()
        guidance = _guidance(_Target(_TARGET), scale=jnp.ones(STEPS + 1))
        with pytest.raises(ValueError, match="num_timesteps"):
            model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance)

    def test_the_dps_step_is_the_unguided_step_less_zeta_times_the_measurement_gradient(self):
        """With ``w_t = zeta sqrt(alpha_t) / beta_t``, an ancestral step is DPS's step.

        DPS (Chung et al. 2023, Algorithm 1; InverseBench ``algo/dps.py``, ``x_next -= ll_grad *
        self.scale``) takes the unguided step, then subtracts ``zeta`` times the gradient in
        ``x_t`` of ``|y - A x0_hat(x_t)|``. The epsilon shift moves the posterior mean by
        ``beta_t / sqrt(alpha_t) w_t g``, so this weight table makes the two steps one.
        """
        zeta = 0.7
        model = _ddpm()
        operator = jnp.array([[1.0, 0.0], [0.5, 1.0], [0.0, -1.0]], dtype=jnp.float32)
        measurement = jnp.array([[0.2, -0.4], [1.0, 0.3]], dtype=jnp.float32)
        table = zeta * jnp.sqrt(model.alphas) / model.betas
        guidance = _guidance(
            _Measurement(operator, measurement), scale=table, evaluated_at="clean_estimate"
        )

        guided_mean = model.p_mean_variance(
            model.prediction(_STATE, _TIMESTEPS, potential_guidance=guidance),
            _STATE,
            _TIMESTEPS,
        )["mean"]

        schedule = _schedule_64(model)
        kernel, bias = _weights_64(model)
        index = np.asarray(_TIMESTEPS)
        with jax.enable_x64(True):

            def expected_of(x, kernel, bias, operator, measurement, betas):
                alphas = 1.0 - betas
                alphas_cumprod = jnp.cumprod(alphas)
                alphas_cumprod_prev = jnp.concatenate([jnp.ones(1), alphas_cumprod[:-1]])
                at = lambda values: values[jnp.asarray(index)][:, None]
                signal, sigma = jnp.sqrt(at(alphas_cumprod)), jnp.sqrt(1.0 - at(alphas_cumprod))
                coef1 = at(betas) * jnp.sqrt(at(alphas_cumprod_prev)) / (1.0 - at(alphas_cumprod))
                coef2 = (
                    (1.0 - at(alphas_cumprod_prev))
                    * jnp.sqrt(at(alphas))
                    / (1.0 - at(alphas_cumprod))
                )

                def clean_of(state):
                    return (state - sigma * (state @ kernel + bias)) / signal

                def misfit(state):
                    return jnp.sum(
                        jnp.linalg.norm(measurement - clean_of(state) @ operator, axis=-1)
                    )

                unguided_mean = coef1 * clean_of(x) + coef2 * x
                return unguided_mean - zeta * jax.grad(misfit)(x)

            inputs = (
                jnp.asarray(np.asarray(_STATE, dtype=np.float64)),
                jnp.asarray(kernel),
                jnp.asarray(bias),
                jnp.asarray(np.asarray(operator, dtype=np.float64)),
                jnp.asarray(np.asarray(measurement, dtype=np.float64)),
                jnp.asarray(schedule["betas"]),
            )
            expected = np.asarray(expected_of(*inputs))
            condition = mixed_condition_number(expected_of, *inputs)
        assert_forward_error(
            guided_mean, expected, condition=condition, what="DPS step through the weight table"
        )


def _draw(model: DDPMModel, scheduler: str, guidance: PotentialGuidanceExtension | None):
    return model.sample(
        2, rngs=nnx.Rngs(3), scheduler=scheduler, steps=4, potential_guidance=guidance
    )


class TestPotentialGuidedSampling:
    """The ancestral and DDIM samplers take ``potential_guidance`` as a traced option."""

    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_a_zero_weight_draws_the_unguided_samples(self, scheduler):
        """``w = 0`` adds nothing, so the draw is the unguided draw."""
        model = _ddpm()
        guided = _draw(model, scheduler, _guidance(_Target(_TARGET), scale=0.0))
        assert jnp.array_equal(guided, _draw(model, scheduler, None))

    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_guidance_moves_the_draw_toward_the_target(self, scheduler):
        """A target potential with a large weight pulls the samples toward the target."""
        model = _ddpm()
        unguided = _draw(model, scheduler, None)
        guided = _draw(model, scheduler, _guidance(_Target(_TARGET), scale=50.0))
        distance = lambda samples: float(jnp.mean(jnp.square(samples - _TARGET)))
        assert distance(guided) < distance(unguided)

    @pytest.mark.parametrize("step_scale", [None, 0.1])
    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_a_new_measurement_and_weight_compile_nothing(self, scheduler, step_scale):
        """Measurements and weights are traced: a second draw with new ones reuses the loop."""
        model = _ddpm()
        first = _draw(
            model, scheduler, _guidance(_Target(_TARGET), scale=2.0, step_scale=step_scale)
        )
        new_guidance = _guidance(_Target(_TARGET + 1.0), scale=3.5, step_scale=step_scale)
        with expect_compiles(0):
            second = _draw(model, scheduler, new_guidance)
        assert not jnp.array_equal(first, second)

    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_a_new_post_processing_step_size_compiles_nothing(self, scheduler):
        """The final step's size is a weight like ``scale``: a new value reuses the loop."""
        model = _ddpm()
        target = _Target(_TARGET)
        first = _draw(model, scheduler, _guidance(target, scale=2.0, step_scale=0.1))
        with expect_compiles(0):
            second = _draw(model, scheduler, _guidance(target, scale=2.0, step_scale=0.3))
        assert not jnp.array_equal(first, second)

    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_the_draw_ends_with_the_extensions_post_processing(self, scheduler):
        """The sampler applies ``post_process_sample`` once, to the samples its loop returns.

        Only ``post_process_sample`` reads ``step_scale``, so the draw with it is the draw
        without it, post-processed. The reference is that step, in float64, on the draw
        without it.
        """
        model = _ddpm()
        target = _Target(_TARGET)
        unprocessed = _draw(model, scheduler, _guidance(target, scale=2.0, gradient_clip=1.0))
        guidance = _guidance(target, scale=2.0, gradient_clip=1.0, step_scale=0.1)

        drawn = _draw(model, scheduler, guidance)

        with jax.enable_x64(True):
            step = lambda z: guidance.post_process_sample(z, {})
            start = jnp.asarray(np.asarray(unprocessed, dtype=np.float64))
            expected = np.asarray(step(start))
            condition = mixed_condition_number(step, start)
        assert_forward_error(drawn, expected, condition=condition, what="post-processed draw")

    def test_the_ddim_model_samples_with_guidance(self):
        """``DDIMModel.sample`` passes the guidance to its DDIM loop."""
        model = _ddim()
        unguided = model.sample(2, rngs=nnx.Rngs(3))
        guided = model.sample(
            2, rngs=nnx.Rngs(3), potential_guidance=_guidance(_Target(_TARGET), scale=50.0)
        )
        distance = lambda samples: float(jnp.mean(jnp.square(samples - _TARGET)))
        assert distance(guided) < distance(unguided)

    @pytest.mark.parametrize("step_scale", [None, 0.1])
    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_vmap_over_measurements_matches_the_unbatched_draws(self, scheduler, step_scale):
        """Mapping a draw over per-draw targets gives each target's own draw.

        With a ``step_scale`` the mapped draw includes the final post-processing step.
        """
        model = _ddpm()
        targets = jnp.stack([_TARGET, _TARGET + 1.0])

        def draw_for(target: jax.Array) -> jax.Array:
            guidance = _guidance(_Target(target), scale=2.0, step_scale=step_scale)
            return _draw(model, scheduler, guidance)

        mapped = jax.vmap(draw_for)(targets)
        for index in range(targets.shape[0]):
            assert jnp.array_equal(mapped[index], draw_for(targets[index]))

    @pytest.mark.parametrize("step_scale", [None, 0.1])
    @pytest.mark.parametrize("scheduler", ["ddpm", "ddim"])
    def test_grad_flows_through_a_potential_parameter(self, scheduler, step_scale):
        """The draw is affine in a linear potential's coefficients: grad equals the difference.

        With ``r(z) = <c, z>`` at the state, ``g = c`` does not depend on the state, and the
        linear denoiser keeps every step affine in ``c``; the unclipped final step adds
        ``step_scale * w_0 * c``, also affine. So ``f(c + d) - f(c)`` is the directional
        derivative exactly.
        """

        class _Linear(nnx.Module):
            def __init__(self, coefficients: jax.Array) -> None:
                self.coefficients = nnx.Variable(coefficients)

            def __call__(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
                del t
                return jnp.sum(z * self.coefficients[...], axis=-1)

        def total(coefficients: jax.Array) -> jax.Array:
            guidance = _guidance(_Linear(coefficients), scale=1.5, step_scale=step_scale)
            return jnp.sum(_draw(model, scheduler, guidance))

        with jax.enable_x64(True):
            model = _in_float64(_ddpm())
            coefficients = jnp.array([0.4, -0.2, 0.1], dtype=jnp.float64)
            direction = jnp.array([1.0, 0.5, -1.0], dtype=jnp.float64)
            gradient = jax.grad(total)(coefficients)
            directional = np.asarray(jnp.vdot(gradient, direction))
            base, moved = total(coefficients), total(coefficients + direction)
            difference = lambda a, b: a - b
            expected = np.asarray(difference(moved, base))
            condition = mixed_condition_number(difference, moved, base)
        assert gradient.dtype == jnp.float64
        assert_forward_error(
            directional,
            expected,
            condition=condition,
            what="directional derivative of a guided draw in a potential parameter",
        )


class TestClassifierPotential:
    """Classifier guidance is the potential ``log softmax(classifier(z, t))[label]``."""

    @pytest.fixture
    def classifier(self):
        return _Classifier(rngs=nnx.Rngs(5))

    def test_the_value_is_the_log_probability_of_each_samples_label(self, classifier):
        """One value per sample, the log-softmax entry of that sample's label."""
        labels = jnp.array([2, 0], dtype=jnp.int32)
        potential = ClassifierPotential(classifier, labels)

        values = potential(_STATE, t=_TIMESTEPS)

        logits = np.asarray(classifier(_STATE, _TIMESTEPS), dtype=np.float64)
        with jax.enable_x64(True):

            def expected_of(logits):
                log_probabilities = jax.nn.log_softmax(logits, axis=-1)
                return log_probabilities[jnp.arange(2), np.asarray(labels)]

            expected = np.asarray(expected_of(jnp.asarray(logits)))
            condition = mixed_condition_number(expected_of, jnp.asarray(logits))
        assert values.shape == (2,)
        assert_forward_error(
            values, expected, condition=condition, what="classifier log-probability"
        )

    def test_a_samples_gradient_reads_only_that_sample(self, classifier):
        """Rows do not couple: no batch mean, so changing one sample leaves another's gradient."""
        potential = ClassifierPotential(classifier, jnp.array([2, 0], dtype=jnp.int32))
        guidance = _guidance(potential)
        moved = _STATE.at[1].set(jnp.array([5.0, -3.0, 2.0]))

        before = guidance.gradient(_STATE, t=_TIMESTEPS)
        after = guidance.gradient(moved, t=_TIMESTEPS)

        assert jnp.array_equal(before[0], after[0])
        assert not jnp.array_equal(before[1], after[1])

    def test_new_labels_compile_nothing(self, classifier):
        """The labels are an array field, so a draw for other labels reuses the loop."""
        model = _ddpm()
        first = _draw(
            model, "ddpm", _guidance(ClassifierPotential(classifier, jnp.array([2, 0])), scale=9.0)
        )
        with expect_compiles(0):
            second = _draw(
                model,
                "ddpm",
                _guidance(ClassifierPotential(classifier, jnp.array([1, 3])), scale=9.0),
            )
        assert not jnp.array_equal(first, second)
