"""Tests for injected diffusion backbones, prediction parameterizations, and batch-invariant guidance."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    DDPMConfig,
    DecoderConfig,
    DiffusionConfig,
    DiTConfig,
    DynamicThresholdConfig,
    EncoderConfig,
    LatentDiffusionConfig,
    NoiseScheduleConfig,
    PotentialGuidanceConfig,
    ScoreDiffusionConfig,
    StableDiffusionConfig,
    StaticThresholdConfig,
    UNet1DBackboneConfig,
    UNet2DConditionBackboneConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.core.sampling.diffusion import (
    convert_discrete_prediction,
    DDIMStep,
    DDPMStep,
    DiffusionStep,
    StepInfo,
)
from artifex.generative_models.extensions import PotentialGuidanceExtension
from artifex.generative_models.models.diffusion.base import DiffusionModel
from artifex.generative_models.models.diffusion.consistency import (
    ConsistencyConfig,
    ConsistencyModel,
)
from artifex.generative_models.models.diffusion.ddim import DDIMModel
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.diffusion.dit import DiTModel
from artifex.generative_models.models.diffusion.guidance import ClassifierPotential
from artifex.generative_models.models.diffusion.latent import LDMModel
from artifex.generative_models.models.diffusion.score import ScoreDiffusionModel
from artifex.generative_models.models.diffusion.stable_diffusion import StableDiffusionModel
from artifex.generative_models.models.diffusion.stable_diffusion_pipeline import (
    StableDiffusionPipeline,
)


class _InjectedTrajectoryBackbone(nnx.Module):
    """Domain-agnostic 3D tensor denoiser for testing injected nnx.Module backbones."""

    def __init__(self, features: int, hidden_dim: int = 16, *, rngs: nnx.Rngs) -> None:
        self.in_proj = nnx.Linear(features, hidden_dim, rngs=rngs)
        self.time_proj = nnx.Linear(1, hidden_dim, rngs=rngs)
        self.cond_proj = nnx.Linear(4, hidden_dim, rngs=rngs)
        self.out_proj = nnx.Linear(hidden_dim, features, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        del kwargs
        t_emb = self.time_proj(timesteps.astype(x.dtype)[:, None, None, None])
        h = nnx.silu(self.in_proj(x) + t_emb)
        if conditioning is not None:
            c_emb = self.cond_proj(conditioning)[:, None, None, :]
            h = h + c_emb
        return self.out_proj(h)


class _ConstantBackbone(nnx.Module):
    """Predicts one value everywhere, whatever the input."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, x: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
        del timesteps, kwargs
        return jnp.full_like(x, self.value)


_UNIT_INTERVAL = StaticThresholdConfig(min_value=-1.0, max_value=1.0)


class _QuadraticClassifier(nnx.Module):
    """Nonlinear classifier with non-constant per-sample input gradients; it ignores ``t``."""

    def __init__(self, in_features: int, num_classes: int, *, rngs: nnx.Rngs) -> None:
        self.proj = nnx.Linear(in_features, num_classes, rngs=rngs)

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        del t
        flat = x.reshape(x.shape[0], -1)
        return self.proj(flat + 0.5 * jnp.square(flat))


def _unet1d_backbone_config() -> UNet1DBackboneConfig:
    return UNet1DBackboneConfig(
        name="unet1d_8_16",
        hidden_dims=(8, 16),
        activation="silu",
        in_channels=1,
    )


def _schedule_config(num_timesteps: int = 100) -> NoiseScheduleConfig:
    return NoiseScheduleConfig(
        name="cosine_schedule",
        schedule_type="cosine",
        num_timesteps=num_timesteps,
        beta_start=1e-4,
        beta_end=2e-2,
    )


class TestInjectedDiffusionBackbone:
    """Verify optional nnx.Module backbone injection across DiffusionModel, DDPMModel, and DDIMModel."""

    def test_injected_backbone_uses_none_config_backbone_and_supports_3d_shapes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Injecting an nnx.Module backbone leaves config.backbone=None and skips create_backbone."""
        factory_calls = 0

        def _forbidden_factory(*args: Any, **kwargs: Any) -> nnx.Module:
            nonlocal factory_calls
            del args, kwargs
            factory_calls += 1
            raise AssertionError("create_backbone should not run when backbone is injected")

        monkeypatch.setattr(
            "artifex.generative_models.models.diffusion.base.create_backbone",
            _forbidden_factory,
        )

        rngs = nnx.Rngs(default=jax.random.key(7))
        injected = _InjectedTrajectoryBackbone(features=3, hidden_dim=12, rngs=rngs)
        config = DDIMConfig(
            name="trajectory_ddim",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=100),
            input_shape=(4, 8, 3),
            eta=0.0,
            num_inference_steps=50,
        )
        restored_cfg = DDIMConfig.from_dict(config.to_dict())
        assert restored_cfg.backbone is None

        model = DDIMModel(config, rngs=rngs, backbone=injected)
        assert factory_calls == 0
        assert model.backbone is injected

        x = jax.random.normal(jax.random.key(1), (2, 4, 8, 3)) * 12.0
        cond = jax.random.normal(jax.random.key(2), (2, 4))
        losses = model.loss_fn(
            {"x": x, "conditioning": cond},
            rngs=nnx.Rngs(default=jax.random.key(3)),
        )
        assert jnp.isfinite(losses["total_loss"])

        compiled_sample = nnx.jit(
            lambda m: m.sample(
                2,
                steps=50,
                eta=0.0,
                rngs=nnx.Rngs(default=jax.random.key(5)),
            )
        )
        samples = compiled_sample(model)
        assert samples.shape == (2, 4, 8, 3)
        assert jnp.all(jnp.isfinite(samples))

    def test_ddim_without_a_projection_preserves_unbounded_coordinates(self) -> None:
        """Without an x0_projection, DDIM sampling does not clamp physical targets to [-1, 1]."""

        rngs = nnx.Rngs(default=jax.random.key(13))
        config = DDIMConfig(
            name="unbounded_x0_ddim",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=100),
            input_shape=(4, 2),
            prediction_type="x0",
            eta=0.0,
            num_inference_steps=50,
        )
        model = DDIMModel(config, rngs=rngs, backbone=_ConstantBackbone(25.0))
        samples = model.sample(2, steps=50, eta=0.0, rngs=nnx.Rngs(default=jax.random.key(14)))
        assert float(jnp.min(samples)) > 20.0

    def test_backbone_exclusivity_and_type_validation(self) -> None:
        """DiffusionModel rejects missing both backbones, specifying both, or non-Module injection."""
        no_backbone_cfg = DiffusionConfig(
            name="missing_both",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=20),
            input_shape=(8, 1),
        )
        with pytest.raises(ValueError, match="backbone config is required"):
            DiffusionModel(no_backbone_cfg, rngs=nnx.Rngs(0))

        with pytest.raises(TypeError, match="nnx.Module"):
            DiffusionModel(
                no_backbone_cfg,
                rngs=nnx.Rngs(0),
                backbone=lambda x, t: x,  # type: ignore[arg-type]  # intentional non-Module callable to verify TypeError
            )

        both_cfg = DiffusionConfig(
            name="both_backbones",
            backbone=_unet1d_backbone_config(),
            noise_schedule=_schedule_config(num_timesteps=20),
            input_shape=(8, 1),
        )
        injected = _InjectedTrajectoryBackbone(features=1, hidden_dim=8, rngs=nnx.Rngs(0))
        with pytest.raises(ValueError, match=r"config\.backbone must be None"):
            DiffusionModel(both_cfg, rngs=nnx.Rngs(0), backbone=injected)

    def test_stateful_batchnorm_and_dropout_backbone_across_diffusion_sampling_scans(self) -> None:
        """Samplers evaluate train-mode BatchNorm + Dropout backbones in deterministic eval mode via nnx.view."""

        class _StatefulDenoiser(nnx.Module):
            def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
                self.in_proj = nnx.Linear(dim, 12, rngs=rngs)
                self.t_proj = nnx.Linear(1, 12, rngs=rngs)
                self.bn = nnx.BatchNorm(12, rngs=rngs)
                self.dropout = nnx.Dropout(rate=0.15, rngs=rngs)
                self.out_proj = nnx.Linear(12, dim, rngs=rngs)

            def __call__(self, x: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
                del kwargs
                h = self.in_proj(x) + self.t_proj(timesteps.astype(x.dtype)[:, None])
                h = self.bn(h)
                h = self.dropout(nnx.silu(h))
                return self.out_proj(h)

        ddpm_rngs = nnx.Rngs(default=jax.random.key(101))
        ddpm_backbone = _StatefulDenoiser(dim=4, rngs=ddpm_rngs)
        ddpm_cfg = DDPMConfig(
            name="stateful_ddpm",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=6),
            input_shape=(4,),
        )
        ddpm = DDPMModel(ddpm_cfg, rngs=ddpm_rngs, backbone=ddpm_backbone)
        ddpm.train()

        count_before = int(ddpm_backbone.dropout.rngs.count[...])
        bn_mean_before = ddpm_backbone.bn.mean[...].copy()
        out_gen = nnx.jit(lambda m: m.sample(3, rngs=nnx.Rngs(default=jax.random.key(1))))(ddpm)
        assert out_gen.shape == (3, 4)
        assert jnp.all(jnp.isfinite(out_gen))
        assert int(ddpm_backbone.dropout.rngs.count[...]) == count_before
        assert jnp.array_equal(ddpm_backbone.bn.mean[...], bn_mean_before)
        assert ddpm_backbone.dropout.deterministic is False

        out_ddim_via_ddpm = nnx.jit(
            lambda m: m.sample(3, scheduler="ddim", steps=4, rngs=nnx.Rngs(2))
        )(ddpm)
        assert out_ddim_via_ddpm.shape == (3, 4)
        assert int(ddpm_backbone.dropout.rngs.count[...]) == count_before
        assert jnp.array_equal(ddpm_backbone.bn.mean[...], bn_mean_before)

        ddim_rngs = nnx.Rngs(default=jax.random.key(202))
        ddim_backbone = _StatefulDenoiser(dim=4, rngs=ddim_rngs)
        ddim_cfg = DDIMConfig(
            name="stateful_ddim",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=12),
            input_shape=(4,),
            eta=0.2,
            num_inference_steps=4,
        )
        ddim = DDIMModel(ddim_cfg, rngs=ddim_rngs, backbone=ddim_backbone)
        ddim.train()

        ddim_count_0 = int(ddim_backbone.dropout.rngs.count[...])
        ddim_bn_0 = ddim_backbone.bn.mean[...].copy()
        sampled = nnx.jit(
            lambda m: m.sample(3, steps=4, eta=0.2, rngs=nnx.Rngs(default=jax.random.key(3)))
        )(ddim)
        encoded = nnx.jit(lambda m, x: m.ddim_reverse(x, ddim_steps=4))(ddim, sampled)
        assert sampled.shape == (3, 4)
        assert encoded.shape == (3, 4)
        assert jnp.all(jnp.isfinite(encoded))
        assert int(ddim_backbone.dropout.rngs.count[...]) == ddim_count_0
        assert jnp.array_equal(ddim_backbone.bn.mean[...], ddim_bn_0)
        assert ddim_backbone.dropout.deterministic is False

        # Verify pure JAX closures (jax.jit, jax.vmap, jax.grad) compose identically with
        # eager and nnx.jit execution without cross-trace graph extraction errors.
        out_gen_jax_jit = jax.jit(lambda k: ddpm.sample(3, rngs=nnx.Rngs(default=k)))(
            jax.random.key(1)
        )
        out_ddim_jax_jit = jax.jit(
            lambda k: ddim.sample(3, steps=4, eta=0.2, rngs=nnx.Rngs(default=k))
        )(jax.random.key(3))
        encoded_jax_jit = jax.jit(lambda x: ddim.ddim_reverse(x, ddim_steps=4))(sampled)
        encoded_vmap = jax.vmap(lambda x_row: ddim.ddim_reverse(x_row[None, :], ddim_steps=4)[0])(
            sampled
        )
        grad_reverse = jax.grad(lambda x: jnp.sum(ddim.ddim_reverse(x, ddim_steps=4)))(sampled)
        assert_forward_error(
            out_gen_jax_jit, out_gen, condition=1.0, what="DDPM jax.jit vs nnx.jit"
        )
        assert_forward_error(
            out_ddim_jax_jit, sampled, condition=1.0, what="DDIM jax.jit vs nnx.jit"
        )
        assert_forward_error(
            encoded_jax_jit, encoded, condition=1.0, what="ddim_reverse jax.jit vs nnx.jit"
        )
        assert jnp.all(jnp.isfinite(encoded_vmap))
        assert jnp.all(jnp.isfinite(grad_reverse))
        assert int(ddim_backbone.dropout.rngs.count[...]) == ddim_count_0


class TestDiffusionSampleEntryPoint:
    """``sample`` is the one sampling method of the diffusion models."""

    @pytest.mark.parametrize("x0_projection", [_UNIT_INTERVAL, None])
    @pytest.mark.parametrize(
        ("model_class", "config_class"),
        [
            (DiffusionModel, DiffusionConfig),
            (DDPMModel, DDPMConfig),
        ],
    )
    def test_sample_projects_as_the_config_says(
        self,
        model_class: type[DiffusionModel],
        config_class: type[DiffusionConfig],
        x0_projection: StaticThresholdConfig | None,
    ) -> None:
        """``sample`` projects the clean-signal estimate (x0 = 25) exactly when the config sets one.

        The last step returns ``coef1[0] * x0`` (``coef2[0]`` is 0), so a unit-interval projection
        bounds every sample by ``coef1[0]``, while without one the samples stay above 1.
        """
        config = config_class(
            name="constant_x0",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=5),
            input_shape=(4, 2),
            prediction_type="x0",
            x0_projection=x0_projection,
        )
        model = model_class(config, rngs=nnx.Rngs(0), backbone=_ConstantBackbone(25.0))

        samples = model.sample(2, rngs=nnx.Rngs(1))

        assert samples.shape == (2, 4, 2)
        assert float(model.posterior_mean_coef2[0]) == 0.0
        if x0_projection is None:
            assert float(jnp.min(samples)) > 1.0
        else:
            bound = float(model.posterior_mean_coef1[0])
            assert float(jnp.max(jnp.abs(samples))) <= bound

    def test_ddim_sample_with_the_ddpm_scheduler_runs_the_ancestral_sampler(self) -> None:
        """``scheduler="ddpm"`` on a DDIM model runs DDPM's ancestral sampler, not DDIM."""
        config = DDIMConfig(
            name="ddim_with_ddpm_scheduler",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=12),
            input_shape=(4, 8, 3),
            eta=0.0,
            num_inference_steps=4,
        )
        backbone = _InjectedTrajectoryBackbone(features=3, hidden_dim=8, rngs=nnx.Rngs(0))
        model = DDIMModel(config, rngs=nnx.Rngs(0), backbone=backbone)

        ancestral = DiffusionModel.sample(model, 2, rngs=nnx.Rngs(5))
        with_ddpm_scheduler = model.sample(2, rngs=nnx.Rngs(5), scheduler="ddpm")
        with_ddim = model.sample(2, rngs=nnx.Rngs(5))

        assert jnp.array_equal(with_ddpm_scheduler, ancestral)
        assert not jnp.array_equal(with_ddim, ancestral)

    @pytest.mark.parametrize("scheduler", ["ddim", "ddpm"])
    def test_ddim_draws_the_shape_given_at_the_call(self, scheduler: str) -> None:
        """A shape given at the call replaces the configured shape with either sampler."""
        config = DDIMConfig(
            name="ddim_with_a_call_shape",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=12),
            input_shape=(4, 8, 3),
            eta=0.0,
            num_inference_steps=4,
        )
        backbone = _InjectedTrajectoryBackbone(features=3, hidden_dim=8, rngs=nnx.Rngs(0))
        model = DDIMModel(config, rngs=nnx.Rngs(0), backbone=backbone)

        samples = model.sample(2, rngs=nnx.Rngs(5), shape=(6, 5, 3), scheduler=scheduler)

        assert samples.shape == (2, 6, 5, 3)
        assert jnp.all(jnp.isfinite(samples))


class TestPredictionParameterizationsAndMinSNR:
    """Verify epsilon, x0, and v parameterizations plus Min-SNR-gamma weighting."""

    def test_diffusion_config_owns_and_validates_prediction_type_and_snr_gamma(self) -> None:
        """Base DiffusionConfig directly owns and validates prediction_type and snr_gamma."""
        cfg = DiffusionConfig(
            name="base_v_snr",
            backbone=None,
            noise_schedule=_schedule_config(20),
            input_shape=(8, 1),
            prediction_type="v",
            snr_gamma=5.0,
        )
        assert cfg.prediction_type == "v"
        assert cfg.snr_gamma == 5.0

        with pytest.raises(ValueError, match="prediction_type"):
            DiffusionConfig(
                name="bad_pred",
                backbone=None,
                noise_schedule=_schedule_config(20),
                input_shape=(8, 1),
                prediction_type="score",  # type: ignore[arg-type]  # intentional invalid literal to verify runtime ValueError
            )

        with pytest.raises(ValueError, match="snr_gamma"):
            DiffusionConfig(
                name="bad_snr",
                backbone=None,
                noise_schedule=_schedule_config(20),
                input_shape=(8, 1),
                snr_gamma=0.0,
            )

    def test_v_prediction_round_trip_satisfies_lapack_forward_error(self) -> None:
        """Orthogonal (x0, eps) <-> (x_t, v_t) conversions must agree with float64 to < 30*kappa*u."""
        config = DDPMConfig(
            name="v_roundtrip",
            backbone=_unet1d_backbone_config(),
            noise_schedule=_schedule_config(num_timesteps=100),
            input_shape=(8, 1),
            prediction_type="v",
        )
        model = DDPMModel(config, rngs=nnx.Rngs(0))

        k1, k2 = jax.random.split(jax.random.key(29))
        x0_32 = jax.random.normal(k1, (4, 8, 1), dtype=jnp.float32) * 5.0
        eps_32 = jax.random.normal(k2, (4, 8, 1), dtype=jnp.float32)
        t = jnp.array([0, 17, 53, 99], dtype=jnp.int32)

        x_t_32 = model.q_sample(x0_32, t, noise=eps_32)
        v_32 = model.predict_v(x0_32, t, eps_32)
        rec_x0_32 = model.predict_start_from_v(x_t_32, t, v_32)
        rec_eps_32 = model.predict_noise_from_v(x_t_32, t, v_32)

        sqrt_alpha_32 = model._extract_into_tensor(model.sqrt_alphas_cumprod, t, x0_32.shape)
        sqrt_one_minus_32 = model._extract_into_tensor(
            model.sqrt_one_minus_alphas_cumprod, t, x0_32.shape
        )

        with jax.enable_x64(True):
            x0_64 = x0_32.astype(jnp.float64)
            eps_64 = eps_32.astype(jnp.float64)
            sa_64 = sqrt_alpha_32.astype(jnp.float64)
            som_64 = sqrt_one_minus_32.astype(jnp.float64)

            def _recover_x0_64(
                x0_in: jax.Array,
                eps_in: jax.Array,
                sa_in: jax.Array,
                som_in: jax.Array,
            ) -> jax.Array:
                xt = sa_in * x0_in + som_in * eps_in
                vt = sa_in * eps_in - som_in * x0_in
                return sa_in * xt - som_in * vt

            def _recover_eps_64(
                x0_in: jax.Array,
                eps_in: jax.Array,
                sa_in: jax.Array,
                som_in: jax.Array,
            ) -> jax.Array:
                xt = sa_in * x0_in + som_in * eps_in
                vt = sa_in * eps_in - som_in * x0_in
                return som_in * xt + sa_in * vt

            ref_x0_64 = _recover_x0_64(x0_64, eps_64, sa_64, som_64)
            ref_eps_64 = _recover_eps_64(x0_64, eps_64, sa_64, som_64)
            kappa_x0 = mixed_condition_number(_recover_x0_64, x0_64, eps_64, sa_64, som_64)
            kappa_eps = mixed_condition_number(_recover_eps_64, x0_64, eps_64, sa_64, som_64)

        assert_forward_error(rec_x0_32, ref_x0_64, condition=kappa_x0, what="predict_start_from_v")
        assert_forward_error(
            rec_eps_32, ref_eps_64, condition=kappa_eps, what="predict_noise_from_v"
        )

    def test_min_snr_gamma_is_invariant_across_epsilon_x0_and_v_parameterizations(self) -> None:
        """Min-SNR-gamma (Hang et al., ICCV 2023) yields identical effective x0 loss across targets."""
        k1, k2 = jax.random.split(jax.random.key(41))
        x_clean = jax.random.normal(k1, (6, 8, 1), dtype=jnp.float32)
        x_candidate = x_clean + 0.35 * jax.random.normal(k2, (6, 8, 1), dtype=jnp.float32)

        class _CandidateOracle(nnx.Module):
            def __init__(self, owner: DDPMModel, mode: str) -> None:
                self.schedule = owner.noise_schedule
                self.mode = mode

            def __call__(self, x_t: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
                del kwargs
                if self.mode == "x0":
                    return x_candidate
                eps_hat = self.schedule.predict_noise_from_start(x_t, timesteps, x_candidate)
                if self.mode == "epsilon":
                    return eps_hat
                return self.schedule.predict_v(x_candidate, timesteps, eps_hat)

        losses_by_mode: dict[str, jax.Array] = {}
        modes: tuple[Literal["epsilon", "x0", "v"], ...] = ("epsilon", "x0", "v")
        for mode in modes:
            cfg = DDPMConfig(
                name=f"min_snr_{mode}",
                backbone=None,
                noise_schedule=_schedule_config(num_timesteps=100),
                input_shape=(8, 1),
                prediction_type=mode,
                snr_gamma=5.0,
            )
            dummy_backbone = _InjectedTrajectoryBackbone(features=1, hidden_dim=4, rngs=nnx.Rngs(0))
            model = DDPMModel(cfg, rngs=nnx.Rngs(0), backbone=dummy_backbone)
            model.backbone = _CandidateOracle(model, mode)
            res = model.loss_fn(
                {"x": x_clean},
                rngs=nnx.Rngs(default=jax.random.key(99)),
            )
            losses_by_mode[mode] = res["total_loss"]

        rng_eval = nnx.Rngs(default=jax.random.key(99))
        t_drawn = jax.random.randint(rng_eval.timestep(), (6,), 0, 100, dtype=jnp.int32)
        noise_drawn = jax.random.normal(rng_eval.noise(), x_clean.shape, dtype=jnp.float32)

        sched_32 = create_noise_schedule(_schedule_config(num_timesteps=100))
        sa_32 = sched_32._extract_into_tensor(sched_32.sqrt_alphas_cumprod, t_drawn, x_clean.shape)
        som_32 = sched_32._extract_into_tensor(
            sched_32.sqrt_one_minus_alphas_cumprod, t_drawn, x_clean.shape
        )
        alpha_32 = sched_32.alphas_cumprod[t_drawn]
        om_32 = sched_32.one_minus_alphas_cumprod[t_drawn]

        with jax.enable_x64(True):
            xc_64 = x_clean.astype(jnp.float64)
            xhat_64 = x_candidate.astype(jnp.float64)
            eps_64 = noise_drawn.astype(jnp.float64)
            sa_64 = sa_32.astype(jnp.float64)
            som_64 = som_32.astype(jnp.float64)
            snr_64 = alpha_32.astype(jnp.float64) / om_32.astype(jnp.float64)
            weights_64 = jnp.minimum(snr_64, 5.0)
            sq_err_64 = jnp.mean(jnp.square(xhat_64 - xc_64), axis=(1, 2))
            ref_loss_64 = jnp.mean(weights_64 * sq_err_64)

            def _eps_mode_loss_64(
                xc: jax.Array,
                xh: jax.Array,
                ep: jax.Array,
                sa: jax.Array,
                som: jax.Array,
            ) -> jax.Array:
                xt = sa * xc + som * ep
                eps_pred = (xt - sa * xh) / som
                per_sample = jnp.mean(jnp.square(eps_pred - ep), axis=(1, 2))
                return jnp.mean((weights_64 / snr_64) * per_sample)

            def _v_mode_loss_64(
                xc: jax.Array,
                xh: jax.Array,
                ep: jax.Array,
                sa: jax.Array,
                som: jax.Array,
            ) -> jax.Array:
                xt = sa * xc + som * ep
                eps_pred = (xt - sa * xh) / som
                v_pred = sa * eps_pred - som * xh
                v_tgt = sa * ep - som * xc
                per_sample = jnp.mean(jnp.square(v_pred - v_tgt), axis=(1, 2))
                return jnp.mean((weights_64 / (snr_64 + 1.0)) * per_sample)

            def _x0_mode_loss_64(xc: jax.Array, xh: jax.Array) -> jax.Array:
                per_sample = jnp.mean(jnp.square(xh - xc), axis=(1, 2))
                return jnp.mean(weights_64 * per_sample)

            kappas = {
                "epsilon": mixed_condition_number(
                    _eps_mode_loss_64, xc_64, xhat_64, eps_64, sa_64, som_64
                ),
                "v": mixed_condition_number(_v_mode_loss_64, xc_64, xhat_64, eps_64, sa_64, som_64),
                "x0": mixed_condition_number(_x0_mode_loss_64, xc_64, xhat_64),
            }

        for mode, val_32 in losses_by_mode.items():
            assert_forward_error(
                val_32,
                ref_loss_64,
                condition=kappas[mode],
                what=f"Min-SNR-gamma invariance ({mode})",
            )

    @pytest.mark.parametrize("loss_type", ["l1", "huber"])
    def test_min_snr_gamma_supports_l1_and_huber_losses(self, loss_type: str) -> None:
        """Min-SNR-gamma weights elementwise L1 and Huber losses accurately against float64."""
        k1, k2 = jax.random.split(jax.random.key(67))
        x_clean = jax.random.normal(k1, (5, 6, 1), dtype=jnp.float32) * 2.0
        pred_fixed = jax.random.normal(k2, (5, 6, 1), dtype=jnp.float32)

        class _FixedOutputBackbone(nnx.Module):
            def __call__(self, x_t: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
                del x_t, timesteps, kwargs
                return pred_fixed

        cfg = DDPMConfig(
            name=f"min_snr_{loss_type}",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=100),
            input_shape=(6, 1),
            loss_type=loss_type,
            prediction_type="x0",
            snr_gamma=4.0,
        )
        model = DDPMModel(cfg, rngs=nnx.Rngs(0), backbone=_FixedOutputBackbone())
        out = model.loss_fn({"x": x_clean}, rngs=nnx.Rngs(default=jax.random.key(123)))
        loss_32 = out["total_loss"]
        assert f"{loss_type}_loss" in out

        rng_eval = nnx.Rngs(default=jax.random.key(123))
        t_drawn = jax.random.randint(rng_eval.timestep(), (5,), 0, 100, dtype=jnp.int32)
        sched_32 = create_noise_schedule(_schedule_config(num_timesteps=100))
        alpha_32 = sched_32.alphas_cumprod[t_drawn]
        om_32 = sched_32.one_minus_alphas_cumprod[t_drawn]

        with jax.enable_x64(True):
            xc_64 = x_clean.astype(jnp.float64)
            pf_64 = pred_fixed.astype(jnp.float64)
            w_64 = jnp.minimum(alpha_32.astype(jnp.float64) / om_32.astype(jnp.float64), 4.0)

            def _weighted_loss_64(
                pred_in: jax.Array, tgt_in: jax.Array, w_in: jax.Array
            ) -> jax.Array:
                diff = jnp.abs(pred_in - tgt_in)
                if loss_type == "l1":
                    elem = diff
                else:
                    elem = jnp.where(diff <= 1.0, 0.5 * jnp.square(diff), diff - 0.5)
                per_sample = jnp.mean(elem, axis=(1, 2))
                return jnp.mean(w_in * per_sample)

            ref_64 = _weighted_loss_64(pf_64, xc_64, w_64)
            kappa = mixed_condition_number(_weighted_loss_64, pf_64, xc_64, w_64)

        assert_forward_error(loss_32, ref_64, condition=kappa, what=f"Min-SNR-gamma ({loss_type})")


class TestClassifierGuidanceBatchInvariance:
    """Classifier guidance as a potential moves each sample by its own gradient only."""

    def test_classifier_guidance_is_batch_size_invariant(self) -> None:
        """``eps - 3 sigma_t grad log p(2 | x)`` of one sample is the same at B=1 and B=4."""
        rngs = nnx.Rngs(default=jax.random.key(17))
        backbone = _InjectedTrajectoryBackbone(features=2, hidden_dim=8, rngs=rngs)
        config = DiffusionConfig(
            name="guided_test",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=50),
            input_shape=(3, 4, 2),
        )
        model = DiffusionModel(config, rngs=rngs, backbone=backbone)
        classifier = _QuadraticClassifier(in_features=24, num_classes=5, rngs=rngs)

        def guidance_for(batch: int) -> PotentialGuidanceExtension:
            labels = jnp.full((batch,), 2, dtype=jnp.int32)
            return PotentialGuidanceExtension(
                PotentialGuidanceConfig(name="classifier"),
                potential=ClassifierPotential(classifier, labels),
                scale=3.0,
            )

        x_batch = jax.random.normal(jax.random.key(23), (4, 3, 4, 2), dtype=jnp.float32)
        t_batch = jnp.array([10, 20, 30, 40], dtype=jnp.int32)

        guided_b1 = model.prediction(x_batch[:1], t_batch[:1], potential_guidance=guidance_for(1))
        guided_b4 = model.prediction(x_batch, t_batch, potential_guidance=guidance_for(4))
        som0_32 = model._extract_into_tensor(
            model.sqrt_one_minus_alphas_cumprod,
            t_batch[:1],
            x_batch[:1].shape,
        )[0]

        with jax.enable_x64(True):
            x0_64 = x_batch[0].astype(jnp.float64)
            som0_64 = som0_32.astype(jnp.float64)
            w_64 = classifier.proj.kernel[...].astype(jnp.float64)
            b_64 = (
                classifier.proj.bias[...].astype(jnp.float64)
                if classifier.proj.bias is not None
                else jnp.zeros((5,), dtype=jnp.float64)
            )
            pred0_64 = model(x_batch[:1], t_batch[:1])["predicted_noise"][0].astype(jnp.float64)

            def _single_sample_formula_64(
                x_in: jax.Array,
                p_in: jax.Array,
                som_in: jax.Array,
                w_in: jax.Array,
                b_in: jax.Array,
            ) -> jax.Array:
                def _log_probability(z: jax.Array) -> jax.Array:
                    flat = z.reshape(-1)
                    logits = (flat + 0.5 * jnp.square(flat)) @ w_in + b_in
                    return jax.nn.log_softmax(logits)[2]

                grad_z = jax.grad(_log_probability)(x_in)
                return p_in - 3.0 * som_in * grad_z

            ref_64 = _single_sample_formula_64(x0_64, pred0_64, som0_64, w_64, b_64)
            kappa = mixed_condition_number(
                _single_sample_formula_64, x0_64, pred0_64, som0_64, w_64, b_64
            )

        assert_forward_error(guided_b1[0], ref_64, condition=kappa, what="classifier guidance B=1")
        assert_forward_error(guided_b4[0], ref_64, condition=kappa, what="classifier guidance B=4")

    def test_score_diffusion_config_and_model_refuse_unsupported_prediction_type_and_snr_gamma(
        self,
    ) -> None:
        """ScoreDiffusionConfig and ScoreDiffusionModel refuse non-epsilon targets and Min-SNR."""
        sched = _schedule_config(num_timesteps=20)
        bcfg = _unet1d_backbone_config()
        with pytest.raises(ValueError, match="prediction_type='epsilon'"):
            ScoreDiffusionConfig(
                name="bad_score_pred",
                backbone=bcfg,
                noise_schedule=sched,
                input_shape=(8, 1),
                prediction_type="v",
            )
        with pytest.raises(ValueError, match="snr_gamma=None"):
            ScoreDiffusionConfig(
                name="bad_score_snr",
                backbone=bcfg,
                noise_schedule=sched,
                input_shape=(8, 1),
                snr_gamma=5.0,
            )

        valid_cfg = ScoreDiffusionConfig(
            name="ok_score",
            backbone=bcfg,
            noise_schedule=sched,
            input_shape=(8, 1),
        )
        object.__setattr__(valid_cfg, "prediction_type", "x0")
        with pytest.raises(ValueError, match="prediction_type='epsilon'"):
            ScoreDiffusionModel(valid_cfg, rngs=nnx.Rngs(0))
        object.__setattr__(valid_cfg, "prediction_type", "epsilon")
        object.__setattr__(valid_cfg, "snr_gamma", 5.0)
        with pytest.raises(ValueError, match="snr_gamma=None"):
            ScoreDiffusionModel(valid_cfg, rngs=nnx.Rngs(0))

    def test_ldm_loss_honors_prediction_type_and_snr_gamma_and_stable_diffusion_refuses(
        self,
    ) -> None:
        """LDMModel.loss scores epsilon/x0/v + Min-SNR-gamma; StableDiffusion refuses non-defaults."""
        sched = _schedule_config(num_timesteps=20)
        enc = EncoderConfig(
            name="ldm_enc",
            input_shape=(16, 16, 1),
            latent_dim=16,
            hidden_dims=(16,),
            activation="relu",
        )
        dec = DecoderConfig(
            name="ldm_dec",
            latent_dim=16,
            output_shape=(16, 16, 1),
            hidden_dims=(16,),
            activation="relu",
        )
        bb = UNetBackboneConfig(
            name="ldm_unet",
            hidden_dims=(8, 16),
            activation="relu",
            in_channels=1,
            out_channels=1,
        )
        x_img = jax.random.normal(jax.random.key(91), (3, 16, 16, 1), dtype=jnp.float32)
        t_fixed = jnp.array([2, 8, 15], dtype=jnp.int32)

        losses_by_cfg: dict[tuple[str, float | None], float] = {}
        for ptype in ("epsilon", "x0", "v"):
            for snr in (None, 3.0):
                lcfg = LatentDiffusionConfig(
                    name=f"ldm_{ptype}_{snr}",
                    backbone=bb,
                    noise_schedule=sched,
                    encoder=enc,
                    decoder=dec,
                    input_shape=(16, 16, 1),
                    prediction_type=ptype,
                    snr_gamma=snr,
                )
                ldm = LDMModel(lcfg, rngs=nnx.Rngs(7))
                val = float(ldm.loss(x_img, t=t_fixed, rngs=nnx.Rngs(11)))
                assert jnp.isfinite(val)
                losses_by_cfg[(ptype, snr)] = val

                # Verify exact formula parity against explicit latent target + Min-SNR weights
                ldm_ref = LDMModel(lcfg, rngs=nnx.Rngs(7))
                outs = ldm_ref(x_img, t=t_fixed, rngs=nnx.Rngs(11))
                tgt = ldm_ref._target_for_prediction_type(
                    outs["latent"],
                    outs["true_noise"],
                    t_fixed,
                )
                diff_expected = ldm_ref._reduce_diffusion_loss(
                    outs["predicted_noise"],
                    tgt,
                    t_fixed,
                    None,
                )
                kl_expected = -0.5 * jnp.mean(
                    1.0 + outs["log_var"] - jnp.square(outs["mean"]) - jnp.exp(outs["log_var"])
                )
                expected_total = float(diff_expected + 1e-6 * kl_expected)
                assert abs(val - expected_total) <= 1e-6

        assert losses_by_cfg[("epsilon", None)] != losses_by_cfg[("x0", None)]
        assert losses_by_cfg[("epsilon", None)] != losses_by_cfg[("v", None)]
        assert losses_by_cfg[("x0", None)] != losses_by_cfg[("x0", 3.0)]

        sd_bb = UNet2DConditionBackboneConfig(
            name="sd_u",
            in_channels=4,
            out_channels=4,
            hidden_dims=(8, 16),
            num_res_blocks=1,
            attention_levels=(0,),
            cross_attention_dim=16,
            num_heads=2,
            time_embedding_dim=16,
        )
        sd_enc = EncoderConfig(
            name="sd_e",
            input_shape=(8, 8, 3),
            latent_dim=4,
            hidden_dims=(8,),
            activation="relu",
        )
        sd_dec = DecoderConfig(
            name="sd_d",
            latent_dim=4,
            output_shape=(8, 8, 3),
            hidden_dims=(8,),
            activation="relu",
        )
        with pytest.raises(ValueError, match="prediction_type='epsilon'"):
            StableDiffusionConfig(
                name="bad_sd_pred",
                backbone=sd_bb,
                noise_schedule=sched,
                encoder=sd_enc,
                decoder=sd_dec,
                input_shape=(8, 8, 3),
                text_embedding_dim=16,
                vocab_size=32,
                prediction_type="v",
            )
        with pytest.raises(ValueError, match="snr_gamma=None"):
            StableDiffusionConfig(
                name="bad_sd_snr",
                backbone=sd_bb,
                noise_schedule=sched,
                encoder=sd_enc,
                decoder=sd_dec,
                input_shape=(8, 8, 3),
                text_embedding_dim=16,
                vocab_size=32,
                snr_gamma=5.0,
            )
        valid_sd = StableDiffusionConfig(
            name="ok_sd",
            backbone=sd_bb,
            noise_schedule=sched,
            encoder=sd_enc,
            decoder=sd_dec,
            input_shape=(8, 8, 3),
            text_embedding_dim=16,
            vocab_size=32,
        )
        object.__setattr__(valid_sd, "prediction_type", "x0")
        with pytest.raises(ValueError, match="prediction_type='epsilon'"):
            StableDiffusionModel(valid_sd, rngs=nnx.Rngs(0))
        object.__setattr__(valid_sd, "prediction_type", "epsilon")
        object.__setattr__(valid_sd, "snr_gamma", 5.0)
        with pytest.raises(ValueError, match="snr_gamma=None"):
            StableDiffusionModel(valid_sd, rngs=nnx.Rngs(0))

    def test_score_diffusion_model_accepts_injected_backbone_with_none_config(self) -> None:
        """ScoreDiffusionModel supports direct NNX backbone injection when config.backbone=None."""
        score_cfg = ScoreDiffusionConfig(
            name="injected_score",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=8),
            input_shape=(4, 4, 1),
        )
        backbone = _InjectedTrajectoryBackbone(features=1, hidden_dim=8, rngs=nnx.Rngs(3))
        score_model = ScoreDiffusionModel(score_cfg, rngs=nnx.Rngs(2), backbone=backbone)
        assert score_model.backbone is backbone
        x = jax.random.normal(jax.random.key(5), (3, 4, 4, 1), dtype=jnp.float32)
        loss = score_model.loss(x, rngs=nnx.Rngs(timestep=9, noise=1))
        assert bool(jnp.isfinite(loss))


def _projected_ddpm(
    prediction_type: Literal["epsilon", "x0", "v"],
    x0_projection: StaticThresholdConfig | DynamicThresholdConfig | None,
) -> DDPMModel:
    config = DDPMConfig(
        name=f"projected_{prediction_type}",
        backbone=None,
        noise_schedule=_schedule_config(num_timesteps=100),
        input_shape=(8, 1),
        prediction_type=prediction_type,
        x0_projection=x0_projection,
    )
    return DDPMModel(config, rngs=nnx.Rngs(0), backbone=_ConstantBackbone(0.0))


def _step_inputs() -> tuple[jax.Array, jax.Array, jax.Array]:
    """A model output and noisy input large enough that the implied x0 leaves [-1, 1]."""
    k1, k2 = jax.random.split(jax.random.key(53))
    model_output = 4.0 * jax.random.normal(k1, (4, 8, 1), dtype=jnp.float32)
    x_t = 3.0 * jax.random.normal(k2, (4, 8, 1), dtype=jnp.float32)
    return model_output, x_t, jnp.array([0, 17, 53, 99], dtype=jnp.int32)


def _assert_transformed_step_is_accurate(
    step: Callable[[nnx.State, jax.Array, jax.Array], jax.Array],
    state: nnx.State,
    model_output: jax.Array,
    x_t: jax.Array,
    what: str,
) -> None:
    """Eager, jit and vmap meet the float64 step's forward-error bound; the gradient is finite.

    Each sample is its own leaf, with its own reference norm and condition number, so a sample
    at a large noise level cannot hide the error of another.
    """
    stacked = jnp.stack([model_output, 0.5 * model_output])
    vmapped = jax.vmap(step, in_axes=(None, 0, None))(state, stacked, x_t)
    results = {
        "eager": (list(step(state, model_output, x_t)), model_output),
        "jit": (list(jax.jit(step)(state, model_output, x_t)), model_output),
        "vmap[0]": (list(vmapped[0]), stacked[0]),
        "vmap[1]": (list(vmapped[1]), stacked[1]),
    }
    with jax.enable_x64(True):
        state_64 = jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.float64) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
            ),
            state,
        )

        def step_64(output: jax.Array, noisy: jax.Array) -> list[jax.Array]:
            return list(step(state_64, output, noisy))

        references = {}
        for name, (_, output) in results.items():
            inputs_64 = (output.astype(jnp.float64), x_t.astype(jnp.float64))
            references[name] = (step_64(*inputs_64), mixed_condition_number(step_64, *inputs_64))
    for name, (result, _) in results.items():
        reference_64, kappa = references[name]
        assert_forward_error(result, reference_64, condition=kappa, what=f"{name} {what}")

    gradient = jax.grad(lambda output: jnp.sum(step(state, output, x_t) ** 2))(model_output)
    assert bool(jnp.all(jnp.isfinite(gradient)))


class TestCleanEstimateProjection:
    """``x0_projection`` maps the clean-signal estimate and the noise is re-derived from it."""

    @pytest.mark.parametrize("prediction_type", ["epsilon", "x0", "v"])
    def test_a_static_threshold_clips_x0_and_the_noise_follows_it(
        self, prediction_type: Literal["epsilon", "x0", "v"]
    ) -> None:
        """For every parameterization, x0 is clipped and eps = (x_t - sqrt(ab) x0) / sqrt(1 - ab)."""
        model = _projected_ddpm(prediction_type, _UNIT_INTERVAL)
        model_output, x_t, t = _step_inputs()

        raw_x0, _ = model.noise_schedule.convert_predictions(
            model_output, x_t, t, prediction_type=model.prediction_type
        )
        x0, eps = convert_discrete_prediction(
            model_output,
            x_t,
            t,
            model.noise_schedule,
            prediction_type=model.prediction_type,
            x0_projection=model.config.x0_projection,
        )

        assert bool(jnp.any(jnp.abs(raw_x0) > 1.0))
        np.testing.assert_array_equal(x0, jnp.clip(raw_x0, -1.0, 1.0))

        sqrt_alpha_32 = model._extract_into_tensor(model.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_32 = model._extract_into_tensor(
            model.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )
        with jax.enable_x64(True):

            def _noise_64(
                x_t_in: jax.Array, x0_in: jax.Array, sa_in: jax.Array, som_in: jax.Array
            ) -> jax.Array:
                return (x_t_in - sa_in * x0_in) / som_in

            inputs_64 = tuple(
                value.astype(jnp.float64) for value in (x_t, x0, sqrt_alpha_32, sqrt_one_minus_32)
            )
            reference_64 = _noise_64(*inputs_64)
            kappa = mixed_condition_number(_noise_64, *inputs_64)
        assert_forward_error(eps, reference_64, condition=kappa, what="re-derived noise")

    @pytest.mark.parametrize("prediction_type", ["epsilon", "x0", "v"])
    def test_without_a_projection_sampling_uses_the_estimate_as_predicted(
        self, prediction_type: Literal["epsilon", "x0", "v"]
    ) -> None:
        """The default projection is none: the sampling pair is the converted model output."""
        model = _projected_ddpm(prediction_type, None)
        model_output, x_t, t = _step_inputs()

        raw = model.noise_schedule.convert_predictions(
            model_output, x_t, t, prediction_type=model.prediction_type
        )
        sampled = convert_discrete_prediction(
            model_output,
            x_t,
            t,
            model.noise_schedule,
            prediction_type=model.prediction_type,
            x0_projection=model.config.x0_projection,
        )

        np.testing.assert_array_equal(sampled[0], raw[0])
        np.testing.assert_array_equal(sampled[1], raw[1])

    def test_a_static_threshold_bounds_ddim_samples_without_an_output_clamp(self) -> None:
        """The last DDIM step returns the projected estimate, so x0 = 25 is sampled as 1."""
        config = DDIMConfig(
            name="projected_ddim",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=100),
            input_shape=(4, 2),
            prediction_type="x0",
            x0_projection=_UNIT_INTERVAL,
            eta=0.0,
            num_inference_steps=50,
        )
        model = DDIMModel(config, rngs=nnx.Rngs(13), backbone=_ConstantBackbone(25.0))

        samples = model.sample(2, steps=50, eta=0.0, rngs=nnx.Rngs(14))

        np.testing.assert_array_equal(samples, jnp.ones_like(samples))

    @pytest.mark.parametrize(
        "projection",
        [_UNIT_INTERVAL, DynamicThresholdConfig(percentile=95.0)],
        ids=lambda projection: projection.projection_type,
    )
    def test_one_projected_step_under_jit_vmap_and_grad(
        self, projection: StaticThresholdConfig | DynamicThresholdConfig
    ) -> None:
        """Eager, jit and vmap meet the float64 step's forward-error bound; the gradient is finite."""
        model = _projected_ddpm("epsilon", projection)
        model_output, x_t, t = _step_inputs()
        graphdef, state = nnx.split(model)

        def step_mean(state_in: nnx.State, output: jax.Array, noisy: jax.Array) -> jax.Array:
            return nnx.merge(graphdef, state_in).p_mean_variance(output, noisy, t)["mean"]

        _assert_transformed_step_is_accurate(step_mean, state, model_output, x_t, "step mean")

    @pytest.mark.parametrize("eta", [0.0, 1.0])
    @pytest.mark.parametrize(
        "projection",
        [_UNIT_INTERVAL, DynamicThresholdConfig(percentile=95.0)],
        ids=lambda projection: projection.projection_type,
    )
    def test_one_projected_ddim_step_under_jit_vmap_and_grad(
        self, projection: StaticThresholdConfig | DynamicThresholdConfig, eta: float
    ) -> None:
        """A DDIM step from the projected x0 and its re-derived noise meets the float64 bound.

        The steps include the jump to the clean sample (``t_prev = -1``) and steps from high
        noise, where the x0 estimate divides by a small ``sqrt(alpha_bar)``. With ``eta = 1``
        and no key, the step is its deterministic part.
        """
        model = _projected_ddpm("epsilon", projection)
        model_output, x_t, t = _step_inputs()
        t_prev = jnp.array([-1, 0, 33, 79], dtype=jnp.int32)
        graphdef, state = nnx.split(model)

        def ddim_step(state_in: nnx.State, output: jax.Array, noisy: jax.Array) -> jax.Array:
            merged = nnx.merge(graphdef, state_in)
            stepper = DDIMStep(
                noise_schedule=merged.noise_schedule,
                eta=eta,
                prediction_type=merged.prediction_type,
                x0_projection=merged.config.x0_projection,
            )
            info = StepInfo(step=jnp.int32(0), time=t, next_time=t_prev, key=None)
            next_info = StepInfo(step=jnp.int32(1), time=t_prev, next_time=t_prev, key=None)
            return stepper.finalize(output, DiffusionStep(xt=noisy, step_info=info), next_info).xt

        _assert_transformed_step_is_accurate(
            ddim_step, state, model_output, x_t, f"DDIM step (eta={eta})"
        )

    def test_latent_sampling_keeps_latents_outside_the_unit_interval(self) -> None:
        """An LDM step does not clip its latent estimate: at t = 0, x0 = 25 stays above 1."""
        config = LatentDiffusionConfig(
            name="unclipped_ldm",
            backbone=UNetBackboneConfig(
                name="ldm_unet",
                hidden_dims=(8, 16),
                activation="relu",
                in_channels=1,
                out_channels=1,
            ),
            noise_schedule=_schedule_config(num_timesteps=20),
            encoder=EncoderConfig(
                name="ldm_enc",
                input_shape=(16, 16, 1),
                latent_dim=16,
                hidden_dims=(16,),
                activation="relu",
            ),
            decoder=DecoderConfig(
                name="ldm_dec",
                latent_dim=16,
                output_shape=(16, 16, 1),
                hidden_dims=(16,),
                activation="relu",
            ),
            input_shape=(16, 16, 1),
            prediction_type="x0",
        )
        ldm = LDMModel(config, rngs=nnx.Rngs(7))
        z = jnp.zeros((2, 16))

        stepped = ldm.denoise_step(z, jnp.zeros((2,), dtype=jnp.int32), jnp.full_like(z, 25.0))

        assert float(jnp.min(stepped)) > 1.0

    def test_the_ddpm_stepper_projects_only_when_configured(self) -> None:
        """At t = 0 with t_prev = -1 the step returns x0 (or P(x0)), so projection bounds it."""
        sample = jnp.zeros((2, 4))
        schedule = create_noise_schedule(_schedule_config(num_timesteps=10))
        unprojected = DDPMStep(noise_schedule=schedule, x0_projection=None)
        projected = DDPMStep(noise_schedule=schedule, x0_projection=_UNIT_INTERVAL)
        model_output = (sample - schedule.sqrt_alphas_cumprod[0] * 25.0) / (
            schedule.sqrt_one_minus_alphas_cumprod[0]
        )
        info = StepInfo(
            step=jnp.int32(0),
            time=jnp.int32(0),
            next_time=jnp.int32(-1),
            key=jax.random.key(0),
        )
        next_info = StepInfo(
            step=jnp.int32(1),
            time=jnp.int32(-1),
            next_time=jnp.int32(-1),
            key=jax.random.key(0),
        )
        step_state = DiffusionStep(xt=sample, step_info=info)

        assert float(jnp.min(unprojected.finalize(model_output, step_state, next_info).xt)) > 1.0
        assert (
            float(jnp.max(jnp.abs(projected.finalize(model_output, step_state, next_info).xt)))
            <= 1.0
        )

    def test_the_score_sampler_projects_the_tweedie_estimate(self) -> None:
        """With a projection, x + sigma**2 score is the clipped estimate, to float32 accuracy."""
        config = ScoreDiffusionConfig(
            name="projected_score",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=8),
            input_shape=(4,),
            x0_projection=_UNIT_INTERVAL,
        )
        model = ScoreDiffusionModel(config, rngs=nnx.Rngs(2), backbone=_ConstantBackbone(0.0))
        k1, k2 = jax.random.split(jax.random.key(71))
        x = 3.0 * jax.random.normal(k1, (6, 4), dtype=jnp.float32)
        score = 40.0 * jax.random.normal(k2, (6, 4), dtype=jnp.float32)
        t = jnp.linspace(0.05, 0.95, 6, dtype=jnp.float32)
        sigma_squared_32 = model._get_sigma(t)[:, None] ** 2

        projected = model._project_score(score, x, t)

        assert bool(jnp.any(jnp.abs(x + sigma_squared_32 * score) > 1.0))
        with jax.enable_x64(True):

            def _projected_64(x_in: jax.Array, score_in: jax.Array, s2_in: jax.Array) -> jax.Array:
                return (jnp.clip(x_in + s2_in * score_in, -1.0, 1.0) - x_in) / s2_in

            inputs_64 = tuple(value.astype(jnp.float64) for value in (x, score, sigma_squared_32))
            reference_64 = _projected_64(*inputs_64)
            kappa = mixed_condition_number(_projected_64, *inputs_64)
        assert_forward_error(projected, reference_64, condition=kappa, what="projected score")

    def test_each_sampler_gives_its_projector_the_scales_of_the_step(self) -> None:
        """A projector reads ``alpha`` and ``sigma`` of ``x_t = alpha x0 + sigma eps``.

        Each value comes from the sampler's own table, never from the other scale: on the
        variance-preserving schedule ``alpha`` is ``sqrt_alphas_cumprod[t]``, not
        ``sqrt(1 - sigma**2)``, which cancels as ``alpha`` goes to 0. The variance-exploding
        samplers have ``alpha = 1``.
        """
        seen: list[tuple[np.ndarray | None, np.ndarray, np.ndarray]] = []

        def _record(t: Any, alpha: Any, sigma: Any) -> None:
            seen.append(
                (None if t is None else np.asarray(t), np.asarray(alpha), np.asarray(sigma))
            )

        def recorder(
            x0: jax.Array,
            *,
            t: jax.Array | None = None,
            alpha: jax.Array | None = None,
            sigma: jax.Array | None = None,
        ) -> jax.Array:
            jax.debug.callback(_record, t, alpha, sigma)
            return x0

        ddpm = DDPMModel(
            DDPMConfig(
                name="ddpm_scales",
                backbone=None,
                noise_schedule=_schedule_config(num_timesteps=6),
                input_shape=(4, 3),
                prediction_type="epsilon",
            ),
            rngs=nnx.Rngs(0),
            backbone=_ConstantBackbone(0.5),
        )
        signal = np.asarray(ddpm.sqrt_alphas_cumprod)
        noise = np.asarray(ddpm.sqrt_one_minus_alphas_cumprod)
        for scheduler, steps in (("ddpm", None), ("ddim", 3)):
            seen.clear()
            jax.block_until_ready(
                ddpm.sample(
                    2, scheduler=scheduler, steps=steps, rngs=nnx.Rngs(1), x0_projection=recorder
                )
            )
            assert len(seen) == (6 if steps is None else steps)
            for t, alpha, sigma in seen:
                assert t is not None and alpha.shape == sigma.shape == t.shape == (2,)
                np.testing.assert_array_equal(alpha, signal[t])
                np.testing.assert_array_equal(sigma, noise[t])

        seen.clear()
        score_model = ScoreDiffusionModel(
            ScoreDiffusionConfig(
                name="score_scales",
                backbone=None,
                noise_schedule=_schedule_config(num_timesteps=8),
                input_shape=(4, 3),
            ),
            rngs=nnx.Rngs(2),
            backbone=_ConstantBackbone(0.0),
        )
        jax.block_until_ready(
            score_model.sample(2, rngs=nnx.Rngs(3), num_steps=4, x0_projection=recorder)
        )
        assert seen
        for _, alpha, sigma in seen:
            assert alpha.dtype == sigma.dtype and alpha.shape == sigma.shape
            np.testing.assert_array_equal(alpha, np.ones_like(sigma))

        seen.clear()
        consistency = ConsistencyModel(
            _ConstantBackbone(0.5), ConsistencyConfig(sigma_min=0.01, sigma_max=1.0)
        )
        jax.block_until_ready(
            consistency.sample(2, shape=(4, 3), key=jax.random.key(5), x0_projection=recorder)
        )
        assert seen
        for _, alpha, sigma in seen:
            assert alpha.dtype == sigma.dtype and alpha.shape == sigma.shape
            np.testing.assert_array_equal(alpha, np.ones_like(sigma))

        seen.clear()
        schedule = create_noise_schedule(_schedule_config(num_timesteps=10))
        stepper = DDPMStep(noise_schedule=schedule, x0_projection=recorder)
        info = StepInfo(
            step=jnp.int32(0),
            time=jnp.int32(3),
            next_time=jnp.int32(2),
            key=jax.random.key(0),
        )
        next_info = StepInfo(
            step=jnp.int32(1),
            time=jnp.int32(2),
            next_time=jnp.int32(1),
            key=jax.random.key(0),
        )
        stepper.update(
            jnp.zeros((2, 4, 3)),
            DiffusionStep(xt=jnp.zeros((2, 4, 3)), step_info=info),
            next_info,
        )
        [(_, alpha, _)] = seen
        np.testing.assert_array_equal(alpha, schedule.sqrt_alphas_cumprod[3])

    def test_call_time_clean_estimate_projector_receives_t_and_sigma_across_samplers(self) -> None:
        """Call-time CleanEstimateProjector overrides config and receives matching-shape (t, sigma)."""
        seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def _schedule_aware_projector(
            x0: jax.Array,
            *,
            t: jax.Array | None = None,
            alpha: jax.Array | None = None,
            sigma: jax.Array | None = None,
        ) -> jax.Array:
            assert sigma is not None
            if t is not None:
                assert t.shape == sigma.shape
                seen_shapes.append((tuple(t.shape), tuple(sigma.shape)))
                factor = 1.0 / (1.0 + sigma.astype(x0.dtype) + 0.01 * t.astype(x0.dtype))
            else:
                seen_shapes.append(((), tuple(sigma.shape)))
                factor = 1.0 / (1.0 + sigma.astype(x0.dtype))
            while factor.ndim < x0.ndim:
                factor = factor[..., None]
            return jnp.clip(x0 * factor, -0.5, 0.5)

        # Use non-square shape (4, 3) with B=2 (B != last dim) to catch any broadcasting corruption,
        # and configure a wider StaticThresholdConfig to prove the call-time override wins.
        ddpm_cfg = DDPMConfig(
            name="ddpm_call_proj",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=5),
            input_shape=(4, 3),
            prediction_type="x0",
            x0_projection=StaticThresholdConfig(min_value=-10.0, max_value=10.0),
        )
        ddpm = DDPMModel(ddpm_cfg, rngs=nnx.Rngs(0), backbone=_ConstantBackbone(25.0))
        ddpm_samples = nnx.jit(
            lambda m: m.sample(2, rngs=nnx.Rngs(1), x0_projection=_schedule_aware_projector)
        )(ddpm)
        assert ddpm_samples.shape == (2, 4, 3)
        assert (
            float(jnp.max(jnp.abs(ddpm_samples)))
            <= 0.5 * float(ddpm.posterior_mean_coef1[0]) + 1e-6
        )

        # DiffusionModel.p_sample also forwards call-time x0_projection.
        x_zero = jnp.zeros((2, 4, 3), dtype=jnp.float32)
        t_zero = jnp.zeros((2,), dtype=jnp.int32)
        p_sampled = ddpm.p_sample(
            jnp.full_like(x_zero, 25.0),
            x_zero,
            t_zero,
            rngs=nnx.Rngs(15),
            x0_projection=_schedule_aware_projector,
        )
        assert (
            float(jnp.max(jnp.abs(p_sampled))) <= 0.5 * float(ddpm.posterior_mean_coef1[0]) + 1e-6
        )

        ddim_cfg = DDIMConfig(
            name="ddim_call_proj",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=10),
            input_shape=(4, 3),
            prediction_type="x0",
            eta=0.0,
            num_inference_steps=4,
        )
        ddim = DDIMModel(ddim_cfg, rngs=nnx.Rngs(0), backbone=_ConstantBackbone(25.0))
        ddim_samples = nnx.jit(
            lambda m: m.sample(
                2, steps=4, eta=0.0, rngs=nnx.Rngs(2), x0_projection=_schedule_aware_projector
            )
        )(ddim)
        assert ddim_samples.shape == (2, 4, 3)
        assert float(jnp.max(jnp.abs(ddim_samples))) < 10.0

        score_cfg = ScoreDiffusionConfig(
            name="score_call_proj",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=8),
            input_shape=(4, 3),
        )
        score_model = ScoreDiffusionModel(
            score_cfg, rngs=nnx.Rngs(2), backbone=_ConstantBackbone(0.0)
        )
        score_samples = score_model.sample(
            2, rngs=nnx.Rngs(3), num_steps=4, x0_projection=_schedule_aware_projector
        )
        assert score_samples.shape == (2, 4, 3)
        assert bool(jnp.all(jnp.isfinite(score_samples)))

        consistency_cfg = ConsistencyConfig(
            sigma_min=0.01,
            sigma_max=1.0,
        )
        consistency = ConsistencyModel(_ConstantBackbone(25.0), consistency_cfg)
        cons_samples = consistency.sample(
            2,
            shape=(4, 3),
            key=jax.random.key(5),
            x0_projection=_schedule_aware_projector,
        )
        assert cons_samples.shape == (2, 4, 3)
        assert float(jnp.max(jnp.abs(cons_samples))) <= 0.5 + 1e-6

        schedule = create_noise_schedule(_schedule_config(num_timesteps=10))
        stepper = DDPMStep(noise_schedule=schedule, x0_projection=_schedule_aware_projector)
        sample = jnp.zeros((2, 4, 3))
        model_output = (sample - schedule.sqrt_alphas_cumprod[0] * 25.0) / (
            schedule.sqrt_one_minus_alphas_cumprod[0]
        )
        info = StepInfo(
            step=jnp.int32(0),
            time=jnp.int32(0),
            next_time=jnp.int32(-1),
            key=jax.random.key(0),
        )
        next_info = StepInfo(
            step=jnp.int32(1),
            time=jnp.int32(-1),
            next_time=jnp.int32(-1),
            key=jax.random.key(0),
        )
        stepped = stepper.finalize(
            model_output,
            DiffusionStep(xt=sample, step_info=info),
            next_info,
        ).xt
        assert float(jnp.max(jnp.abs(stepped))) <= 0.5 + 1e-6

        sd_cfg = StableDiffusionConfig(
            name="sd_call_proj",
            backbone=UNet2DConditionBackboneConfig(
                name="sd_unet",
                hidden_dims=(8,),
                in_channels=2,
                out_channels=2,
                cross_attention_dim=8,
                num_heads=2,
                num_res_blocks=1,
                attention_levels=(0,),
                time_embedding_dim=8,
            ),
            noise_schedule=_schedule_config(num_timesteps=8),
            encoder=EncoderConfig(
                name="sd_enc",
                input_shape=(16, 16, 3),
                latent_dim=2,
                hidden_dims=(8,),
                activation="silu",
            ),
            decoder=DecoderConfig(
                name="sd_dec",
                latent_dim=2,
                output_shape=(16, 16, 3),
                hidden_dims=(8,),
                activation="silu",
            ),
            input_shape=(16, 16, 3),
            text_embedding_dim=8,
            text_max_length=4,
            vocab_size=16,
            guidance_scale=1.0,
            use_guidance=False,
        )
        sd_pipeline = StableDiffusionPipeline(sd_cfg, rngs=nnx.Rngs(7))
        pipe_seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def _pipe_projector(
            x0: jax.Array,
            *,
            t: jax.Array | None = None,
            alpha: jax.Array | None = None,
            sigma: jax.Array | None = None,
        ) -> jax.Array:
            assert t is not None and alpha is not None and sigma is not None
            assert t.shape == alpha.shape == sigma.shape == (1,)
            pipe_seen.append((tuple(t.shape), tuple(sigma.shape)))
            return jnp.clip(x0, -0.5, 0.5)

        images = sd_pipeline.generate_from_text(
            jnp.ones((1, 4), dtype=jnp.int32),
            num_inference_steps=2,
            guidance_scale=1.0,
            height=16,
            width=16,
            rngs=nnx.Rngs(8),
            x0_projection=_pipe_projector,
        )
        assert images.shape == (1, 4, 4, 3)
        assert bool(jnp.all(jnp.isfinite(images)))
        assert len(pipe_seen) == 2
        assert seen_shapes


class TestDiffusionModelSamplerIntegration:
    """Diffusion models route sampling through the shared DiffusionSampler."""

    def test_ddpm_model_honors_steps_and_ddim_model_honors_ddpm_scheduler(self) -> None:
        recorded_t: list[int] = []

        class _CountingBackbone(nnx.Module):
            def __call__(self, x: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
                del kwargs
                jax.debug.callback(lambda t_val: recorded_t.append(int(t_val[0])), timesteps)
                return jnp.zeros_like(x)

        cfg = DDPMConfig(
            name="ddpm_steps",
            backbone=None,
            noise_schedule=NoiseScheduleConfig(name="sched", num_timesteps=20),
            input_shape=(5,),
        )
        model = DDPMModel(cfg, rngs=nnx.Rngs(0), backbone=_CountingBackbone())
        # steps=4 with scheduler="ddpm" executes 4 backbone evaluations vs 20 for full schedule.
        recorded_t.clear()
        s_full = model.sample(2, scheduler="ddpm", rngs=nnx.Rngs(sample=5))
        jax.effects_barrier()
        assert len(recorded_t) == 20
        recorded_t.clear()
        s_strided = model.sample(2, scheduler="ddpm", steps=4, rngs=nnx.Rngs(sample=5))
        jax.effects_barrier()
        assert len(recorded_t) == 4
        assert s_full.shape == s_strided.shape == (2, 5)
        assert not bool(jnp.array_equal(s_full, s_strided))

        ddim_cfg = DDIMConfig(
            name="ddim_sched",
            backbone=None,
            noise_schedule=NoiseScheduleConfig(name="sched", num_timesteps=20),
            input_shape=(5,),
            eta=0.0,
            num_inference_steps=4,
        )
        ddim_model = DDIMModel(ddim_cfg, rngs=nnx.Rngs(0), backbone=_CountingBackbone())
        recorded_t.clear()
        out_ddim = ddim_model.sample(2, scheduler="ddim", steps=4, rngs=nnx.Rngs(sample=7))
        jax.effects_barrier()
        assert len(recorded_t) == 4
        recorded_t.clear()
        out_ddpm = ddim_model.sample(2, scheduler="ddpm", steps=4, rngs=nnx.Rngs(sample=7))
        jax.effects_barrier()
        assert len(recorded_t) == 4
        # DDIM eta=0 is deterministic while DDPM is stochastic -> distinct outputs.
        assert not bool(jnp.array_equal(out_ddim, out_ddpm))

    def test_score_diffusion_model_uses_sample_stream_and_batch_invariant_init(self) -> None:
        """ScoreDiffusionModel.sample runs through DiffusionSampler with SAMPLE_STREAM only."""

        class _LinearScore(nnx.Module):
            def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
                del t, kwargs
                return -0.25 * x

        cfg = ScoreDiffusionConfig(
            name="score_sampler_test",
            backbone=None,
            noise_schedule=NoiseScheduleConfig(name="sched", num_timesteps=20),
            input_shape=(5,),
            sigma_min=0.05,
            sigma_max=2.0,
        )
        model = ScoreDiffusionModel(cfg, rngs=nnx.Rngs(0), backbone=_LinearScore())
        # Must NOT require a "noise" stream; only "sample" stream is needed.
        s1 = model.sample(1, rngs=nnx.Rngs(sample=42), num_steps=6)
        s4 = model.sample(4, rngs=nnx.Rngs(sample=42), num_steps=6)
        assert s1.shape == (1, 5)
        assert s4.shape == (4, 5)
        assert bool(jnp.array_equal(s1[0], s4[0]))

    def test_dit_learn_sigma_cfg_runs_single_2b_backbone_pass(self) -> None:
        """DiT with learn_sigma=True and CFG calls the backbone once per step with batch 2B."""
        seen_batches: list[int] = []

        class _SpyDiTBackbone(nnx.Module):
            def __call__(
                self,
                x: jax.Array,
                t: jax.Array,
                y: jax.Array | None = None,
                *,
                deterministic: bool = False,
            ) -> jax.Array:
                del t, deterministic
                seen_batches.append(int(x.shape[0]))
                label_bias = (
                    jnp.zeros_like(x)
                    if y is None
                    else (y.astype(x.dtype)[:, None, None, None] * 0.1)
                )
                eps = 0.2 * x + label_bias
                log_var = jnp.full_like(x, -2.0)
                return jnp.concatenate([eps, log_var], axis=-1)

        cfg = DiTConfig(
            name="dit_cfg_2b",
            noise_schedule=NoiseScheduleConfig(name="sched", num_timesteps=10),
            input_shape=(2, 4, 4),
            num_classes=5,
            cfg_scale=3.0,
            learn_sigma=True,
        )
        model = DiTModel(cfg, backbone_fn=lambda _c, _r: _SpyDiTBackbone(), rngs=nnx.Rngs(0))
        labels = jnp.array([1, 2], dtype=jnp.int32)
        out = model.sample(2, rngs=nnx.Rngs(sample=7), num_steps=3, y=labels, cfg_scale=3.0)
        assert out.shape == (2, 4, 4, 2)
        # Every traced backbone call must be a single doubled 2B=4 batch, never [2, 4].
        assert seen_batches and all(b == 4 for b in seen_batches), f"seen_batches={seen_batches}"

    def test_ldm_sample_is_stochastic_and_honors_steps_and_ddim(self) -> None:
        """LDMModel.sample reuses stochastic DDPM and strided DDIM with steps support."""
        cfg = LatentDiffusionConfig(
            name="ldm_sampler",
            backbone=UNetBackboneConfig(
                name="ldm_unet",
                hidden_dims=(8,),
                activation="relu",
                in_channels=2,
                out_channels=2,
            ),
            noise_schedule=NoiseScheduleConfig(name="sched", num_timesteps=20),
            encoder=EncoderConfig(
                name="enc",
                input_shape=(8, 8, 2),
                latent_dim=8,
                hidden_dims=(8,),
                activation="relu",
            ),
            decoder=DecoderConfig(
                name="dec",
                output_shape=(8, 8, 2),
                latent_dim=8,
                hidden_dims=(8,),
                activation="relu",
            ),
            input_shape=(8, 8, 2),
            latent_scale_factor=0.5,
        )
        model = LDMModel(cfg, rngs=nnx.Rngs(0))
        s_ddpm = model.sample(2, rngs=nnx.Rngs(sample=11), scheduler="ddpm", steps=4)
        s_ddim = model.sample(2, rngs=nnx.Rngs(sample=11), scheduler="ddim", steps=4, eta=0.0)
        assert s_ddpm.shape == (2, 8, 8, 2)
        assert s_ddim.shape == (2, 8, 8, 2)
        # Stochastic DDPM and deterministic DDIM at identical initial noise must differ.
        assert not bool(jnp.array_equal(s_ddpm, s_ddim))
