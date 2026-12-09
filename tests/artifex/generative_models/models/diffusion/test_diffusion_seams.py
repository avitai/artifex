"""Tests for injected diffusion backbones, prediction parameterizations, and batch-invariant guidance."""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    DDPMConfig,
    DecoderConfig,
    DiffusionConfig,
    EncoderConfig,
    LatentDiffusionConfig,
    NoiseScheduleConfig,
    ScoreDiffusionConfig,
    StableDiffusionConfig,
    UNet1DBackboneConfig,
    UNet2DConditionBackboneConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.core.noise_schedule import create_noise_schedule
from artifex.generative_models.models.diffusion.base import DiffusionModel
from artifex.generative_models.models.diffusion.ddim import DDIMModel
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.diffusion.guidance import (
    ClassifierGuidance,
    GuidedDiffusionModel,
)
from artifex.generative_models.models.diffusion.latent import LDMModel
from artifex.generative_models.models.diffusion.score import ScoreDiffusionModel
from artifex.generative_models.models.diffusion.stable_diffusion import StableDiffusionModel
from tests.utils.mixed_condition import mixed_condition_number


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


class _QuadraticClassifier(nnx.Module):
    """Nonlinear classifier with non-constant per-sample input gradients."""

    def __init__(self, in_features: int, num_classes: int, *, rngs: nnx.Rngs) -> None:
        self.proj = nnx.Linear(in_features, num_classes, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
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
            clip_denoised=False,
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
            lambda m: m.ddim_sample(
                2,
                steps=50,
                eta=0.0,
                rngs=nnx.Rngs(default=jax.random.key(5)),
            )
        )
        samples = compiled_sample(model)
        assert samples.shape == (2, 4, 8, 3)
        assert jnp.all(jnp.isfinite(samples))

    def test_ddim_clip_denoised_false_preserves_unbounded_coordinates(self) -> None:
        """With clip_denoised=False, DDIM sampling must not clamp physical targets to [-1, 1]."""

        class _ConstantLargeX0Backbone(nnx.Module):
            def __call__(self, x: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
                del timesteps, kwargs
                return jnp.full_like(x, 25.0)

        rngs = nnx.Rngs(default=jax.random.key(13))
        config = DDIMConfig(
            name="unbounded_x0_ddim",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=100),
            input_shape=(4, 2),
            prediction_type="x0",
            clip_denoised=False,
            eta=0.0,
            num_inference_steps=50,
        )
        model = DDIMModel(config, rngs=rngs, backbone=_ConstantLargeX0Backbone())
        samples = model.ddim_sample(2, steps=50, eta=0.0)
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
            clip_denoised=False,
        )
        ddpm = DDPMModel(ddpm_cfg, rngs=ddpm_rngs, backbone=ddpm_backbone)
        ddpm.train()

        count_before = int(ddpm_backbone.dropout.rngs.count[...])
        bn_mean_before = ddpm_backbone.bn.mean[...].copy()
        out_gen = nnx.jit(lambda m: m.generate(3, rngs=nnx.Rngs(default=jax.random.key(1))))(ddpm)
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
            clip_denoised=False,
            eta=0.2,
            num_inference_steps=4,
        )
        ddim = DDIMModel(ddim_cfg, rngs=ddim_rngs, backbone=ddim_backbone)
        ddim.train()

        ddim_count_0 = int(ddim_backbone.dropout.rngs.count[...])
        ddim_bn_0 = ddim_backbone.bn.mean[...].copy()
        sampled = nnx.jit(
            lambda m: m.ddim_sample(3, steps=4, eta=0.2, rngs=nnx.Rngs(default=jax.random.key(3)))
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
        out_gen_jax_jit = jax.jit(lambda k: ddpm.generate(3, rngs=nnx.Rngs(default=k)))(
            jax.random.key(1)
        )
        out_ddim_jax_jit = jax.jit(
            lambda k: ddim.ddim_sample(3, steps=4, eta=0.2, rngs=nnx.Rngs(default=k))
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
            clip_denoised=False,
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
                clip_denoised=False,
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
            clip_denoised=False,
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
    """Verify ClassifierGuidance noise-space conversion, batch-size invariance, and target-class shift."""

    def test_classifier_guidance_is_batch_size_invariant(self) -> None:
        """Per-sample sqrt(1 - alpha_bar_t)-scaled noise guidance matches between B=1 and B=4."""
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
        guidance = ClassifierGuidance(classifier=classifier, guidance_scale=3.0, class_label=2)

        x_batch = jax.random.normal(jax.random.key(23), (4, 3, 4, 2), dtype=jnp.float32)
        t_batch = jnp.array([10, 20, 30, 40], dtype=jnp.int32)

        guided_b1 = guidance(model, x_batch[:1], t_batch[:1])
        guided_b4 = guidance(model, x_batch, t_batch)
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
                def _logit(z: jax.Array) -> jax.Array:
                    scaled = (z + 1.0) / 2.0
                    flat = scaled.reshape(-1)
                    logits = (flat + 0.5 * jnp.square(flat)) @ w_in + b_in
                    return logits[2]

                grad_z = jax.grad(_logit)(x_in)
                return p_in - 3.0 * som_in * grad_z

            ref_64 = _single_sample_formula_64(x0_64, pred0_64, som0_64, w_64, b_64)
            kappa = mixed_condition_number(
                _single_sample_formula_64, x0_64, pred0_64, som0_64, w_64, b_64
            )

        assert_forward_error(guided_b1[0], ref_64, condition=kappa, what="ClassifierGuidance B=1")
        assert_forward_error(guided_b4[0], ref_64, condition=kappa, what="ClassifierGuidance B=4")

    def test_classifier_guidance_shifts_clean_prediction_toward_target_across_all_prediction_types(
        self,
    ) -> None:
        """GuidedDiffusionModel increases target-class logit identically across epsilon, x0, and v."""

        class _ConsistentPredictionBackbone(nnx.Module):
            """Predicts the same unguided noise eps_0 = 0.25 * x_t in each model's space."""

            def __init__(self, pred_mode: Literal["epsilon", "x0", "v"], schedule: Any) -> None:
                self.pred_mode = pred_mode
                self.schedule = schedule

            def __call__(self, x: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
                del kwargs
                eps_0 = 0.25 * x
                if self.pred_mode == "epsilon":
                    return eps_0
                x0_0 = self.schedule.predict_start_from_noise(x, timesteps, eps_0)
                if self.pred_mode == "x0":
                    return x0_0
                return self.schedule.predict_v(x0_0, timesteps, eps_0)

        class _LinearClassifier(nnx.Module):
            def __init__(self) -> None:
                self.w = nnx.Param(jnp.array([[2.0], [-1.5], [1.0], [-0.5]], dtype=jnp.float32))

            def __call__(self, x: jax.Array) -> jax.Array:
                score = x.reshape(x.shape[0], -1) @ self.w[...]
                return jnp.concatenate([score, -score], axis=-1)

        cls = _LinearClassifier()
        x_t = jnp.array([[0.3, -0.2, 0.1, 0.4]], dtype=jnp.float32)
        t_arr = jnp.array([25], dtype=jnp.int32)
        sched = NoiseScheduleConfig(
            name="linear_sched",
            schedule_type="linear",
            num_timesteps=50,
            beta_start=1e-4,
            beta_end=0.02,
        )
        deltas: dict[str, float] = {}
        pred_x0_by_mode: dict[str, jax.Array] = {}
        modes: tuple[Literal["epsilon", "x0", "v"], ...] = ("epsilon", "x0", "v")
        for ptype in modes:
            cfg = DiffusionConfig(
                name=f"guided_{ptype}",
                backbone=None,
                noise_schedule=sched,
                input_shape=(4,),
                prediction_type=ptype,
            )
            gmodel = GuidedDiffusionModel(
                cfg,
                rngs=nnx.Rngs(0),
                backbone=_ConsistentPredictionBackbone(ptype, create_noise_schedule(sched)),
                guidance_method="classifier",
                guidance_scale=2.0,
                classifier=cls,
            )
            assert isinstance(gmodel.guidance, ClassifierGuidance)
            gmodel.guidance.class_label = 0
            raw_unguided = gmodel.backbone(x_t, t_arr)
            base_x0 = gmodel.p_mean_variance(
                raw_unguided,
                x_t,
                t_arr,
                clip_denoised=False,
            )["pred_x_start"]
            guided_out = gmodel.guided_sample_step(x_t, t_arr)
            guided_x0 = gmodel.p_mean_variance(
                guided_out,
                x_t,
                t_arr,
                clip_denoised=False,
            )["pred_x_start"]
            pred_x0_by_mode[ptype] = guided_x0
            logit_before = float(cls(gmodel.guidance._scale_for_classifier(base_x0))[0, 0])
            logit_after = float(cls(gmodel.guidance._scale_for_classifier(guided_x0))[0, 0])
            deltas[ptype] = logit_after - logit_before
            assert deltas[ptype] > 0.5

        with jax.enable_x64(True):
            ref_eps_x0_64 = pred_x0_by_mode["epsilon"].astype(jnp.float64)
        for ptype in ("x0", "v"):
            assert_forward_error(
                pred_x0_by_mode[ptype],
                ref_eps_x0_64,
                condition=5.0,
                what=f"ClassifierGuidance clean x0 equivalence ({ptype})",
            )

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

    def test_diffusion_and_score_models_accept_custom_non_iid_noise_and_validate_shape(
        self,
    ) -> None:
        """DiffusionModel.loss_fn and ScoreDiffusionModel.loss honor custom base noise."""
        ddpm_cfg = DDPMConfig(
            name="custom_noise_ddpm",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=8),
            input_shape=(4, 4, 1),
        )
        backbone = _InjectedTrajectoryBackbone(features=1, hidden_dim=8, rngs=nnx.Rngs(0))
        ddpm = DiffusionModel(ddpm_cfg, rngs=nnx.Rngs(1), backbone=backbone)
        x = jax.random.normal(jax.random.key(5), (3, 4, 4, 1), dtype=jnp.float32)
        custom_noise = jnp.full((3, 4, 4, 1), 0.3, dtype=jnp.float32)

        # Identical timestep key + custom noise produces identical loss regardless of noise stream.
        out_kw = ddpm.loss_fn(
            {"x": x},
            rngs=nnx.Rngs(timestep=7, noise=11),
            noise=custom_noise,
        )
        out_batch = ddpm.loss_fn(
            {"x": x, "noise": custom_noise},
            rngs=nnx.Rngs(timestep=7, noise=99),
        )
        assert jnp.array_equal(out_kw["total_loss"], out_batch["total_loss"])
        with pytest.raises(ValueError, match="must match data shape"):
            ddpm.loss_fn(
                {"x": x}, rngs=nnx.Rngs(timestep=7, noise=1), noise=jnp.zeros((3, 2, 4, 1))
            )

        score_cfg = ScoreDiffusionConfig(
            name="custom_noise_score",
            backbone=None,
            noise_schedule=_schedule_config(num_timesteps=8),
            input_shape=(4, 4, 1),
        )
        score_model = ScoreDiffusionModel(
            score_cfg,
            rngs=nnx.Rngs(2),
            backbone=_InjectedTrajectoryBackbone(features=1, hidden_dim=8, rngs=nnx.Rngs(3)),
        )
        loss_a = score_model.loss(x, rngs=nnx.Rngs(timestep=9, noise=1), noise=custom_noise)
        loss_b = score_model.loss(x, rngs=nnx.Rngs(timestep=9, noise=88), noise=custom_noise)
        assert jnp.array_equal(loss_a, loss_b)
        with pytest.raises(ValueError, match="must match data shape"):
            score_model.loss(x, rngs=nnx.Rngs(timestep=9, noise=1), noise=jnp.zeros((3, 2, 4, 1)))
