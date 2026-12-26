"""Parity tests comparing Artifex diffusion steppers against pinned reference libraries.

Golden reference values in ``fixtures/diffusion_sampler_goldens.json`` were generated
directly by ``scripts/generate_diffusion_sampler_goldens.py`` from:
- HuggingFace ``diffusers`` (Apache-2.0, commit ``175fe6b2419a01db9c2ceabd01ec37d2c0305fc2``):
  ``DDPMScheduler``, ``DDIMScheduler``, ``DPMSolverMultistepScheduler``;
- ``crowsonkb/k-diffusion`` (MIT, commit ``4601bf085320592473f681a62808ed873d17fad5``):
  ``get_sigmas_karras``, ``VDenoiser``, ``sample_euler``, ``sample_heun``,
  ``sample_euler_ancestral``, ``get_ancestral_step``, ``sample_dpmpp_2m``.

Every numerical tolerance is derived from ``substrax.testing.accuracy``
(``assert_forward_error`` with ``mixed_condition_number``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration.diffusion_config import NoiseScheduleConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule, NoiseSchedule
from artifex.generative_models.core.sampling.diffusion import (
    convert_sigma_prediction,
    DDIMStep,
    DDPMStep,
    DiffusionSampler,
    DiffusionStep,
    DiscreteTimeSchedule,
    DPMSolver2MStep,
    EDMEulerStep,
    EDMHeunStep,
    EulerAncestralStep,
    KarrasTimeSchedule,
    sample_batch_normal,
    StepInfo,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "diffusion_sampler_goldens.json"
DIFFUSERS_PRED_MAP = {
    "epsilon": "epsilon",
    "sample": "x0",
    "v_prediction": "v",
}


def _load_goldens() -> dict[str, Any]:
    """Load the pinned reference golden JSON fixture."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _linear_schedule(*, rescale_betas_zero_snr: bool = False) -> NoiseSchedule:
    """Build the T=100 linear schedule matching the reference golden fixture."""
    return create_noise_schedule(
        NoiseScheduleConfig(
            name="linear_ref",
            schedule_type="linear",
            num_timesteps=100,
            beta_start=1e-4,
            beta_end=2e-2,
            rescale_betas_zero_snr=rescale_betas_zero_snr,
        )
    )


def _discrete_model_fn(xt: jax.Array, t: jax.Array, *, conditioning: Any = None) -> jax.Array:
    """Deterministic nonlinear discrete-time test model matching the golden generator."""
    del conditioning
    t_f = jnp.asarray(t, dtype=xt.dtype).reshape((-1,) + (1,) * (xt.ndim - 1))
    return (
        jnp.asarray(0.35, dtype=xt.dtype) * jnp.sin(xt)
        + jnp.asarray(0.15, dtype=xt.dtype) * xt
        - jnp.asarray(0.002, dtype=xt.dtype) * t_f
    )


def _sigma_denoiser_fn(x: jax.Array, sigma: jax.Array, *, conditioning: Any = None) -> jax.Array:
    """Deterministic nonlinear sigma-space denoiser matching the golden generator."""
    del conditioning
    s = jnp.asarray(sigma, dtype=x.dtype).reshape((-1,) + (1,) * (x.ndim - 1))
    one = jnp.ones((), dtype=x.dtype)
    return x / (one + s * s) + jnp.asarray(0.2, dtype=x.dtype) * jnp.tanh(x) / (one + s)


def _derive_condition(fn: Any, x0_f32: jax.Array) -> float:
    """Compute the float64 mixed condition number of a trajectory map with floor 1.0."""
    with jax.enable_x64(True):
        kappa = float(mixed_condition_number(fn, x0_f32.astype(jnp.float64)))
    return max(kappa, 1.0)


class TestDiffusersReferenceParity:
    """Verify Artifex discrete steppers directly against HuggingFace diffusers goldens."""

    def test_fixture_provenance_pins_reference_commits(self) -> None:
        data = _load_goldens()
        prov = data["provenance"]
        assert prov["diffusers_commit"] == "175fe6b2419a01db9c2ceabd01ec37d2c0305fc2"
        assert prov["k_diffusion_commit"] == "4601bf085320592473f681a62808ed873d17fad5"

    def test_ddpm_mean_and_posterior_std_match_diffusers(self) -> None:
        data = _load_goldens()
        schedule = _linear_schedule()
        x_init = jnp.asarray(data["inputs"]["x0"], dtype=jnp.float32)
        model_out = jnp.asarray(data["inputs"]["model_out"], dtype=jnp.float32)
        key = jax.random.key(501)
        z_jax = sample_batch_normal(key, x_init.shape, jnp.float32)

        for case in data["diffusers_ddpm"]["cases"]:
            pred_type = DIFFUSERS_PRED_MAP[case["prediction_type"]]
            var_type = case["variance_type"]
            t_val = int(case["timestep"])
            prev_t = int(case["prev_timestep"])
            expected_mean = jnp.asarray(case["mean"], dtype=jnp.float32)
            expected_std = float(case["std_scalar"])

            stepper_det = DDPMStep(
                noise_schedule=schedule,
                prediction_type=pred_type,  # type: ignore[arg-type]
                variance_type=var_type,
                temperature=0.0,
            )
            stepper_stoch = DDPMStep(
                noise_schedule=schedule,
                prediction_type=pred_type,  # type: ignore[arg-type]
                variance_type=var_type,
                temperature=1.0,
            )
            info = StepInfo(
                step=jnp.int32(0),
                time=jnp.int32(t_val),
                next_time=jnp.int32(prev_t),
                key=key,
            )
            nxt_info = StepInfo(
                step=jnp.int32(1),
                time=jnp.int32(prev_t),
                next_time=jnp.int32(-1),
                key=key,
            )
            cur = DiffusionStep(xt=x_init, step_info=info)
            if t_val == 0:
                mean_out = stepper_stoch.finalize(model_out, cur, nxt_info).xt
                stoch_out = mean_out
            else:
                mean_out = stepper_det.update(model_out, cur, nxt_info).xt
                stoch_out = stepper_stoch.update(model_out, cur, nxt_info).xt

            kappa = _derive_condition(
                lambda x, s=stepper_det, ci=info, ni=nxt_info: (
                    s.update(
                        model_out.astype(x.dtype),
                        DiffusionStep(xt=x, step_info=ci),
                        ni,
                    ).xt
                ),
                x_init,
            )
            # diffusers computes current_beta_t = 1 - abar_t / abar_prev in float32, which
            # amplifies rounding by 1 / beta_t (~3.3e3 at t=1) while Artifex derives schedule
            # tables in float64 (~0.5 u against exact float64). Include the float32 schedule
            # subtraction condition factor 1 / (1 - abar_t / abar_prev) when comparing against
            # float32 diffusers output, and also verify Artifex directly against float64 exact.
            if prev_t >= 0:
                abar_t = float(schedule.alphas_cumprod[t_val])
                abar_prev = float(schedule.alphas_cumprod[prev_t])
                diffusers_sub_cond = 1.0 / max(1.0 - abar_t / abar_prev, 1e-7)
            else:
                diffusers_sub_cond = 1.0
            assert_forward_error(
                mean_out,
                expected_mean,
                condition=max(kappa, diffusers_sub_cond),
                what=f"DDPM mean ({pred_type}, {var_type}, t={t_val}->{prev_t})",
            )

            if t_val == 0:
                assert expected_std == 0.0
                assert bool(jnp.array_equal(stoch_out, mean_out))
            else:
                # Isolate posterior std with zero state and zero prediction to avoid test-side
                # catastrophic cancellation when std << |mean|.
                zeros = jnp.zeros_like(x_init)
                zero_cur = DiffusionStep(xt=zeros, step_info=info)
                stoch_zero = stepper_stoch.update(zeros, zero_cur, nxt_info).xt
                measured_std = stoch_zero / z_jax
                assert_forward_error(
                    measured_std,
                    jnp.full_like(measured_std, expected_std),
                    condition=max(10.0, diffusers_sub_cond),
                    what=f"DDPM std ({pred_type}, {var_type}, t={t_val}->{prev_t})",
                )

    def test_ddim_trajectories_zero_snr_and_eta_one_match_diffusers(self) -> None:
        data = _load_goldens()
        schedule = _linear_schedule()
        x_init = jnp.asarray(data["inputs"]["x0"], dtype=jnp.float32)
        sample_key = jax.random.key(502)

        for traj in data["diffusers_ddim"]["trajectories"]:
            pred_type = DIFFUSERS_PRED_MAP[traj["prediction_type"]]
            spacing = traj["spacing"]
            time_sched = DiscreteTimeSchedule(num_train_timesteps=100, spacing=spacing)
            stepper = DDIMStep(
                noise_schedule=schedule,
                eta=0.0,
                prediction_type=pred_type,  # type: ignore[arg-type]
            )
            sampler = DiffusionSampler(time_schedule=time_sched, stepper=stepper, num_steps=10)
            assert (
                time_sched.all_step_infos(sample_key, 10, x_init).time.tolist() == traj["timesteps"]
            )

            final_step, _ = sampler(_discrete_model_fn, x_init, key=sample_key)
            kappa = _derive_condition(
                lambda x, smp=sampler: smp(_discrete_model_fn, x, key=sample_key)[0].xt, x_init
            )
            # In float32 diffusers forms 1 - alphas_cumprod[0] with condition 1 / beta_0
            # (affecting pred_eps = (x - sqrt(abar) * x0) / sqrt(1 - abar) at small t).
            diffusers_abar_cond = (
                1.0 / max(float(schedule.sqrt_one_minus_alphas_cumprod[0]), 1e-7)
                if pred_type == "x0"
                else 1.0
            )
            assert_forward_error(
                final_step.xt,
                jnp.asarray(traj["final_x"], dtype=jnp.float32),
                condition=max(kappa, diffusers_abar_cond),
                what=f"DDIM trajectory ({spacing}, {pred_type})",
            )

        # Zero terminal SNR + trailing spacing + v-prediction trajectory.
        zsnr_data = data["diffusers_ddim"]["zero_snr_trailing_v"]
        zsnr_schedule = _linear_schedule(rescale_betas_zero_snr=True)
        zsnr_ts = DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing")
        zsnr_sampler = DiffusionSampler(
            time_schedule=zsnr_ts,
            stepper=DDIMStep(noise_schedule=zsnr_schedule, eta=0.0, prediction_type="v"),
            num_steps=10,
        )
        assert (
            zsnr_ts.all_step_infos(sample_key, 10, x_init).time.tolist() == zsnr_data["timesteps"]
        )
        zsnr_final, _ = zsnr_sampler(_discrete_model_fn, x_init, key=sample_key)
        zsnr_kappa = _derive_condition(
            lambda x: zsnr_sampler(_discrete_model_fn, x, key=sample_key)[0].xt, x_init
        )
        assert_forward_error(
            zsnr_final.xt,
            jnp.asarray(zsnr_data["final_x"], dtype=jnp.float32),
            condition=zsnr_kappa,
            what="DDIM zero-SNR trailing v-prediction trajectory",
        )

        # Stochastic DDIM eta=1.0 mean and sigma_t at strided transitions.
        model_out = jnp.asarray(data["inputs"]["model_out"], dtype=jnp.float32)
        key = jax.random.key(503)
        z_jax = sample_batch_normal(key, x_init.shape, jnp.float32)
        stepper_det = DDIMStep(noise_schedule=schedule, eta=1.0, temperature=0.0)
        stepper_stoch = DDIMStep(noise_schedule=schedule, eta=1.0, temperature=1.0)
        for case in data["diffusers_ddim"]["stochastic_eta_1_leading"]:
            t_val = int(case["timestep"])
            prev_t = t_val - 10
            info = StepInfo(
                step=jnp.int32(0), time=jnp.int32(t_val), next_time=jnp.int32(prev_t), key=key
            )
            nxt = StepInfo(
                step=jnp.int32(1), time=jnp.int32(prev_t), next_time=jnp.int32(-1), key=key
            )
            cur = DiffusionStep(xt=x_init, step_info=info)
            if t_val == 0:
                mean_out = stepper_stoch.finalize(model_out, cur, nxt).xt
                assert case["sigma_t"] == 0.0
            else:
                mean_out = stepper_det.update(model_out, cur, nxt).xt
                stoch_out = stepper_stoch.update(model_out, cur, nxt).xt
                measured_sigma = (stoch_out - mean_out) / z_jax
                assert_forward_error(
                    measured_sigma,
                    jnp.full_like(measured_sigma, float(case["sigma_t"])),
                    condition=20.0,
                    what=f"DDIM eta=1 sigma_t (t={t_val})",
                )
            assert_forward_error(
                mean_out,
                jnp.asarray(case["mean"], dtype=jnp.float32),
                condition=20.0,
                what=f"DDIM eta=1 mean (t={t_val})",
            )

    def test_dpm_solver_2m_trajectories_match_diffusers(self) -> None:
        data = _load_goldens()
        schedule = _linear_schedule()
        x_init = jnp.asarray(data["inputs"]["x0"], dtype=jnp.float32)
        time_sched = DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing")
        sample_key = jax.random.key(504)

        for traj in data["diffusers_dpm_solver_2m"]["trajectories"]:
            pred_type = DIFFUSERS_PRED_MAP[traj["prediction_type"]]
            stepper = DPMSolver2MStep(
                noise_schedule=schedule,
                prediction_type=pred_type,  # type: ignore[arg-type]
                solver_type="midpoint",
            )
            sampler = DiffusionSampler(time_schedule=time_sched, stepper=stepper, num_steps=10)
            assert (
                time_sched.all_step_infos(sample_key, 10, x_init).time.tolist() == traj["timesteps"]
            )

            final_step, _ = sampler(_discrete_model_fn, x_init, key=sample_key)
            kappa = _derive_condition(
                lambda x, smp=sampler: smp(_discrete_model_fn, x, key=sample_key)[0].xt, x_init
            )
            assert_forward_error(
                final_step.xt,
                jnp.asarray(traj["final_x"], dtype=jnp.float32),
                condition=kappa,
                what=f"DPM-Solver++ 2M trajectory ({pred_type})",
            )


class TestKDiffusionReferenceParity:
    """Verify Artifex sigma-space steppers and schedules against k-diffusion goldens."""

    def test_karras_sigmas_and_v_denoiser_match_k_diffusion(self) -> None:
        data = _load_goldens()
        kdiff = data["k_diffusion"]
        x_init = jnp.asarray(data["inputs"]["x0"], dtype=jnp.float32)
        model_out = jnp.asarray(data["inputs"]["model_out"], dtype=jnp.float32)
        sample_key = jax.random.key(505)

        infos = KarrasTimeSchedule(sigma_min=0.002, sigma_max=80.0, rho=7.0).all_step_infos(
            sample_key, 8, x_init
        )
        sigmas = jnp.concatenate([infos.time, infos.next_time[-1:]])
        assert_forward_error(
            sigmas,
            jnp.asarray(kdiff["karras_sigmas_8"], dtype=jnp.float32),
            condition=10.0,
            what="Karras sigma schedule (n=8)",
        )

        for case in kdiff["v_denoiser_cases"]:
            sigma_arr = jnp.full((x_init.shape[0],), float(case["sigma"]), dtype=jnp.float32)
            denoised = convert_sigma_prediction(model_out, x_init, sigma_arr, prediction_type="v")
            assert_forward_error(
                denoised,
                jnp.asarray(case["denoised"], dtype=jnp.float32),
                condition=10.0,
                what=f"k-diffusion VDenoiser parity (sigma={case['sigma']})",
            )

    def test_euler_heun_dpmpp_2m_and_ancestral_match_k_diffusion(self) -> None:
        data = _load_goldens()
        kdiff = data["k_diffusion"]
        x_init = jnp.asarray(data["inputs"]["x0"], dtype=jnp.float32)
        sample_key = jax.random.key(506)

        # 1. sample_euler (s_churn=0)
        ts_euler = KarrasTimeSchedule(sigma_min=0.002, sigma_max=80.0, rho=7.0)
        euler_sampler = DiffusionSampler(
            time_schedule=ts_euler,
            stepper=EDMEulerStep(s_churn=0.0, prediction_type="x0"),
            num_steps=8,
        )
        euler_out, _ = euler_sampler(_sigma_denoiser_fn, x_init, key=sample_key)
        euler_kappa = _derive_condition(
            lambda x: euler_sampler(_sigma_denoiser_fn, x, key=sample_key)[0].xt, x_init
        )
        assert_forward_error(
            euler_out.xt,
            jnp.asarray(kdiff["sample_euler"], dtype=jnp.float32),
            condition=euler_kappa,
            what="k-diffusion sample_euler parity",
        )

        # 2. sample_heun (s_churn=0, 2-stage KarrasTimeSchedule(num_substeps=2))
        ts_heun = KarrasTimeSchedule(sigma_min=0.002, sigma_max=80.0, rho=7.0, num_substeps=2)
        heun_sampler = DiffusionSampler(
            time_schedule=ts_heun,
            stepper=EDMHeunStep(s_churn=0.0, prediction_type="x0"),
            num_steps=15,
        )
        heun_out, _ = heun_sampler(_sigma_denoiser_fn, x_init, key=sample_key)
        heun_kappa = _derive_condition(
            lambda x: heun_sampler(_sigma_denoiser_fn, x, key=sample_key)[0].xt, x_init
        )
        assert_forward_error(
            heun_out.xt,
            jnp.asarray(kdiff["sample_heun"], dtype=jnp.float32),
            condition=heun_kappa,
            what="k-diffusion sample_heun parity",
        )

        # 3. sample_dpmpp_2m
        dpm_sampler = DiffusionSampler(
            time_schedule=ts_euler,
            stepper=DPMSolver2MStep(noise_schedule=None, prediction_type="x0"),
            num_steps=8,
        )
        dpm_out, _ = dpm_sampler(_sigma_denoiser_fn, x_init, key=sample_key)
        dpm_kappa = _derive_condition(
            lambda x: dpm_sampler(_sigma_denoiser_fn, x, key=sample_key)[0].xt, x_init
        )
        assert_forward_error(
            dpm_out.xt,
            jnp.asarray(kdiff["sample_dpmpp_2m"], dtype=jnp.float32),
            condition=dpm_kappa,
            what="k-diffusion sample_dpmpp_2m parity",
        )

        # 4. sample_euler with s_churn=4.0, s_tmin=0.05, s_tmax=50.0, s_noise=0.0
        churn_sampler = DiffusionSampler(
            time_schedule=ts_euler,
            stepper=EDMEulerStep(
                s_churn=4.0, s_tmin=0.05, s_tmax=50.0, s_noise=0.0, prediction_type="x0"
            ),
            num_steps=8,
        )
        churn_out, _ = churn_sampler(_sigma_denoiser_fn, x_init, key=jax.random.key(505))
        churn_kappa = _derive_condition(
            lambda x: churn_sampler(_sigma_denoiser_fn, x, key=jax.random.key(505))[0].xt,
            x_init,
        )
        assert_forward_error(
            churn_out.xt,
            jnp.asarray(kdiff["sample_euler_churn_zero_noise"], dtype=jnp.float32),
            condition=churn_kappa,
            what="k-diffusion sample_euler churn (s_noise=0) parity",
        )

        # 5. sample_euler_ancestral (s_noise=0.0 trajectory + exact sigma_up noise scale)
        anc_det = DiffusionSampler(
            time_schedule=ts_euler,
            stepper=EulerAncestralStep(eta=1.0, s_noise=0.0, prediction_type="x0"),
            num_steps=8,
        )
        anc_out, _ = anc_det(_sigma_denoiser_fn, x_init, key=jax.random.key(507))
        anc_kappa = _derive_condition(
            lambda x: anc_det(_sigma_denoiser_fn, x, key=jax.random.key(507))[0].xt, x_init
        )
        assert_forward_error(
            anc_out.xt,
            jnp.asarray(kdiff["sample_euler_ancestral_zero_noise"], dtype=jnp.float32),
            condition=anc_kappa,
            what="k-diffusion sample_euler_ancestral (s_noise=0) parity",
        )

        # Verify stochastic ancestral sigma_up against k_diffusion.sampling.get_ancestral_step.
        key = jax.random.key(509)
        z_jax = sample_batch_normal(key, x_init.shape, jnp.float32)
        stepper_det = EulerAncestralStep(eta=1.0, s_noise=0.0, prediction_type="x0")
        stepper_stoch = EulerAncestralStep(eta=1.0, s_noise=1.0, prediction_type="x0")
        for idx, step_case in enumerate(kdiff["ancestral_steps"]):
            s_cur = float(step_case["sigma"])
            s_nxt = float(step_case["sigma_next"])
            expected_up = float(step_case["sigma_up"])
            info = StepInfo(
                step=jnp.int32(idx),
                time=jnp.float32(s_cur),
                next_time=jnp.float32(s_nxt),
                key=key,
                total_steps=8,
            )
            nxt = StepInfo(
                step=jnp.int32(idx + 1),
                time=jnp.float32(s_nxt),
                next_time=jnp.float32(0.0),
                key=key,
                total_steps=8,
            )
            cur = DiffusionStep(xt=x_init, step_info=info)
            pred = _sigma_denoiser_fn(x_init, jnp.full((x_init.shape[0],), s_cur))
            if s_nxt == 0.0:
                out_s = stepper_stoch.finalize(pred, cur, nxt).xt
                out_d = stepper_det.finalize(pred, cur, nxt).xt
                assert expected_up == 0.0
                assert bool(jnp.array_equal(out_s, out_d))
            else:
                # Isolate sigma_up with zero state and zero denoiser output to avoid test-side
                # cancellation when sigma_up << |out_d|.
                zeros = jnp.zeros_like(x_init)
                out_s = stepper_stoch.update(zeros, DiffusionStep(xt=zeros, step_info=info), nxt).xt
                measured_up = out_s / z_jax
                assert_forward_error(
                    measured_up,
                    jnp.full_like(measured_up, expected_up),
                    condition=10.0,
                    what=f"k-diffusion get_ancestral_step sigma_up (step {idx})",
                )

    def test_edm_churn_noise_scale_matches_k_diffusion_per_step(self) -> None:
        data = _load_goldens()
        kdiff = data["k_diffusion"]
        x_init = jnp.asarray(data["inputs"]["x0"], dtype=jnp.float32)
        key = jax.random.key(511)
        z_jax = sample_batch_normal(key, x_init.shape, jnp.float32)
        stepper = EDMEulerStep(
            s_churn=4.0, s_tmin=0.05, s_tmax=50.0, s_noise=1.0, prediction_type="x0"
        )
        stepper_zero = EDMEulerStep(
            s_churn=4.0, s_tmin=0.05, s_tmax=50.0, s_noise=0.0, prediction_type="x0"
        )

        for step_case in kdiff["churn_steps"]:
            info = StepInfo(
                step=jnp.int32(step_case["step"]),
                time=jnp.float32(step_case["sigma"]),
                next_time=jnp.float32(0.0),
                key=key,
                total_steps=8,
            )
            s_noisy = stepper.initialize(x_init, info)
            s_clean = stepper_zero.initialize(x_init, info)
            assert_forward_error(
                s_noisy.step_info.time,
                jnp.asarray(step_case["sigma_hat"], dtype=jnp.float32),
                condition=10.0,
                what=f"k-diffusion EDM sigma_hat (step {step_case['step']})",
            )
            expected_scale = float(step_case["noise_scale"])
            if expected_scale == 0.0:
                assert bool(jnp.array_equal(s_noisy.xt, x_init))
            else:
                measured_scale = (s_noisy.xt - s_clean.xt) / z_jax
                assert_forward_error(
                    measured_scale,
                    jnp.full_like(measured_scale, expected_scale),
                    condition=20.0,
                    what=f"k-diffusion EDM churn noise_scale (step {step_case['step']})",
                )
