"""Tests for the shared model-independent diffusion sampler.

Covers:
1. Per-stepper parity against float64 reference formulas (diffusers, k-diffusion,
   improved-diffusion) within LAPACK problem-conditioned bounds.
2. Prediction-type oracles (epsilon, x0, v, score) recovering exact x0 through every stepper.
3. Exact Gaussian-target invariance for stochastic steppers using the DKW inequality with
   planted-defect positive controls (reused key and wrong noise scale).
4. Documented diffusion sampling pitfalls: final-step noise, final denoise, timestep
   spacing + steps_offset, zero terminal SNR, variance types, DDIM eta, x0 projection,
   sigma input scaling, CFG convention + limited-interval guidance, batch-size-independent
   reproducibility, caller-owned loops, early stopping, and DiffusionInferenceConfig wiring.
5. JAX transforms (jit, vmap, grad under strict dtype promotion and debug_nans),
   single-scan jaxpr, zero per-step Python dispatch, compilation caching, and key contract.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from scipy import stats
from substrax.testing import by_package, counted_calls, per_iteration
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.compiles import expect_compiles
from substrax.testing.jax_calls import JAX_CALL_WEIGHTS

from artifex.generative_models.core.configuration import (
    DiffusionInferenceConfig,
    DynamicThresholdConfig,
    NoiseScheduleConfig,
    StaticThresholdConfig,
)
from artifex.generative_models.core.noise_schedule import create_noise_schedule, NoiseSchedule
from artifex.generative_models.core.sampling import (
    build_diffusion_sampler,
    ClassifierFreeGuidance,
    ContinuousTimeSchedule,
    convert_discrete_prediction,
    convert_sigma_prediction,
    DDIMStep,
    DDPMStep,
    DiffusionSampler,
    DiffusionSamplerWithEarlyStopping,
    DiffusionStep,
    discrete_timesteps,
    DiscreteTimeSchedule,
    DPMSolver2MStep,
    EDMEulerStep,
    EDMHeunStep,
    EulerAncestralStep,
    FlowEulerStep,
    KarrasTimeSchedule,
    make_cfg_inference_fn,
    make_scaled_sigma_inference_fn,
    sample_batch_normal,
    scale_sigma_model_input,
    StepInfo,
    VESDEStep,
)
from tests.artifex.generative_models.core.sampling.law import dkw_bound, sup_distance


def _linear_schedule(
    num_timesteps: int = 100,
    *,
    rescale_betas_zero_snr: bool = False,
) -> NoiseSchedule:
    return create_noise_schedule(
        NoiseScheduleConfig(
            name="linear_test",
            schedule_type="linear",
            num_timesteps=num_timesteps,
            beta_start=1e-4,
            beta_end=2e-2,
            rescale_betas_zero_snr=rescale_betas_zero_snr,
        )
    )


def _cosine_schedule(num_timesteps: int = 1000) -> NoiseSchedule:
    return create_noise_schedule(
        NoiseScheduleConfig(
            name="cosine_test",
            schedule_type="cosine",
            num_timesteps=num_timesteps,
            beta_start=1e-4,
            beta_end=2e-2,
        )
    )


def _make_step_pair(
    t: int,
    t_prev: int,
    key: jax.Array,
    step_idx: int = 0,
) -> tuple[StepInfo, StepInfo]:
    cur = StepInfo(
        step=jnp.int32(step_idx),
        time=jnp.int32(t),
        next_time=jnp.int32(t_prev),
        key=key,
    )
    nxt = StepInfo(
        step=jnp.int32(step_idx + 1),
        time=jnp.int32(t_prev),
        next_time=jnp.int32(max(t_prev - 1, -1)),
        key=key,
    )
    return cur, nxt


# --------------------------------------------------------------------------------------
# 1. Stepper mathematical parity vs float64 reference formulas
# --------------------------------------------------------------------------------------


class TestStepperFloat64Parity:
    """Verify every stepper matches its float64 reference formula within derived bounds."""

    @pytest.mark.parametrize(
        "variance_type", ["fixed_small", "fixed_large", "learned", "learned_range"]
    )
    def test_ddpm_step_matches_float64_reference(self, variance_type: Any) -> None:
        schedule = _linear_schedule(100)
        t, t_prev = 37, 25
        key = jax.random.key(11)
        x_t = jax.random.normal(jax.random.key(1), (3, 5), dtype=jnp.float32)
        eps = jax.random.normal(jax.random.key(2), (3, 5), dtype=jnp.float32)
        pred_var = jax.random.uniform(jax.random.key(3), (3, 5), minval=-0.8, maxval=0.8)
        model_out = (
            jnp.concatenate([eps, pred_var], axis=-1)
            if variance_type in ("learned", "learned_range")
            else eps
        )
        noise = sample_batch_normal(key, x_t.shape, jnp.float32)

        stepper = DDPMStep(noise_schedule=schedule, variance_type=variance_type)
        cur_info, next_info = _make_step_pair(t, t_prev, key)
        actual = stepper.update(model_out, DiffusionStep(xt=x_t, step_info=cur_info), next_info).xt

        betas_64 = np.linspace(1e-4, 2e-2, 100, dtype=np.float64)
        abar_64 = np.cumprod(1.0 - betas_64)
        at, ap = abar_64[t], abar_64[t_prev]
        bt = 1.0 - at
        bp = 1.0 - ap
        cur_alpha = at / ap
        cur_beta = 1.0 - cur_alpha

        with jax.enable_x64(True):

            def ref_fn(
                x_in: jax.Array, e_in: jax.Array, z_in: jax.Array, v_in: jax.Array
            ) -> jax.Array:
                x0 = (x_in - jnp.sqrt(bt) * e_in) / jnp.sqrt(at)
                c1 = jnp.sqrt(ap) * cur_beta / bt
                c2 = jnp.sqrt(cur_alpha) * bp / bt
                mean = c1 * x0 + c2 * x_in
                small_var = max(bp * cur_beta / bt, 1e-20)
                if variance_type == "fixed_small":
                    std = jnp.sqrt(small_var)
                elif variance_type == "fixed_large":
                    std = jnp.sqrt(cur_beta)
                elif variance_type == "learned":
                    std = jnp.exp(0.5 * v_in)
                else:
                    frac = 0.5 * (v_in + 1.0)
                    log_var = frac * math.log(cur_beta) + (1.0 - frac) * math.log(small_var)
                    std = jnp.exp(0.5 * log_var)
                return mean + std * z_in

            args_64 = tuple(a.astype(jnp.float64) for a in (x_t, eps, noise, pred_var))
            ref = ref_fn(*args_64)
            kappa = mixed_condition_number(ref_fn, *args_64)

        assert_forward_error(actual, ref, condition=kappa, what=f"DDPMStep ({variance_type})")

    @pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
    def test_ddim_step_matches_float64_reference_including_high_t_cosine(self, eta: float) -> None:
        schedule = _cosine_schedule(1000)
        t, t_prev = 999, 998
        key = jax.random.key(21)
        x_t = jax.random.normal(jax.random.key(22), (2, 7), dtype=jnp.float32)
        eps = jax.random.normal(jax.random.key(23), (2, 7), dtype=jnp.float32)
        noise = sample_batch_normal(key, x_t.shape, jnp.float32)

        stepper = DDIMStep(noise_schedule=schedule, eta=eta)
        cur_info, next_info = _make_step_pair(t, t_prev, key)
        actual = stepper.update(eps, DiffusionStep(xt=x_t, step_info=cur_info), next_info).xt

        betas_64 = schedule._compute_betas(1e-4, 2e-2, 1000)
        abar_64 = np.cumprod(1.0 - betas_64)
        at, ap = abar_64[t], abar_64[t_prev]
        oma_t, oma_p = 1.0 - at, 1.0 - ap
        sigma_t = eta * math.sqrt((oma_p / oma_t) * ((ap - at) / ap))
        dir_coeff = math.sqrt(
            max(oma_p * ((1.0 - eta * eta) + (eta * eta) * (at / ap) * (oma_p / oma_t)), 0.0)
        )

        with jax.enable_x64(True):

            def ref_fn(x_in: jax.Array, e_in: jax.Array, z_in: jax.Array) -> jax.Array:
                x0 = (x_in - math.sqrt(oma_t) * e_in) / math.sqrt(at)
                return math.sqrt(ap) * x0 + dir_coeff * e_in + sigma_t * z_in

            args_64 = tuple(a.astype(jnp.float64) for a in (x_t, eps, noise))
            ref = ref_fn(*args_64)
            kappa = mixed_condition_number(ref_fn, *args_64)

        assert_forward_error(actual, ref, condition=kappa, what=f"DDIMStep (cosine, eta={eta})")

    def test_edm_euler_and_heun_match_k_diffusion_float64_reference(self) -> None:
        s0, s1 = 4.0, 1.5
        key = jax.random.key(31)
        x = jax.random.normal(jax.random.key(32), (2, 5), dtype=jnp.float32)

        # Linear denoiser D(x, sigma) = x / (1 + sigma^2) (exact for N(0, I) data).
        def denoiser(xt: jax.Array, sigma: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del conditioning
            s = sigma.astype(xt.dtype)[:, None]
            return xt / (1.0 + s * s)

        # Compare 1-step Heun against float64 Karras Algorithm 2 reference.
        heun = EDMHeunStep(prediction_type="x0")
        schedule = KarrasTimeSchedule(sigma_min=s1, sigma_max=s0, rho=1.0, num_substeps=2)
        final_heun, traj = DiffusionSampler(
            time_schedule=schedule, stepper=heun, num_steps=3, store_trajectory=True
        )(denoiser, x, key=key)
        assert traj is not None
        # traj[0]=init, traj[1]=predictor trial, traj[2]=Heun corrected at s1, traj[3]=final denoise.
        mid_actual = traj.xt[2]
        assert jnp.all(jnp.isfinite(final_heun.xt))

        with jax.enable_x64(True):

            def ref_heun_step(x_in: jax.Array) -> jax.Array:
                d1_den = x_in / (1.0 + s0 * s0)
                d1 = (x_in - d1_den) / s0
                x_trial = x_in + d1 * (s1 - s0)
                d2_den = x_trial / (1.0 + s1 * s1)
                d2 = (x_trial - d2_den) / s1
                return x_in + 0.5 * (d1 + d2) * (s1 - s0)

            x_64 = x.astype(jnp.float64)
            ref_mid = ref_heun_step(x_64)
            kappa = mixed_condition_number(ref_heun_step, x_64)

        assert_forward_error(mid_actual, ref_mid, condition=kappa, what="EDMHeunStep stage 1->2")

        # 2nd-order Heun exhibits quadratic convergence (order ~ 2) vs 1st-order Euler (~ 1)
        # on a uniform sigma grid with M=17 (16 intervals) vs M=33 (32 intervals, exact halving).
        def _ode_error(stepper_cls: Any, n_sigmas: int) -> float:
            is_heun = stepper_cls is EDMHeunStep
            sched = KarrasTimeSchedule(
                sigma_min=0.5, sigma_max=5.0, rho=1.0, num_substeps=2 if is_heun else 1
            )
            stepper = stepper_cls(prediction_type="x0")
            n_evals = (2 * n_sigmas - 1) if is_heun else n_sigmas
            out, _ = DiffusionSampler(time_schedule=sched, stepper=stepper, num_steps=n_evals)(
                denoiser, x, key=key
            )
            exact = x * math.sqrt((1.0 + 0.5**2) / (1.0 + 5.0**2)) / (1.0 + 0.5**2)
            return float(jnp.max(jnp.abs(out.xt - exact)))

        n1, n2 = 17, 33  # 16 and 32 uniform intervals -> refinement ratio 2.0
        ratio = (n2 - 1) / (n1 - 1)
        err_euler_1, err_euler_2 = _ode_error(EDMEulerStep, n1), _ode_error(EDMEulerStep, n2)
        err_heun_1, err_heun_2 = _ode_error(EDMHeunStep, n1), _ode_error(EDMHeunStep, n2)
        order_euler = math.log(err_euler_1 / err_euler_2) / math.log(ratio)
        order_heun = math.log(err_heun_1 / err_heun_2) / math.log(ratio)
        assert 0.9 < order_euler < 1.15
        assert 1.9 < order_heun < 2.15
        assert err_heun_2 < err_euler_2

    def test_euler_ancestral_matches_k_diffusion_float64_reference(self) -> None:
        s_from, s_to, eta = 3.0, 1.2, 0.85
        key = jax.random.key(41)
        x = jax.random.normal(jax.random.key(42), (3, 5), dtype=jnp.float32)
        denoised = jax.random.normal(jax.random.key(43), (3, 5), dtype=jnp.float32)
        noise = sample_batch_normal(key, x.shape, jnp.float32)

        stepper = EulerAncestralStep(eta=eta, s_noise=1.0, prediction_type="x0")
        cur_info = StepInfo(
            step=jnp.int32(0),
            time=jnp.float32(s_from),
            next_time=jnp.float32(s_to),
            key=key,
        )
        next_info = StepInfo(
            step=jnp.int32(1),
            time=jnp.float32(s_to),
            next_time=jnp.float32(0.0),
            key=key,
        )
        actual = stepper.update(denoised, DiffusionStep(xt=x, step_info=cur_info), next_info).xt

        s_up = min(s_to, eta * math.sqrt(s_to**2 * (s_from**2 - s_to**2) / s_from**2))
        s_down = math.sqrt(s_to**2 - s_up**2)
        with jax.enable_x64(True):

            def ref_fn(x_in: jax.Array, d_in: jax.Array, z_in: jax.Array) -> jax.Array:
                slope = (x_in - d_in) / s_from
                return x_in + slope * (s_down - s_from) + s_up * z_in

            args_64 = tuple(a.astype(jnp.float64) for a in (x, denoised, noise))
            ref = ref_fn(*args_64)
            kappa = mixed_condition_number(ref_fn, *args_64)

        assert_forward_error(actual, ref, condition=kappa, what="EulerAncestralStep")

    @pytest.mark.parametrize("solver_type", ["midpoint", "heun"])
    def test_dpm_solver_2m_discrete_and_sigma_match_float64_reference(
        self, solver_type: Any
    ) -> None:
        schedule = _linear_schedule(100)
        t0, t1, t2 = 80, 50, 20
        key = jax.random.key(51)
        x = jax.random.normal(jax.random.key(52), (2, 5), dtype=jnp.float32)
        m0 = jax.random.normal(jax.random.key(53), (2, 5), dtype=jnp.float32)
        m1 = jax.random.normal(jax.random.key(54), (2, 5), dtype=jnp.float32)

        stepper = DPMSolver2MStep(
            noise_schedule=schedule, solver_type=solver_type, prediction_type="x0"
        )
        info0 = StepInfo(step=jnp.int32(0), time=jnp.int32(t0), next_time=jnp.int32(t1), key=key)
        info1 = StepInfo(step=jnp.int32(1), time=jnp.int32(t1), next_time=jnp.int32(t2), key=key)
        info2 = StepInfo(step=jnp.int32(2), time=jnp.int32(t2), next_time=jnp.int32(-1), key=key)
        s0 = stepper.initialize(x, info0)
        s1 = stepper.update(m0, s0, info1)
        s2 = stepper.update(m1, s1, info2)

        betas_64 = np.linspace(1e-4, 2e-2, 100, dtype=np.float64)
        abar_64 = np.cumprod(1.0 - betas_64)
        a = np.sqrt(abar_64)
        sig = np.sqrt(1.0 - abar_64)
        lam = np.log(a) - np.log(sig)
        h_first = lam[t1] - lam[t0]
        h_second = lam[t2] - lam[t1]
        r0 = h_first / h_second

        with jax.enable_x64(True):

            def ref_two_steps(x_in: jax.Array, p0: jax.Array, p1: jax.Array) -> jax.Array:
                x_mid = (sig[t1] / sig[t0]) * x_in - a[t1] * math.expm1(-h_first) * p0
                d1 = (p1 - p0) / r0
                base = (sig[t2] / sig[t1]) * x_mid - a[t2] * math.expm1(-h_second) * p1
                if solver_type == "midpoint":
                    return base - 0.5 * a[t2] * math.expm1(-h_second) * d1
                return base + a[t2] * (math.expm1(-h_second) / h_second + 1.0) * d1

            args_64 = tuple(arr.astype(jnp.float64) for arr in (x, m0, m1))
            ref = ref_two_steps(*args_64)
            kappa = mixed_condition_number(ref_two_steps, *args_64)

        assert_forward_error(s2.xt, ref, condition=kappa, what=f"DPMSolver2MStep ({solver_type})")

        # Sigma-space DPM-Solver++(2M) matches k-diffusion sample_dpmpp_2m formula.
        sig_stepper = DPMSolver2MStep(
            noise_schedule=None, solver_type=solver_type, prediction_type="x0"
        )
        sg0, sg1, sg2 = 5.0, 2.0, 0.5
        si0 = StepInfo(
            step=jnp.int32(0), time=jnp.float32(sg0), next_time=jnp.float32(sg1), key=key
        )
        si1 = StepInfo(
            step=jnp.int32(1), time=jnp.float32(sg1), next_time=jnp.float32(sg2), key=key
        )
        si2 = StepInfo(
            step=jnp.int32(2), time=jnp.float32(sg2), next_time=jnp.float32(0.0), key=key
        )
        st1 = sig_stepper.update(m0, sig_stepper.initialize(x, si0), si1)
        st2 = sig_stepper.update(m1, st1, si2)

        l0, l1, l2 = -math.log(sg0), -math.log(sg1), -math.log(sg2)
        h0_s, h1_s = l1 - l0, l2 - l1
        r_s = h0_s / h1_s
        with jax.enable_x64(True):

            def ref_sigma(x_in: jax.Array, p0: jax.Array, p1: jax.Array) -> jax.Array:
                xm = (sg1 / sg0) * x_in - math.expm1(-h0_s) * p0
                d1 = (p1 - p0) / r_s
                base = (sg2 / sg1) * xm - math.expm1(-h1_s) * p1
                if solver_type == "midpoint":
                    return base - 0.5 * math.expm1(-h1_s) * d1
                return base + (math.expm1(-h1_s) / h1_s + 1.0) * d1

            args_64 = tuple(arr.astype(jnp.float64) for arr in (x, m0, m1))
            ref_s = ref_sigma(*args_64)
            kappa_s = mixed_condition_number(ref_sigma, *args_64)

        assert_forward_error(
            st2.xt, ref_s, condition=kappa_s, what=f"DPMSolver2MStep sigma ({solver_type})"
        )

    @pytest.mark.parametrize(("t_start", "t_end"), [(1.0, 0.0), (0.0, 1.0)])
    def test_flow_euler_step_exact_on_straight_flow(self, t_start: float, t_end: float) -> None:
        x_start = jnp.array([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]], dtype=jnp.float32)
        x_target = jnp.array([[-0.5, 0.75, 2.0], [1.0, -1.0, 0.25]], dtype=jnp.float32)
        velocity = (x_target - x_start) / (t_end - t_start)

        def vel_fn(xt: jax.Array, time: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del xt, time, conditioning
            return velocity

        sampler = DiffusionSampler(
            time_schedule=ContinuousTimeSchedule(t_start=t_start, t_end=t_end),
            stepper=FlowEulerStep(),
            num_steps=8,
        )
        final_step, _ = sampler(vel_fn, x_start, key=jax.random.key(61))
        assert_forward_error(
            final_step.xt,
            np.asarray(x_target, dtype=np.float64),
            condition=2.0,
            what=f"FlowEulerStep ({t_start}->{t_end})",
        )


# --------------------------------------------------------------------------------------
# 2. Prediction-type oracles (epsilon, x0, v, score) recovering exact x0
# --------------------------------------------------------------------------------------


class TestPredictionTypeOracles:
    """Every prediction parameterization recovers exact clean x0 through every stepper."""

    @pytest.mark.parametrize("prediction_type", ["epsilon", "x0", "v", "score"])
    @pytest.mark.parametrize("stepper_kind", ["ddpm", "ddim", "dpmpp_2m"])
    def test_discrete_oracle_recovers_exact_x0(
        self,
        prediction_type: Any,
        stepper_kind: str,
    ) -> None:
        schedule = _linear_schedule(50)
        x0_true = jnp.array([[0.8, -0.4, 0.2, -0.9, 0.3], [-0.5, 0.6, -0.1, 0.4, 0.7]])
        eps_true = jax.random.normal(jax.random.key(71), x0_true.shape, dtype=jnp.float32)
        t_init = jnp.full((2,), 49, dtype=jnp.int32)
        x_init = schedule.q_sample(x0_true, t_init, eps_true)

        def oracle(xt: jax.Array, timesteps: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del conditioning
            t_idx = jnp.asarray(timesteps, dtype=jnp.int32)
            a = schedule.sqrt_alphas_cumprod[t_idx][:, None]
            s = schedule.sqrt_one_minus_alphas_cumprod[t_idx][:, None]
            eps = (xt - a * x0_true) / s
            if prediction_type == "epsilon":
                return eps
            if prediction_type == "x0":
                return x0_true
            if prediction_type == "v":
                return a * eps - s * x0_true
            return -eps / s

        if stepper_kind == "ddpm":
            stepper: Any = DDPMStep(
                noise_schedule=schedule, prediction_type=prediction_type, temperature=0.0
            )
        elif stepper_kind == "ddim":
            stepper = DDIMStep(noise_schedule=schedule, eta=0.0, prediction_type=prediction_type)
        else:
            stepper = DPMSolver2MStep(noise_schedule=schedule, prediction_type=prediction_type)

        sampler = DiffusionSampler(
            time_schedule=DiscreteTimeSchedule(num_train_timesteps=50, spacing="trailing"),
            stepper=stepper,
            num_steps=10,
        )
        final_step, _ = sampler(oracle, x_init, key=jax.random.key(72))
        assert_forward_error(
            final_step.xt,
            np.asarray(x0_true, dtype=np.float64),
            condition=100.0,
            what=f"{stepper_kind} with {prediction_type} oracle",
        )

    @pytest.mark.parametrize("prediction_type", ["x0", "epsilon", "score", "v"])
    @pytest.mark.parametrize("stepper_kind", ["euler", "heun", "euler_ancestral", "dpmpp_2m"])
    def test_sigma_oracle_recovers_exact_x0(
        self,
        prediction_type: Any,
        stepper_kind: str,
    ) -> None:
        x0_true = jnp.array([[0.5, -0.3, 1.1, -0.7, 0.2]])
        eps_true = jax.random.normal(jax.random.key(81), x0_true.shape, dtype=jnp.float32)
        sigma_max = 4.0
        x_init = x0_true + sigma_max * eps_true

        def oracle(xt: jax.Array, sigma: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del conditioning
            s = sigma[:, None]
            eps = (xt - x0_true) / s
            if prediction_type == "x0":
                return x0_true
            if prediction_type == "epsilon":
                return eps
            if prediction_type == "score":
                return -eps / s
            # VP v = (eps - sigma * x0) / sqrt(1 + sigma^2) matching diffusers and k-diffusion VDenoiser.
            return (eps - s * x0_true) * jax.lax.rsqrt(1.0 + s * s)

        if stepper_kind == "euler":
            stepper: Any = EDMEulerStep(prediction_type=prediction_type)
            sched = KarrasTimeSchedule(sigma_min=0.02, sigma_max=sigma_max, rho=7.0)
            n_evals = 8
        elif stepper_kind == "heun":
            stepper = EDMHeunStep(prediction_type=prediction_type)
            sched = KarrasTimeSchedule(sigma_min=0.02, sigma_max=sigma_max, rho=7.0, num_substeps=2)
            n_evals = 15
        elif stepper_kind == "euler_ancestral":
            stepper = EulerAncestralStep(eta=0.0, prediction_type=prediction_type)
            sched = KarrasTimeSchedule(sigma_min=0.02, sigma_max=sigma_max, rho=7.0)
            n_evals = 8
        else:
            stepper = DPMSolver2MStep(noise_schedule=None, prediction_type=prediction_type)
            sched = KarrasTimeSchedule(sigma_min=0.02, sigma_max=sigma_max, rho=7.0)
            n_evals = 8

        sampler = DiffusionSampler(
            time_schedule=sched,
            stepper=stepper,
            num_steps=n_evals,
        )
        final_step, _ = sampler(oracle, x_init, key=jax.random.key(82))
        assert_forward_error(
            final_step.xt,
            np.asarray(x0_true, dtype=np.float64),
            condition=200.0,
            what=f"sigma {stepper_kind} with {prediction_type} oracle",
        )


# --------------------------------------------------------------------------------------
# 3. Exact Gaussian-target invariance via DKW inequality + planted-defect controls
# --------------------------------------------------------------------------------------


class TestStochasticExactInvarianceDKW:
    """Verify stochastic steppers preserve an analytic Gaussian target (DKW + controls)."""

    PATHS = 16_384
    MU = 0.75
    SIGMA_0 = 0.6

    def _run_discrete_gaussian_chains(
        self,
        stepper_kind: str,
        *,
        temperature: float = 1.0,
        reuse_key: bool = False,
    ) -> np.ndarray:
        schedule = _linear_schedule(20)
        abar_init = float(schedule.alphas_cumprod[19])
        # Exact marginal of q(x_19) for x_0 ~ N(MU, SIGMA_0^2):
        init_mean = math.sqrt(abar_init) * self.MU
        init_std = math.sqrt(abar_init * self.SIGMA_0**2 + (1.0 - abar_init))

        def analytic_eps(
            xt: jax.Array, timesteps: jax.Array, *, conditioning: Any = None
        ) -> jax.Array:
            del conditioning
            t_idx = jnp.asarray(timesteps, dtype=jnp.int32)
            a = schedule.sqrt_alphas_cumprod[t_idx][:, None]
            abar = schedule.alphas_cumprod[t_idx][:, None]
            s = schedule.sqrt_one_minus_alphas_cumprod[t_idx][:, None]
            oma = schedule.one_minus_alphas_cumprod[t_idx][:, None]
            # Exact score of N(a * mu, abar * sigma_0^2 + oma): -(xt - a*mu) / var_t
            # Exact E[eps | x_t] = -s * score = s * (xt - a * mu) / (abar * sigma_0^2 + oma)
            var_t = abar * (self.SIGMA_0**2) + oma
            return s * (xt - a * self.MU) / var_t

        if stepper_kind == "ddpm":
            stepper: Any = DDPMStep(
                noise_schedule=schedule, variance_type="fixed_small", temperature=temperature
            )
        else:
            stepper = DDIMStep(noise_schedule=schedule, eta=1.0, temperature=temperature)

        # For x_0 ~ N(mu, sigma_0^2), the true reverse transition p(x_{t-1} | x_t) has
        # posterior variance Var(x_{t-1} | x_t) = beta_t * (1 - abar_{t-1}) / (1 - abar_t)
        # * (1 + beta_t * ...). Under the standard DDPM fixed_small variance, the exact
        # linear-Gaussian chain law after 20 steps is analytically computable in float64!
        k_init, k_run = jax.random.split(jax.random.key(101))
        x_init = init_mean + init_std * jax.random.normal(
            k_init, (self.PATHS, 1), dtype=jnp.float32
        )

        if reuse_key:
            # Planted defect: reuse a single step key for every step (breaks independence).
            bad_key = jax.random.key(102)
            times = jnp.arange(19, -1, -1, dtype=jnp.int32)
            next_times = jnp.concatenate([times[1:], jnp.array([-1], dtype=jnp.int32)])
            step = stepper.initialize(
                x_init,
                StepInfo(step=jnp.int32(0), time=times[0], next_time=next_times[0], key=bad_key),
            )
            for idx in range(19):
                pred = analytic_eps(step.xt, jnp.full((self.PATHS,), times[idx], dtype=jnp.int32))
                next_info = StepInfo(
                    step=jnp.int32(idx + 1),
                    time=times[idx + 1],
                    next_time=next_times[idx + 1],
                    key=bad_key,
                )
                step = stepper.update(pred, step, next_info)
            pred_last = analytic_eps(step.xt, jnp.zeros((self.PATHS,), dtype=jnp.int32))
            term_info = StepInfo(
                step=jnp.int32(20), time=jnp.int32(-1), next_time=jnp.int32(-1), key=bad_key
            )
            return np.asarray(stepper.finalize(pred_last, step, term_info).xt[:, 0])

        sampler = DiffusionSampler(
            time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="leading"),
            stepper=stepper,
            num_steps=20,
        )
        final_step, _ = jax.jit(lambda x0, k: sampler(analytic_eps, x0, key=k))(x_init, k_run)
        return np.asarray(final_step.xt[:, 0])

    def _exact_discrete_chain_law(self) -> tuple[float, float]:
        """Propagate exact Gaussian (mean, variance) through the 20-step DDPM recursion."""
        betas = np.linspace(1e-4, 2e-2, 20, dtype=np.float64)
        abar = np.cumprod(1.0 - betas)
        mean = math.sqrt(abar[19]) * self.MU
        var = abar[19] * self.SIGMA_0**2 + (1.0 - abar[19])
        for t in range(19, -1, -1):
            a_t = math.sqrt(abar[t])
            oma_t = 1.0 - abar[t]
            ap = abar[t - 1] if t > 0 else 1.0
            omp = 1.0 - ap
            cur_alpha = abar[t] / ap
            cur_beta = 1.0 - cur_alpha
            c1 = math.sqrt(ap) * cur_beta / oma_t
            c2 = math.sqrt(cur_alpha) * omp / oma_t
            # x0_hat(x_t) = (x_t - oma_t * (x_t - a_t * mu) / var_q) / a_t = m_x * x_t + m_0
            var_q = abar[t] * self.SIGMA_0**2 + oma_t
            m_x = (1.0 - oma_t / var_q) / a_t
            m_0 = (oma_t * self.MU) / var_q
            lin = c1 * m_x + c2
            const = c1 * m_0
            mean = lin * mean + const
            step_var = (omp * cur_beta / oma_t) if t > 0 else 0.0
            var = (lin**2) * var + step_var
        return mean, math.sqrt(var)

    @pytest.mark.parametrize("stepper_kind", ["ddpm", "ddim"])
    def test_stochastic_steppers_match_exact_gaussian_law_and_reject_defects(
        self, stepper_kind: str
    ) -> None:
        mean, std = self._exact_discrete_chain_law()
        target_cdf = stats.norm(mean, std).cdf
        bound = dkw_bound(self.PATHS)

        good_draws = self._run_discrete_gaussian_chains(stepper_kind)
        assert sup_distance(good_draws, target_cdf) < bound

        # Planted defect 1: wrong noise scale must exceed the DKW bound.
        bad_scale = self._run_discrete_gaussian_chains(stepper_kind, temperature=1.5)
        assert sup_distance(bad_scale, target_cdf) > bound

        # Planted defect 2: reusing one key across steps must exceed the DKW bound.
        bad_key = self._run_discrete_gaussian_chains(stepper_kind, reuse_key=True)
        assert sup_distance(bad_key, target_cdf) > bound


# --------------------------------------------------------------------------------------
# 4. Pitfalls: final step, spacing, zero-SNR, projection, scaling, CFG, batch invariance
# --------------------------------------------------------------------------------------


class TestDiffusionSamplingPitfalls:
    """Pin every sampling pitfall catalogued in issue #71."""

    def test_no_noise_on_final_step_for_all_stochastic_steppers(self) -> None:
        schedule = _linear_schedule(20)
        x = jax.random.normal(jax.random.key(201), (2, 5), dtype=jnp.float32)
        pred = jax.random.normal(jax.random.key(202), (2, 5), dtype=jnp.float32)
        k1, k2 = jax.random.key(203), jax.random.key(204)

        for stepper in (
            DDPMStep(noise_schedule=schedule, variance_type="fixed_small"),
            DDPMStep(noise_schedule=schedule, variance_type="fixed_large"),
            DDIMStep(noise_schedule=schedule, eta=1.0),
        ):
            i1, n1 = _make_step_pair(0, -1, k1)
            i2, n2 = _make_step_pair(0, -1, k2)
            out1 = stepper.finalize(pred, DiffusionStep(xt=x, step_info=i1), n1).xt
            out2 = stepper.finalize(pred, DiffusionStep(xt=x, step_info=i2), n2).xt
            assert bool(jnp.array_equal(out1, out2))

        for sigma_stepper in (
            EulerAncestralStep(eta=1.0, prediction_type="x0"),
            EDMEulerStep(s_churn=2.0, prediction_type="x0"),
        ):
            s1 = StepInfo(
                step=jnp.int32(0), time=jnp.float32(0.5), next_time=jnp.float32(0.0), key=k1
            )
            s2 = StepInfo(
                step=jnp.int32(0), time=jnp.float32(0.5), next_time=jnp.float32(0.0), key=k2
            )
            n = StepInfo(
                step=jnp.int32(1), time=jnp.float32(0.0), next_time=jnp.float32(0.0), key=k1
            )
            out1 = sigma_stepper.finalize(pred, DiffusionStep(xt=x, step_info=s1), n).xt
            out2 = sigma_stepper.finalize(pred, DiffusionStep(xt=x, step_info=s2), n).xt
            assert bool(jnp.array_equal(out1, out2))
            # Final denoise at next_sigma=0 returns pred (x0) exactly.
            assert bool(jnp.array_equal(out1, pred))

    def test_timestep_spacing_and_steps_offset_match_lin_2024_table_2(self) -> None:
        # Lin et al. (WACV 2024) Table 2, T=1000, N=10:
        assert discrete_timesteps(1000, 10, spacing="leading").tolist() == [
            900,
            800,
            700,
            600,
            500,
            400,
            300,
            200,
            100,
            0,
        ]
        assert discrete_timesteps(1000, 10, spacing="leading", steps_offset=1).tolist() == [
            901,
            801,
            701,
            601,
            501,
            401,
            301,
            201,
            101,
            1,
        ]
        assert discrete_timesteps(1000, 10, spacing="linspace").tolist() == [
            999,
            888,
            777,
            666,
            555,
            444,
            333,
            222,
            111,
            0,
        ]
        assert discrete_timesteps(1000, 10, spacing="trailing").tolist() == [
            999,
            899,
            799,
            699,
            599,
            499,
            399,
            299,
            199,
            99,
        ]
        quad = discrete_timesteps(1000, 10, spacing="quadratic")
        assert quad.shape == (10,)
        assert bool(jnp.all(quad[:-1] >= quad[1:]))
        assert int(quad[-1]) == 0

    def test_zero_terminal_snr_schedule_and_v_prediction_sampling(self) -> None:
        with np.errstate(all="raise"):
            schedule = _linear_schedule(100, rescale_betas_zero_snr=True)
        assert float(schedule.alphas_cumprod[-1]) == 0.0
        assert float(schedule.betas[-1]) == 1.0
        assert float(schedule.sqrt_alphas_cumprod[-1]) == 0.0
        assert float(schedule.sqrt_one_minus_alphas_cumprod[-1]) == 1.0
        assert bool(jnp.all(jnp.isfinite(schedule.sqrt_alphas_cumprod)))
        assert bool(jnp.all(jnp.isfinite(schedule.sqrt_one_minus_alphas_cumprod)))

        # Exact analytic zero-SNR recovery: for fixed clean signal x0_target and pure
        # initial noise eps0 at t = T - 1 (where sqrt_abar = 0, sqrt_1mabar = 1),
        # v*(xt, t) = sqrt_abar_t * eps0 - sqrt_1mabar_t * x0_target recovers exact x0_target
        # under both DDIM (eta=0) and DPM-Solver++ 2M.
        x0_target = jax.random.normal(jax.random.key(210), (2, 5), dtype=jnp.float32)
        eps0 = jax.random.normal(jax.random.key(211), (2, 5), dtype=jnp.float32)

        def exact_v(xt: jax.Array, t: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del conditioning
            t_idx = jnp.asarray(t, dtype=jnp.int32)
            a = schedule.sqrt_alphas_cumprod[t_idx].astype(xt.dtype)[:, None]
            s = schedule.sqrt_one_minus_alphas_cumprod[t_idx].astype(xt.dtype)[:, None]
            return a * eps0.astype(xt.dtype) - s * x0_target.astype(xt.dtype)

        ts = DiscreteTimeSchedule(num_train_timesteps=100, spacing="trailing")
        sample_key = jax.random.key(212)
        for stepper in (
            DDIMStep(noise_schedule=schedule, eta=0.0, prediction_type="v"),
            DPMSolver2MStep(noise_schedule=schedule, prediction_type="v"),
        ):
            sampler = DiffusionSampler(time_schedule=ts, stepper=stepper, num_steps=10)
            final_step, _ = sampler(exact_v, eps0, key=sample_key)
            with jax.enable_x64(True):
                kappa = max(
                    float(
                        mixed_condition_number(
                            lambda x, smp=sampler: smp(exact_v, x, key=sample_key)[0].xt,
                            eps0.astype(jnp.float64),
                        )
                    ),
                    1.0,
                )
            assert_forward_error(
                final_step.xt,
                x0_target,
                condition=kappa,
                what=f"zero-SNR analytic recovery ({type(stepper).__name__})",
            )

        # Sigma-space VP-v exact recovery from high sigma (sigma_max = 80) to sigma = 0.
        def exact_sigma_v(
            xt: jax.Array, sigma: jax.Array, *, conditioning: Any = None
        ) -> jax.Array:
            del conditioning
            s = jnp.asarray(sigma, dtype=xt.dtype)[:, None]
            one = jnp.ones((), dtype=xt.dtype)
            # Invert x0 = xt / (1 + s^2) - (s / sqrt(1 + s^2)) * v -> v = (xt / sqrt(1+s^2) - sqrt(1+s^2)*x0) / s
            inv_r = jax.lax.rsqrt(one + s * s)
            return (xt * inv_r - x0_target.astype(xt.dtype) / inv_r) / s

        sigma_ts = KarrasTimeSchedule(sigma_min=0.002, sigma_max=80.0, rho=7.0)
        x_sigma_init = x0_target + jnp.float32(80.0) * eps0
        for sigma_stepper in (
            EDMEulerStep(s_churn=0.0, prediction_type="v"),
            DPMSolver2MStep(noise_schedule=None, prediction_type="v"),
        ):
            sigma_sampler = DiffusionSampler(
                time_schedule=sigma_ts, stepper=sigma_stepper, num_steps=8
            )
            out_step, _ = sigma_sampler(exact_sigma_v, x_sigma_init, key=sample_key)
            with jax.enable_x64(True):
                sigma_kappa = max(
                    float(
                        mixed_condition_number(
                            lambda x, smp=sigma_sampler: (
                                smp(exact_sigma_v, x, key=sample_key)[0].xt
                            ),
                            x_sigma_init.astype(jnp.float64),
                        )
                    ),
                    1.0,
                )
            assert_forward_error(
                out_step.xt,
                x0_target,
                condition=sigma_kappa,
                what=f"sigma VP-v analytic recovery ({type(sigma_stepper).__name__})",
            )

    def test_x0_projection_clips_and_rederives_epsilon(self) -> None:
        schedule = _linear_schedule(20)
        x_t = jnp.full((2, 4), 2.0, dtype=jnp.float32)
        t = jnp.full((2,), 5, dtype=jnp.int32)
        pred_x0_clipped, pred_eps = convert_discrete_prediction(
            jnp.full((2, 4), 10.0, dtype=jnp.float32),
            x_t,
            t,
            schedule,
            prediction_type="x0",
            x0_projection=StaticThresholdConfig(min_value=-1.0, max_value=1.0),
        )
        assert float(jnp.max(jnp.abs(pred_x0_clipped))) <= 1.0
        reconstructed = schedule.q_sample(pred_x0_clipped, t, pred_eps)
        assert_forward_error(
            reconstructed,
            np.asarray(x_t, dtype=np.float64),
            condition=2.0,
            what="projected x0 + rederived eps consistency",
        )

        # DynamicThresholdConfig also bounds x0 cleanly inside DiffusionSampler.
        sampler = DiffusionSampler(
            time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="trailing"),
            stepper=DDIMStep(
                noise_schedule=schedule,
                eta=0.0,
                prediction_type="x0",
                x0_projection=DynamicThresholdConfig(percentile=95.0),
            ),
            num_steps=4,
        )
        final_step, _ = sampler(
            lambda xt, t, *, conditioning=None: jnp.full_like(xt, 12.0),
            x_t,
            key=jax.random.key(220),
        )
        assert float(jnp.max(jnp.abs(final_step.xt))) <= 1.0 + 1e-6

    def test_scale_sigma_model_input_matches_diffusers_and_edm_formulas(self) -> None:
        x = jnp.array([[2.0, -4.0, 1.0]], dtype=jnp.float32)
        sigma = jnp.array([3.0], dtype=jnp.float32)
        scaled_unit = scale_sigma_model_input(x, sigma)
        scaled_edm = scale_sigma_model_input(x, sigma, sigma_data=0.5)
        assert_forward_error(
            scaled_unit,
            np.asarray(x, dtype=np.float64) / math.sqrt(3.0**2 + 1.0),
            condition=1.0,
            what="scale_sigma_model_input (unit)",
        )
        assert_forward_error(
            scaled_edm,
            np.asarray(x, dtype=np.float64) / math.sqrt(3.0**2 + 0.5**2),
            condition=1.0,
            what="scale_sigma_model_input (sigma_data=0.5)",
        )
        # Wrapper delegates scaling outside the stepper.
        wrapped = make_scaled_sigma_inference_fn(
            lambda xt_in, sig, *, conditioning=None: xt_in,
            sigma_data=0.5,
        )
        assert bool(jnp.array_equal(wrapped(x, sigma), scaled_edm))

    def test_cfg_weight_convention_and_limited_interval_guidance(self) -> None:
        def base_fn(xt: jax.Array, time: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del time
            return xt + 2.0 * conditioning

        xt = jnp.ones((2, 3), dtype=jnp.float32)
        cond = jnp.full((2, 3), 1.5, dtype=jnp.float32)
        uncond = jnp.zeros((2, 3), dtype=jnp.float32)
        t_in = jnp.array([5.0, 5.0], dtype=jnp.float32)
        t_out = jnp.array([15.0, 15.0], dtype=jnp.float32)

        for scale, expected_val in [(0.0, 1.0), (1.0, 4.0), (2.5, 1.0 + 2.5 * 3.0)]:
            guided = make_cfg_inference_fn(
                base_fn, ClassifierFreeGuidance(unconditional_conditioning=uncond, scale=scale)
            )
            out = guided(xt, t_in, conditioning=cond)
            assert_forward_error(
                out,
                np.full((2, 3), expected_val, dtype=np.float64),
                condition=1.0,
                what=f"CFG scale={scale}",
            )

        # Limited-interval guidance applies CFG inside [2.0, 10.0] and pure conditional outside.
        gated = make_cfg_inference_fn(
            base_fn,
            ClassifierFreeGuidance(unconditional_conditioning=uncond, scale=3.0),
            limited_interval=(2.0, 10.0),
        )
        assert_forward_error(
            gated(xt, t_in, conditioning=cond),
            np.full((2, 3), 1.0 + 3.0 * 3.0, dtype=np.float64),
            condition=1.0,
            what="limited-interval CFG inside window",
        )
        assert_forward_error(
            gated(xt, t_out, conditioning=cond),
            np.full((2, 3), 4.0, dtype=np.float64),
            condition=1.0,
            what="limited-interval CFG outside window",
        )

    @pytest.mark.parametrize("stepper_kind", ["ddpm", "ddim_stoch", "euler_ancestral"])
    def test_batch_size_independent_reproducibility_on_odd_feature_shape(
        self, stepper_kind: str
    ) -> None:
        """Sample 0 at batch size 1 is bitwise identical to sample 0 at batch size 4."""
        schedule = _linear_schedule(20)
        key = jax.random.key(301)
        init_key = jax.random.key(302)
        # Odd trailing dimension (5,) catches Threefry flat-stream batch coupling.
        x1 = sample_batch_normal(init_key, (1, 5), jnp.float32)
        x4 = sample_batch_normal(init_key, (4, 5), jnp.float32)
        assert bool(jnp.array_equal(x1[0], x4[0]))

        def model_fn(xt: jax.Array, time: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del conditioning
            return 0.1 * xt + 0.01 * time.astype(xt.dtype)[:, None]

        if stepper_kind == "ddpm":
            sampler = DiffusionSampler(
                time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="leading"),
                stepper=DDPMStep(noise_schedule=schedule),
                num_steps=6,
            )
        elif stepper_kind == "ddim_stoch":
            sampler = DiffusionSampler(
                time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="linspace"),
                stepper=DDIMStep(noise_schedule=schedule, eta=0.7),
                num_steps=6,
            )
        else:
            sampler = DiffusionSampler(
                time_schedule=KarrasTimeSchedule(sigma_min=0.05, sigma_max=5.0),
                stepper=EulerAncestralStep(eta=1.0),
                num_steps=6,
            )

        out1, _ = sampler(model_fn, x1, key=key)
        out4, _ = sampler(model_fn, x4, key=key)
        assert bool(jnp.array_equal(out1.xt[0], out4.xt[0]))

    @pytest.mark.parametrize(
        "sampler_name",
        ["ddpm", "ddim", "dpmpp_2m", "euler", "heun", "euler_ancestral", "flow_euler"],
    )
    def test_build_diffusion_sampler_wires_diffusion_inference_config(
        self, sampler_name: str
    ) -> None:
        schedule = _linear_schedule(20)
        cfg = DiffusionInferenceConfig(
            name="infer_test",
            checkpoint_path="/tmp/ckpt",
            sampler=sampler_name,
            timesteps=4,
            temperature=0.8,
            save_intermediate_steps=True,
        )
        sampler = build_diffusion_sampler(
            cfg, schedule, eta=1.0 if sampler_name == "euler_ancestral" else 0.0
        )
        expected_steps = 7 if sampler_name == "heun" else 4
        assert sampler.num_steps == expected_steps
        assert sampler.store_trajectory is True
        x_init = jax.random.normal(jax.random.key(350), (2, 4), dtype=jnp.float32)
        final_step, traj = sampler(
            lambda xt, t, *, conditioning=None: jnp.zeros_like(xt),
            x_init,
            key=jax.random.key(351),
        )
        assert final_step.xt.shape == (2, 4)
        assert traj is not None
        assert traj.xt.shape == (expected_steps + 1, 2, 4)
        assert bool(jnp.all(jnp.isfinite(final_step.xt)))

    def test_early_stopping_and_update_conditioning_hook(self) -> None:
        schedule = _linear_schedule(20)
        x_init = jnp.array([[0.01, 0.01], [5.0, 5.0]], dtype=jnp.float32)

        def early_stop(
            step_idx: jax.Array, new_step: DiffusionStep, prev_step: DiffusionStep
        ) -> jax.Array:
            del step_idx, prev_step
            return jnp.max(jnp.abs(new_step.xt), axis=-1) < 0.05

        def cond_hook(cond: jax.Array, step: DiffusionStep) -> jax.Array:
            return cond + 0.01 * step.step_info.step.astype(cond.dtype)

        es_sampler = DiffusionSamplerWithEarlyStopping(
            time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="leading"),
            stepper=DDIMStep(noise_schedule=schedule, eta=0.0, prediction_type="x0"),
            num_steps=8,
            early_stopping_fn=early_stop,
            update_conditioning_fn=cond_hook,
        )
        final_step = jax.jit(
            lambda x, c, k: es_sampler(
                lambda xt, t, *, conditioning=None: 0.5 * xt + 0.0 * conditioning,
                x,
                key=k,
                conditioning=c,
            )
        )(x_init, jnp.ones_like(x_init), jax.random.key(360))
        assert final_step.xt.shape == (2, 2)
        assert bool(jnp.all(jnp.isfinite(final_step.xt)))
        # Row 0 froze immediately after step 0; row 1 kept contracting toward 0.
        assert float(jnp.max(jnp.abs(final_step.xt[0]))) < 0.05


# --------------------------------------------------------------------------------------
# 5. Transforms (jit, vmap, grad), single lax.scan, compile cache, key contract
# --------------------------------------------------------------------------------------


class TestDiffusionSamplerTransformsAndContracts:
    """Verify JAX transforms, single-scan jaxpr, compile caching, and require_key."""

    @pytest.mark.parametrize("stepper_kind", ["ddpm", "ddim", "dpmpp_2m", "heun", "flow"])
    def test_jit_vmap_grad_under_strict_promotion_and_debug_nans(self, stepper_kind: str) -> None:
        schedule = _linear_schedule(20)

        def make_sampler(num_steps: int = 5) -> DiffusionSampler:
            if stepper_kind == "ddpm":
                return DiffusionSampler(
                    time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="leading"),
                    stepper=DDPMStep(noise_schedule=schedule),
                    num_steps=num_steps,
                )
            if stepper_kind == "ddim":
                return DiffusionSampler(
                    time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="linspace"),
                    stepper=DDIMStep(noise_schedule=schedule, eta=0.5),
                    num_steps=num_steps,
                )
            if stepper_kind == "dpmpp_2m":
                return DiffusionSampler(
                    time_schedule=DiscreteTimeSchedule(num_train_timesteps=20, spacing="trailing"),
                    stepper=DPMSolver2MStep(noise_schedule=schedule),
                    num_steps=num_steps,
                )
            if stepper_kind == "heun":
                return DiffusionSampler(
                    time_schedule=KarrasTimeSchedule(sigma_min=0.05, sigma_max=4.0, num_substeps=2),
                    stepper=EDMHeunStep(),
                    num_steps=2 * num_steps - 1,
                )
            return DiffusionSampler(
                time_schedule=ContinuousTimeSchedule(t_start=1.0, t_end=0.0),
                stepper=FlowEulerStep(),
                num_steps=num_steps,
            )

        sampler = make_sampler(5)
        x_init = jax.random.normal(jax.random.key(401), (2, 4), dtype=jnp.float32)
        key = jax.random.key(402)

        def run(scale: jax.Array, k: jax.Array) -> jax.Array:
            final_step, _ = sampler(
                lambda xt, t, *, conditioning=None: scale * xt,
                x_init,
                key=k,
            )
            return final_step.xt

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            eager = run(jnp.float32(0.2), key)
            jitted = jax.jit(run)(jnp.float32(0.2), key)
            assert_forward_error(
                jitted,
                np.asarray(eager, dtype=np.float64),
                condition=10.0,
                what=f"{stepper_kind} eager vs jit",
            )

            keys = jax.random.split(key, 3)
            vmapped = jax.vmap(lambda k: run(jnp.float32(0.2), k))(keys)
            assert vmapped.shape == (3, 2, 4)

            grad_scale = jax.grad(lambda s: jnp.sum(run(s, key) ** 2))(jnp.float32(0.2))
            assert bool(jnp.isfinite(grad_scale))

    def test_single_lax_scan_jaxpr_zero_per_step_python_work_and_single_compile(self) -> None:
        schedule = _linear_schedule(30)
        x_init = jnp.ones((2, 4), dtype=jnp.float32)

        def build_run(n_steps: int) -> Any:
            sampler = DiffusionSampler(
                time_schedule=DiscreteTimeSchedule(num_train_timesteps=30, spacing="leading"),
                stepper=DDIMStep(noise_schedule=schedule, eta=0.5),
                num_steps=n_steps,
            )
            return lambda k: (
                sampler(
                    lambda xt, t, *, conditioning=None: 0.1 * xt,
                    x_init,
                    key=k,
                )[0].xt
            )

        # 1. Jaxpr contains a scan primitive (not an unrolled Python loop).
        jaxpr = jax.make_jaxpr(build_run(10))(jax.random.key(0))
        scan_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "scan"]
        assert len(scan_eqns) == 1

        # 2. Longer runs add zero Python dispatch work per step.
        def count(n_steps: int) -> dict[str, int]:
            fn = jax.jit(build_run(n_steps))
            with counted_calls(by_package("artifex"), weights=JAX_CALL_WEIGHTS) as counts:
                jax.block_until_ready(fn(jax.random.key(0)))
            return {name: counts[name] for name in ("jit_dispatch", "artifex")}

        count(4)
        count(12)
        assert per_iteration(count, short=4, long=12) == {}

        # 3. Repeated calls at fixed shapes compile zero times after warmup.
        compiled = jax.jit(build_run(8))
        jax.block_until_ready(compiled(jax.random.key(0)))
        with expect_compiles(0):
            jax.block_until_ready(compiled(jax.random.key(1)))

    @pytest.mark.parametrize(
        "bad_key",
        [nnx.Rngs(0), None, 3, jnp.zeros(2), jax.random.split(jax.random.key(0), 2)],
    )
    def test_invalid_keys_rejected_via_require_key(self, bad_key: Any) -> None:
        schedule = _linear_schedule(10)
        sampler = DiffusionSampler(
            time_schedule=DiscreteTimeSchedule(num_train_timesteps=10),
            stepper=DDIMStep(noise_schedule=schedule),
            num_steps=4,
        )
        with pytest.raises(TypeError, match="key must be one JAX key"):
            sampler(
                lambda xt, t, *, conditioning=None: xt,
                jnp.ones((2, 4), dtype=jnp.float32),
                key=bad_key,
            )


class TestNumericalPrecisionAndEdgeContracts:
    """Regression tests for numerical stability and mathematical edge cases (#185 review)."""

    def test_dpmpp_2m_exact_limit_under_zero_terminal_snr(self) -> None:
        """DPM-Solver++ 2M uses the exact alpha_s0 -> 0 limit and degenerates step 2 to 1st order."""
        schedule = _linear_schedule(1000, rescale_betas_zero_snr=True)
        assert float(schedule.alphas_cumprod[-1]) == 0.0
        stepper = DPMSolver2MStep(noise_schedule=schedule, prediction_type="v")

        x_init = jax.random.normal(jax.random.key(501), (2, 4), dtype=jnp.float32)
        v_pred = jax.random.normal(jax.random.key(502), (2, 4), dtype=jnp.float32)
        # Under zero terminal SNR (alpha_999=0, sigma_999=1), x0_hat = -v_pred.
        x0_hat_64 = -np.asarray(v_pred, dtype=np.float64)
        x_init_64 = np.asarray(x_init, dtype=np.float64)

        for t_next in (998, 899, 500):
            cur_info = StepInfo(
                step=jnp.int32(0),
                time=jnp.int32(999),
                next_time=jnp.int32(t_next),
                key=jax.random.key(503),
            )
            nxt_info = StepInfo(
                step=jnp.int32(1),
                time=jnp.int32(t_next),
                next_time=jnp.int32(max(t_next - 1, -1)),
                key=jax.random.key(504),
            )
            step0 = stepper.initialize(x_init, cur_info)
            step1 = stepper.update(v_pred, step0, nxt_info)

            alpha_t = float(schedule.sqrt_alphas_cumprod[t_next])
            sigma_t = float(schedule.sqrt_one_minus_alphas_cumprod[t_next])
            # Exact analytic limit as h -> +inf: x_t = (sigma_t / 1.0) * x_init + alpha_t * x0_hat.
            exact_64 = sigma_t * x_init_64 + alpha_t * x0_hat_64
            kappa = mixed_condition_number(
                lambda x_, v_: jnp.float64(sigma_t) * x_ - jnp.float64(alpha_t) * v_,
                jnp.asarray(x_init_64),
                jnp.asarray(np.asarray(v_pred, dtype=np.float64)),
            )
            assert_forward_error(
                step1.xt,
                exact_64,
                condition=kappa,
                what=f"DPM-Solver++ 2M zero-SNR first step 999->{t_next}",
            )

            # Second step immediately following alpha_s0=0 must degenerate to 1st order
            # (h_prev = +inf => r0 = +inf => d1 = 0).
            if t_next > 10:
                t_next2 = t_next - 10
                v_pred2 = jax.random.normal(jax.random.key(505), (2, 4), dtype=jnp.float32)
                nxt2_info = StepInfo(
                    step=jnp.int32(2),
                    time=jnp.int32(t_next2),
                    next_time=jnp.int32(t_next2 - 10),
                    key=jax.random.key(506),
                )
                step1_with_next = DiffusionStep(
                    xt=step1.xt,
                    step_info=StepInfo(
                        step=jnp.int32(1),
                        time=jnp.int32(t_next),
                        next_time=jnp.int32(t_next2),
                        key=jax.random.key(504),
                    ),
                    aux=step1.aux,
                )
                step2 = stepper.update(v_pred2, step1_with_next, nxt2_info)
                # First-order reference starting fresh from step1.xt without history:
                fresh1 = stepper.initialize(step1.xt, step1_with_next.step_info)
                step2_first_order = stepper.update(v_pred2, fresh1, nxt2_info)
                assert bool(jnp.array_equal(step2.xt, step2_first_order.xt))

        # Gradients through the zero-SNR step must stay finite under debug_nans.
        with jax.debug_nans(True):
            cur_info = StepInfo(
                step=jnp.int32(0),
                time=jnp.int32(999),
                next_time=jnp.int32(500),
                key=jax.random.key(507),
            )
            nxt_info = StepInfo(
                step=jnp.int32(1),
                time=jnp.int32(500),
                next_time=jnp.int32(0),
                key=jax.random.key(508),
            )
            grads = jax.jit(
                jax.grad(
                    lambda x_, v_: jnp.sum(
                        stepper.update(v_, stepper.initialize(x_, cur_info), nxt_info).xt ** 2
                    ),
                    argnums=(0, 1),
                )
            )(x_init, v_pred)
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    def test_vp_v_oracle_matches_across_discrete_and_sigma_paths(self) -> None:
        """One VP v-prediction model gives the same x0 through discrete and sigma conversion."""
        schedule = _linear_schedule(1000)
        x0 = jax.random.normal(jax.random.key(510), (2, 4), dtype=jnp.float32)
        eps = jax.random.normal(jax.random.key(511), (2, 4), dtype=jnp.float32)

        for t_val in (100, 500, 900):
            t_arr = jnp.full((2,), t_val, dtype=jnp.int32)
            a = float(schedule.sqrt_alphas_cumprod[t_val])
            s = float(schedule.sqrt_one_minus_alphas_cumprod[t_val])
            sigma = s / a
            # VP noisy state x_t = a * x0 + s * eps; sigma-space state x_sigma = x_t / a = x0 + sigma * eps.
            xt_vp = schedule.q_sample(x0, t_arr, eps)
            v_target = schedule.predict_v(x0, t_arr, eps)
            x0_discrete, _ = convert_discrete_prediction(
                v_target, xt_vp, t_arr, schedule, prediction_type="v"
            )
            x0_sigma = convert_sigma_prediction(
                v_target,
                xt_vp / jnp.float32(a),
                jnp.full((2,), sigma, dtype=jnp.float32),
                prediction_type="v",
            )
            assert_forward_error(
                x0_sigma,
                np.asarray(x0_discrete, dtype=np.float64),
                condition=10.0,
                what=f"VP-v sigma vs discrete x0 at t={t_val}",
            )

    def test_edm_churn_noise_scale_avoids_small_gamma_cancellation(self) -> None:
        """EDM churn noise scale s * sqrt(gamma * (2 + gamma)) stays accurate down to gamma=1e-6."""
        x = jnp.zeros((2, 4), dtype=jnp.float32)
        unit_noise = jnp.ones((2, 4), dtype=jnp.float32)
        sigma = jnp.float32(10.0)
        for gamma in (1e-2, 1e-4, 1e-6):
            stepper = EDMEulerStep(s_churn=gamma, s_noise=1.0)
            x_hat, _ = stepper._apply_churn(
                x, sigma, jax.random.key(520), jnp.int32(1), noise=unit_noise
            )
            exact_scale = 10.0 * math.sqrt(gamma * (2.0 + gamma))
            assert_forward_error(
                x_hat,
                np.full((2, 4), exact_scale, dtype=np.float64),
                condition=2.0,
                what=f"EDM churn noise scale at gamma={gamma}",
            )

    @pytest.mark.parametrize("schedule_kind", ["linear", "cosine"])
    def test_posterior_std_and_ddim_sigma_avoid_float32_cancellation(
        self, schedule_kind: str
    ) -> None:
        """Componentwise DDPM posterior std and DDIM sigma match float64 within 30 u across all t."""
        schedule = _linear_schedule(1000) if schedule_kind == "linear" else _cosine_schedule(1000)
        ddpm_small = DDPMStep(noise_schedule=schedule, variance_type="fixed_small")
        ddpm_large = DDPMStep(noise_schedule=schedule, variance_type="fixed_large")
        ddim_stoch = DDIMStep(noise_schedule=schedule, eta=1.0)

        # Build float64 exact betas/abar using schedule._compute_betas.
        betas_64 = np.asarray(
            schedule._compute_betas(
                schedule.config.beta_start, schedule.config.beta_end, schedule.num_timesteps
            ),
            dtype=np.float64,
        )
        log_abar_64 = np.cumsum(np.log1p(-betas_64))
        np.exp(log_abar_64)
        oma_64 = -np.expm1(log_abar_64)

        u = float(np.finfo(np.float32).eps) / 2.0
        # Test both unit stride (t -> t-1) and strided (t -> t-5) across t = 1..999.
        for stride in (1, 5):
            ts = np.arange(stride, 1000, 17, dtype=np.int32)
            t_prevs = ts - stride
            x0 = jnp.zeros((len(ts), 1), dtype=jnp.float32)
            pred = jnp.zeros_like(x0)
            unit_noise = jnp.ones_like(x0)
            cur = StepInfo(
                step=jnp.int32(0),
                time=jnp.asarray(ts),
                next_time=jnp.asarray(t_prevs),
                key=jax.random.key(530),
            )
            nxt = StepInfo(
                step=jnp.int32(1),
                time=jnp.asarray(t_prevs),
                next_time=jnp.asarray(np.maximum(t_prevs - stride, -1)),
                key=jax.random.key(531),
            )
            std_small = np.asarray(
                ddpm_small._step(
                    pred,
                    DiffusionStep(xt=x0, step_info=cur),
                    nxt,
                    stochastic=True,
                    noise=unit_noise,
                ).xt[:, 0],
                dtype=np.float64,
            )
            std_large = np.asarray(
                ddpm_large._step(
                    pred,
                    DiffusionStep(xt=x0, step_info=cur),
                    nxt,
                    stochastic=True,
                    noise=unit_noise,
                ).xt[:, 0],
                dtype=np.float64,
            )
            std_ddim = np.asarray(
                ddim_stoch._step(
                    pred,
                    DiffusionStep(xt=x0, step_info=cur),
                    nxt,
                    stochastic=True,
                    noise=unit_noise,
                ).xt[:, 0],
                dtype=np.float64,
            )
            cur_beta_64 = -np.expm1(log_abar_64[ts] - log_abar_64[t_prevs])
            ref_small = np.sqrt(np.maximum(oma_64[t_prevs] * cur_beta_64 / oma_64[ts], 1e-20))
            ref_large = np.sqrt(np.maximum(cur_beta_64, 1e-20))
            assert np.max(np.abs(std_small - ref_small) / ref_small) <= 30.0 * u
            assert np.max(np.abs(std_large - ref_large) / ref_large) <= 30.0 * u
            assert np.max(np.abs(std_ddim - ref_small) / ref_small) <= 30.0 * u

    def test_zero_snr_with_epsilon_prediction_and_zero_eta_euler_ancestral_rejected(self) -> None:
        """Invalid combinations raise ValueError at construction rather than silently diverging."""
        zsnr = _linear_schedule(20, rescale_betas_zero_snr=True)
        with pytest.raises(ValueError, match="zero"):
            DDPMStep(noise_schedule=zsnr, prediction_type="epsilon")
        with pytest.raises(ValueError, match="zero"):
            DDIMStep(noise_schedule=zsnr, prediction_type="epsilon")
        with pytest.raises(ValueError, match="zero"):
            DPMSolver2MStep(noise_schedule=zsnr, prediction_type="epsilon")

        cfg = DiffusionInferenceConfig(
            name="ea_bad_eta",
            checkpoint_path="/tmp/ckpt",
            sampler="euler_ancestral",
            timesteps=4,
        )
        with pytest.raises(ValueError, match="eta"):
            build_diffusion_sampler(cfg, eta=0.0)

    def test_edm_churn_applies_on_final_step_inside_window(self) -> None:
        """Per k-diffusion sample_euler / EDM Algorithm 2, churn applies on the final step too."""
        # Single step sigma=2.0 -> 0.0 inside [s_tmin=0, s_tmax=inf] with s_churn=5.0:
        # churn perturbs x before evaluating denoiser; an identity-preserving denoiser x -> 0.5*x
        # sees churned x_hat != x and returns 0.5 * x_hat != 0.5 * x.
        x_init = jnp.ones((2, 4), dtype=jnp.float32)
        stepper = EDMEulerStep(s_churn=5.0, s_tmin=0.0, s_tmax=math.inf, prediction_type="x0")
        sampler = DiffusionSampler(
            time_schedule=KarrasTimeSchedule(sigma_min=2.0, sigma_max=4.0),
            stepper=stepper,
            num_steps=1,
        )
        out1, _ = sampler(
            lambda xt, s, *, conditioning=None: 0.5 * xt, x_init, key=jax.random.key(540)
        )
        out2, _ = sampler(
            lambda xt, s, *, conditioning=None: 0.5 * xt, x_init, key=jax.random.key(541)
        )
        # Different keys must yield different pre-eval churned inputs on the final step.
        assert not bool(jnp.array_equal(out1.xt, out2.xt))

    @pytest.mark.parametrize(
        "stepper_kind",
        [
            "ddpm",
            "ddim",
            "edm_euler_churn",
            "edm_heun",
            "edm_heun_churn",
            "euler_ancestral",
            "dpmpp_2m_discrete",
            "dpmpp_2m_sigma",
            "flow_euler",
            "ve_sde",
        ],
    )
    def test_caller_owned_protocol_loop_matches_sampler_bitwise_for_every_stepper(
        self, stepper_kind: str
    ) -> None:
        """A plain initialize/update/finalize loop equals DiffusionSampler bitwise for every stepper."""
        schedule = _linear_schedule(20)
        x_init = jax.random.normal(jax.random.key(601), (2, 4), dtype=jnp.float32)
        key = jax.random.key(602)

        def model_fn(xt: jax.Array, t: jax.Array, *, conditioning: Any = None) -> jax.Array:
            del conditioning
            return 0.15 * xt + 0.02 * t.astype(xt.dtype)[:, None]

        if stepper_kind == "ddpm":
            time_sched: Any = DiscreteTimeSchedule(num_train_timesteps=20, spacing="leading")
            stepper: Any = DDPMStep(noise_schedule=schedule)
            num_steps = 5
        elif stepper_kind == "ddim":
            time_sched = DiscreteTimeSchedule(num_train_timesteps=20, spacing="linspace")
            stepper = DDIMStep(noise_schedule=schedule, eta=0.5)
            num_steps = 5
        elif stepper_kind == "edm_euler_churn":
            time_sched = KarrasTimeSchedule(sigma_min=0.05, sigma_max=4.0)
            stepper = EDMEulerStep(s_churn=2.0, prediction_type="x0")
            num_steps = 5
        elif stepper_kind == "edm_heun":
            time_sched = KarrasTimeSchedule(sigma_min=0.05, sigma_max=4.0, num_substeps=2)
            stepper = EDMHeunStep(s_churn=0.0, prediction_type="x0")
            num_steps = 9  # 5 sigma levels -> 2*5 - 1 = 9 protocol steps
        elif stepper_kind == "edm_heun_churn":
            time_sched = KarrasTimeSchedule(sigma_min=0.05, sigma_max=4.0, num_substeps=2)
            stepper = EDMHeunStep(s_churn=2.0, prediction_type="x0")
            num_steps = 9
        elif stepper_kind == "euler_ancestral":
            time_sched = KarrasTimeSchedule(sigma_min=0.05, sigma_max=4.0)
            stepper = EulerAncestralStep(eta=1.0, prediction_type="x0")
            num_steps = 5
        elif stepper_kind == "dpmpp_2m_discrete":
            time_sched = DiscreteTimeSchedule(num_train_timesteps=20, spacing="trailing")
            stepper = DPMSolver2MStep(noise_schedule=schedule)
            num_steps = 5
        elif stepper_kind == "dpmpp_2m_sigma":
            time_sched = KarrasTimeSchedule(sigma_min=0.05, sigma_max=4.0)
            stepper = DPMSolver2MStep(noise_schedule=None, prediction_type="x0")
            num_steps = 5
        elif stepper_kind == "flow_euler":
            time_sched = ContinuousTimeSchedule(t_start=1.0, t_end=0.0)
            stepper = FlowEulerStep()
            num_steps = 5
        else:
            time_sched = ContinuousTimeSchedule(t_start=1.0, t_end=0.0)
            stepper = VESDEStep(sigma_min=0.01, sigma_max=10.0, stochastic_last_step=True)
            num_steps = 5

        sampler = DiffusionSampler(
            time_schedule=time_sched,
            stepper=stepper,
            num_steps=num_steps,
        )
        sampler_final, _ = sampler(model_fn, x_init, key=key)

        # 1. Caller-owned lax.scan loop over initialize/update/finalize matches bitwise.
        all_infos = time_sched.all_step_infos(key, num_steps, x_init)
        first_info = jax.tree.map(lambda leaf: leaf[0], all_infos)
        next_infos = jax.tree.map(lambda leaf: leaf[1:], all_infos)
        terminal_info = StepInfo(
            step=jnp.asarray(num_steps, dtype=jnp.int32),
            time=all_infos.next_time[-1],
            next_time=all_infos.next_time[-1],
            key=all_infos.key[-1] if all_infos.key is not None else None,
            total_steps=all_infos.total_steps[-1] if all_infos.total_steps is not None else None,
        )
        scan_init = stepper.initialize(x_init, first_info)

        def _scan_step(carry: DiffusionStep, next_info: StepInfo) -> tuple[DiffusionStep, None]:
            t_cur = carry.step_info.time
            t_b = jnp.full((x_init.shape[0],), t_cur, dtype=t_cur.dtype)
            pred = model_fn(carry.xt, t_b)
            return stepper.update(pred, carry, next_info), None

        before_last, _ = jax.lax.scan(_scan_step, scan_init, next_infos)
        t_last = jnp.full(
            (x_init.shape[0],), before_last.step_info.time, dtype=before_last.step_info.time.dtype
        )
        scan_final = stepper.finalize(model_fn(before_last.xt, t_last), before_last, terminal_info)
        assert bool(jnp.array_equal(scan_final.xt, sampler_final.xt))

        # 2. Plain eager Python loop agrees within float32 FMA-fusion rounding (no silent Euler).
        step = stepper.initialize(x_init, first_info)
        for idx in range(num_steps - 1):
            t_cur = step.step_info.time
            t_b = jnp.full((x_init.shape[0],), t_cur, dtype=t_cur.dtype)
            pred = model_fn(step.xt, t_b)
            next_info = jax.tree.map(lambda leaf: leaf[idx + 1], all_infos)
            step = stepper.update(pred, step, next_info)
        t_eager_last = jnp.full(
            (x_init.shape[0],), step.step_info.time, dtype=step.step_info.time.dtype
        )
        eager_final = stepper.finalize(model_fn(step.xt, t_eager_last), step, terminal_info)
        assert_forward_error(
            eager_final.xt,
            np.asarray(sampler_final.xt, dtype=np.float64),
            condition=20.0,
            what=f"{stepper_kind} eager protocol loop vs DiffusionSampler",
        )

    def test_stochastic_transitions_raise_value_error_when_step_key_is_none(self) -> None:
        """Every stochastic stepper transition rejects StepInfo(key=None) with ValueError."""
        schedule = _linear_schedule(20)
        x = jax.random.normal(jax.random.key(775), (2, 4), dtype=jnp.float32)
        pred = jax.random.normal(jax.random.key(776), (2, 4), dtype=jnp.float32)
        assert float(jnp.min(jnp.abs(pred))) > 0.0

        disc_info = StepInfo(step=jnp.int32(0), time=jnp.int32(5), next_time=jnp.int32(2), key=None)
        disc_next = StepInfo(
            step=jnp.int32(1), time=jnp.int32(2), next_time=jnp.int32(-1), key=None
        )
        disc_step = DiffusionStep(xt=x, step_info=disc_info)

        # DDPM update requires key.
        with pytest.raises(ValueError, match="DDPMStep"):
            DDPMStep(noise_schedule=schedule).update(pred, disc_step, disc_next)

        # DDIM update requires key when eta > 0; when eta == 0, key=None equals the closed-form
        # deterministic DDIM formula built in float64 from the linear beta definition and
        # matches the same step with a real key bitwise.
        with pytest.raises(ValueError, match="DDIMStep"):
            DDIMStep(noise_schedule=schedule, eta=0.5).update(pred, disc_step, disc_next)
        real_key = jax.random.key(777)
        disc_info_keyed = StepInfo(
            step=jnp.int32(0), time=jnp.int32(5), next_time=jnp.int32(2), key=real_key
        )
        disc_step_keyed = DiffusionStep(xt=x, step_info=disc_info_keyed)
        ddim_det = DDIMStep(noise_schedule=schedule, eta=0.0)
        det_ddim = ddim_det.update(pred, disc_step, disc_next)
        det_ddim_keyed = ddim_det.update(pred, disc_step_keyed, disc_next)
        assert bool(jnp.array_equal(det_ddim.xt, det_ddim_keyed.xt))

        betas_64 = np.linspace(1e-4, 2e-2, 20, dtype=np.float64)
        abar_64 = np.cumprod(1.0 - betas_64)
        at, ap = float(abar_64[5]), float(abar_64[2])
        with jax.enable_x64(True):

            def _ddim_det_ref(x_in: jax.Array, e_in: jax.Array) -> jax.Array:
                x0 = (x_in - math.sqrt(1.0 - at) * e_in) / math.sqrt(at)
                return math.sqrt(ap) * x0 + math.sqrt(1.0 - ap) * e_in

            args_64 = (x.astype(jnp.float64), pred.astype(jnp.float64))
            expected_ddim = _ddim_det_ref(*args_64)
            kappa = mixed_condition_number(_ddim_det_ref, *args_64)

        assert_forward_error(
            det_ddim.xt,
            expected_ddim,
            condition=kappa,
            what="DDIMStep(eta=0.0, key=None) vs closed-form deterministic DDIM update",
        )

        # EDM Euler and Heun require key when s_churn > 0; when s_churn == 0, key=None matches
        # the same step with a real key bitwise.
        sigma_info = StepInfo(
            step=jnp.int32(0),
            time=jnp.float32(2.0),
            next_time=jnp.float32(1.0),
            key=None,
            total_steps=jnp.int32(5),
        )
        sigma_info_keyed = StepInfo(
            step=jnp.int32(0),
            time=jnp.float32(2.0),
            next_time=jnp.float32(1.0),
            key=real_key,
            total_steps=jnp.int32(5),
        )
        sigma_next = StepInfo(
            step=jnp.int32(1),
            time=jnp.float32(1.0),
            next_time=jnp.float32(0.0),
            key=None,
            total_steps=jnp.int32(5),
        )
        sigma_step = DiffusionStep(xt=x, step_info=sigma_info)
        with pytest.raises(ValueError, match="EDMEulerStep"):
            EDMEulerStep(s_churn=2.0, prediction_type="x0").initialize(x, sigma_info)
        with pytest.raises(ValueError, match="EDMHeunStep"):
            EDMHeunStep(s_churn=2.0, prediction_type="x0").initialize(x, sigma_info)
        edm_det = EDMEulerStep(s_churn=0.0, prediction_type="x0")
        det_edm = edm_det.initialize(x, sigma_info)
        det_edm_keyed = edm_det.initialize(x, sigma_info_keyed)
        assert bool(jnp.array_equal(det_edm.xt, det_edm_keyed.xt))
        det_edm_step = edm_det.update(pred, det_edm, sigma_next)
        det_edm_step_keyed = edm_det.update(pred, det_edm_keyed, sigma_next)
        assert bool(jnp.array_equal(det_edm_step.xt, det_edm_step_keyed.xt))

        # Euler ancestral update requires key.
        with pytest.raises(ValueError, match="EulerAncestralStep"):
            EulerAncestralStep(eta=1.0, prediction_type="x0").update(pred, sigma_step, sigma_next)

        # VE-SDE update (and stochastic_last_step=True finalize) require key.
        cont_info = StepInfo(
            step=jnp.int32(0), time=jnp.float32(1.0), next_time=jnp.float32(0.5), key=None
        )
        cont_next = StepInfo(
            step=jnp.int32(1), time=jnp.float32(0.5), next_time=jnp.float32(0.0), key=None
        )
        cont_step = DiffusionStep(xt=x, step_info=cont_info)
        with pytest.raises(ValueError, match="VESDEStep"):
            VESDEStep(sigma_min=0.01, sigma_max=10.0).update(pred, cont_step, cont_next)
        with pytest.raises(ValueError, match="VESDEStep"):
            VESDEStep(sigma_min=0.01, sigma_max=10.0, stochastic_last_step=True).finalize(
                pred, cont_step, cont_next
            )
