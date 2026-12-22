"""Tests for FlowMatchingConfig, pure-JAX FlowMatchingModel, and masked/OT FlowTrainer."""

from __future__ import annotations

import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    FlowMatchingConfig,
    StaticThresholdConfig,
)
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.ode import rk4_step
from artifex.generative_models.models.flow import FlowLogProbConfig, FlowMatchingModel
from artifex.generative_models.training.trainers.flow_trainer import (
    _sinkhorn_ot_coupling,
    FlowTrainer,
    FlowTrainingConfig,
)


class _NonAutonomousHarmonicBackbone(nnx.Module):
    """Exact vector field v(x, t) = (1 + cos(pi * t)) * [-x_1, x_0] with closed-form solution."""

    def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
        del kwargs
        rate = (1.0 + jnp.cos(jnp.pi * t))[:, None]
        return rate * jnp.stack([-x[:, 1], x[:, 0]], axis=-1)


class _LinearDilationBackbone(nnx.Module):
    """Exact vector field v(x, t) = alpha * x pushing N(0, I) to N(0, exp(2*alpha) I)."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha

    def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
        del t, kwargs
        return self.alpha * x


class _MatrixVelocityBackbone(nnx.Module):
    """Linear vector field v(x, t) = x @ A^T with known non-diagonal trace(A)."""

    def __init__(self, matrix: jax.Array) -> None:
        self.matrix = nnx.Param(matrix)

    def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
        del t, kwargs
        return x @ self.matrix[...].T


class _HarmonicParameterizedOracleBackbone(nnx.Module):
    """Harmonic flow v(x, t) = (1 + cos(pi * t)) * [-x_1, x_0] parameterized as x_start or noise."""

    def __init__(self, *, prediction_type: str, perturbation: float = 0.0) -> None:
        self.prediction_type = prediction_type
        self.perturbation = perturbation

    def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
        del kwargs
        t_col = t[:, None]
        vel = (1.0 + jnp.cos(jnp.pi * t_col)) * jnp.stack([-x[:, 1], x[:, 0]], axis=-1)
        if self.prediction_type == "x_start":
            exact = x + (1.0 - t_col) * vel
        else:
            exact = x - t_col * vel
        return exact + jnp.asarray(self.perturbation, dtype=x.dtype)


class _ConditionalVelocityBackbone(nnx.Module):
    """Trainable conditional flow backbone tracking forward-pass batch sizes."""

    def __init__(self, features: int, cond_dim: int, *, rngs: nnx.Rngs) -> None:
        self.x_proj = nnx.Linear(features, 16, rngs=rngs)
        self.t_proj = nnx.Linear(1, 16, rngs=rngs)
        self.c_proj = nnx.Linear(cond_dim, 16, rngs=rngs)
        self.out_proj = nnx.Linear(16, features, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        t: jax.Array,
        *,
        conditioning: jax.Array | None = None,
    ) -> jax.Array:
        h = self.x_proj(x) + self.t_proj(t[:, None])
        if conditioning is not None:
            h = h + self.c_proj(conditioning)
        return self.out_proj(nnx.silu(h))


class TestFlowMatchingConfig:
    """Verify FlowMatchingConfig validation and serialization."""

    def test_validation_and_roundtrip(self) -> None:
        """FlowMatchingConfig validates solver/prediction_type/steps and roundtrips."""
        cfg = FlowMatchingConfig(
            name="fm_traj",
            input_shape=(8, 2),
            solver="rk4",
            num_steps=16,
            prediction_type="velocity",
        )
        restored = FlowMatchingConfig.from_dict(cfg.to_dict())
        assert restored.input_shape == (8, 2)
        assert restored.solver == "rk4"
        assert restored.num_steps == 16

        with pytest.raises(ValueError, match="input_shape"):
            FlowMatchingConfig(name="bad_shape", input_shape=())
        with pytest.raises(ValueError, match="solver"):
            FlowMatchingConfig(
                name="bad_solver",
                input_shape=(4,),
                solver="heun3",  # type: ignore[arg-type]  # intentional invalid literal to verify runtime ValueError
            )
        with pytest.raises(ValueError, match="prediction_type"):
            FlowMatchingConfig(
                name="bad_pred",
                input_shape=(4,),
                prediction_type="score",  # type: ignore[arg-type]  # intentional invalid literal to verify runtime ValueError
            )


class TestFlowMatchingModel:
    """Verify shared PyTree ODE integration, endpoint stability, 2B CFG, and log-density."""

    def test_rk4_fourth_order_convergence_with_roy_floor_admission(self) -> None:
        """RK4 satisfies 4th-order convergence under Roy (2005) 1% rounding-floor admission."""
        cfg = FlowMatchingConfig(
            name="harmonic_rk4",
            input_shape=(2,),
            solver="rk4",
            num_steps=16,
        )
        model = FlowMatchingModel(cfg, _NonAutonomousHarmonicBackbone())

        with jax.enable_x64(True):
            x0 = jnp.array([[1.2, -0.7], [-0.4, 1.5]], dtype=jnp.float64)
            theta = 1.0
            rot = jnp.array(
                [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
                dtype=jnp.float64,
            )
            exact_x1 = x0 @ rot.T

            resolutions = (16, 32, 64)
            errors = {
                n: float(
                    jnp.sum(jnp.abs(model.integrate(x0, num_steps=n, solver="rk4") - exact_x1))
                )
                for n in resolutions
            }
            floor_err = float(
                jnp.sum(
                    jnp.abs(
                        model.integrate(x0, num_steps=4 * resolutions[-1], solver="rk4") - exact_x1
                    )
                )
            )

        for n, err_n in errors.items():
            assert 100.0 * floor_err < err_n, (
                f"Roy 1% floor admission violated at N={n}: "
                f"100*F={100.0 * floor_err:.3e} >= {err_n:.3e}"
            )

        r1 = math.log2(errors[16] / errors[32])
        r2 = math.log2(errors[32] / errors[64])
        bar1 = (floor_err / errors[16] + floor_err / errors[32]) / math.log(2.0)
        bar2 = (floor_err / errors[32] + floor_err / errors[64]) / math.log(2.0)
        assert r1 >= 3.95, f"r1={r1:.4f} +/- {bar1:.2e}"
        assert r2 >= 3.975, f"r2={r2:.4f} +/- {bar2:.2e}"

    @pytest.mark.parametrize("pred_type", ["x_start", "noise"])
    def test_x_start_and_noise_integrate_and_sample_without_endpoint_blowup(
        self,
        pred_type: Literal["x_start", "noise"],
    ) -> None:
        """x_start and noise integrate at 4th order and avoid 1 / time_eps endpoint blowup."""
        with jax.enable_x64(True):
            x0 = jnp.array([[1.2, -0.7], [-0.4, 1.5]], dtype=jnp.float64)
            rot = jnp.array(
                [[math.cos(1.0), -math.sin(1.0)], [math.sin(1.0), math.cos(1.0)]],
                dtype=jnp.float64,
            )
            exact_x1 = x0 @ rot.T

            cfg = FlowMatchingConfig(
                name=f"harmonic_{pred_type}",
                input_shape=(2,),
                solver="rk4",
                num_steps=32,
                prediction_type=pred_type,
            )
            exact_model = FlowMatchingModel(
                cfg,
                _HarmonicParameterizedOracleBackbone(prediction_type=pred_type),
            )
            resolutions = (64, 128, 256)
            errors = {
                n: float(
                    jnp.sum(
                        jnp.abs(exact_model.integrate(x0, num_steps=n, solver="rk4") - exact_x1)
                    )
                )
                for n in resolutions
            }
            floor_err = float(
                jnp.sum(
                    jnp.abs(
                        exact_model.integrate(x0, num_steps=4 * resolutions[-1], solver="rk4")
                        - exact_x1
                    )
                )
            )
            for n, err_n in errors.items():
                assert 100.0 * floor_err < err_n
            r1 = math.log2(errors[64] / errors[128])
            r2 = math.log2(errors[128] / errors[256])
            bar1 = (floor_err / errors[64] + floor_err / errors[128]) / math.log(2.0)
            bar2 = (floor_err / errors[128] + floor_err / errors[256]) / math.log(2.0)
            assert r1 >= 3.95, f"r1={r1:.4f} +/- {bar1:.2e}"
            assert r2 >= 3.975, f"r2={r2:.4f} +/- {bar2:.2e}"

        # Nonzero prediction error delta=1e-3 at N=8 and N=64 across all solvers remains O(delta),
        # avoiding 1 / time_eps endpoint amplification.
        x0_32 = jnp.array([[1.2, -0.7], [-0.4, 1.5]], dtype=jnp.float32)
        rot_32 = jnp.array(
            [[math.cos(1.0), -math.sin(1.0)], [math.sin(1.0), math.cos(1.0)]],
            dtype=jnp.float32,
        )
        exact_x1_32 = x0_32 @ rot_32.T
        perturbed_model = FlowMatchingModel(
            FlowMatchingConfig(
                name=f"perturbed_{pred_type}",
                input_shape=(2,),
                prediction_type=pred_type,
                num_steps=16,
            ),
            _HarmonicParameterizedOracleBackbone(
                prediction_type=pred_type,
                perturbation=1e-3,
            ),
        )
        for n_steps in (8, 64):
            out_rk4 = perturbed_model.integrate(x0_32, num_steps=n_steps, solver="rk4")
            assert float(jnp.max(jnp.abs(out_rk4 - exact_x1_32))) < 0.02
            out_mid = perturbed_model.integrate(x0_32, num_steps=n_steps, solver="midpoint")
            assert float(jnp.max(jnp.abs(out_mid - exact_x1_32))) < 0.02
            out_euler = perturbed_model.integrate(x0_32, num_steps=n_steps, solver="euler")
            assert float(jnp.max(jnp.abs(out_euler - exact_x1_32))) < 0.30

        drawn = perturbed_model.sample(3, rngs=nnx.Rngs(19), solver="rk4")
        assert drawn.shape == (3, 2)
        assert jnp.all(jnp.isfinite(drawn))

    @pytest.mark.parametrize("pred_type", ["velocity", "x_start", "noise"])
    def test_stateful_batchnorm_and_dropout_backbone_in_integrate_sample_and_log_prob(
        self,
        pred_type: Literal["velocity", "x_start", "noise"],
    ) -> None:
        """Samplers and log_prob evaluate train-mode BatchNorm + Dropout backbones via nnx.view."""

        class _StatefulFlowNet(nnx.Module):
            def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
                self.x_proj = nnx.Linear(dim, 12, rngs=rngs)
                self.t_proj = nnx.Linear(1, 12, rngs=rngs)
                self.bn = nnx.BatchNorm(12, rngs=rngs)
                self.dropout = nnx.Dropout(rate=0.15, rngs=rngs)
                self.out_proj = nnx.Linear(12, dim, rngs=rngs)

            def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
                del kwargs
                h = self.x_proj(x) + self.t_proj(t[:, None])
                h = self.bn(h)
                h = self.dropout(nnx.silu(h))
                return self.out_proj(h)

        rngs = nnx.Rngs(default=jax.random.key(73))
        backbone = _StatefulFlowNet(dim=3, rngs=rngs)
        cfg = FlowMatchingConfig(
            name=f"stateful_fm_{pred_type}",
            input_shape=(3,),
            solver="rk4",
            num_steps=4,
            prediction_type=pred_type,
        )
        model = FlowMatchingModel(cfg, backbone)
        model.train()

        count_before = int(backbone.dropout.rngs.count[...])
        bn_mean_before = backbone.bn.mean[...].copy()
        samples = nnx.jit(lambda m: m.sample(4, rngs=nnx.Rngs(default=jax.random.key(81))))(model)
        assert samples.shape == (4, 3)
        assert jnp.all(jnp.isfinite(samples))
        assert int(backbone.dropout.rngs.count[...]) == count_before
        assert jnp.array_equal(backbone.bn.mean[...], bn_mean_before)
        assert backbone.dropout.deterministic is False

        exact_lp = nnx.jit(lambda m, x: m.log_prob(x, config=FlowLogProbConfig(num_steps=4)))(
            model, samples
        )
        hutch_lp = nnx.jit(
            lambda m, x: m.log_prob(
                x,
                rngs=nnx.Rngs(default=jax.random.key(82)),
                config=FlowLogProbConfig(num_steps=4, hutchinson_samples=3),
            )
        )(model, samples)
        assert exact_lp.shape == (4,)
        assert hutch_lp.shape == (4,)
        assert jnp.all(jnp.isfinite(exact_lp))
        assert jnp.all(jnp.isfinite(hutch_lp))
        assert int(backbone.dropout.rngs.count[...]) == count_before
        assert jnp.array_equal(backbone.bn.mean[...], bn_mean_before)

        # Pure JAX transforms capturing the stateful module in closure also compose cleanly:
        jit_closed = jax.jit(lambda k: model.sample(2, rngs=nnx.Rngs(default=k)))(
            jax.random.key(83)
        )
        vmap_closed = jax.vmap(lambda z: model.integrate(z[None, ...])[0])(samples)
        grad_closed = jax.grad(
            lambda z: jnp.sum(model.log_prob(z, config=FlowLogProbConfig(num_steps=4)))
        )(samples)
        assert jit_closed.shape == (2, 3)
        assert vmap_closed.shape == (4, 3)
        assert grad_closed.shape == (4, 3)
        assert jnp.all(jnp.isfinite(jit_closed))
        assert jnp.all(jnp.isfinite(vmap_closed))
        assert jnp.all(jnp.isfinite(grad_closed))

    def test_custom_ode_stepper_overrides_builtin_solver_and_keeps_open_boundaries(self) -> None:
        """Injected PyTree ode_stepper runs in integrate/log_prob and keeps open boundary steps."""
        calls = 0

        def custom_pytree_euler(
            state: Any,
            t: jax.Array,
            dt: jax.Array,
            rhs_fn: Any,
        ) -> Any:
            nonlocal calls
            calls += 1
            vf = rhs_fn(state, t)
            return jax.tree.map(lambda s, k: s + dt * k, state, vf)

        cfg = FlowMatchingConfig(name="custom_seam", input_shape=(3,), num_steps=5)
        model = FlowMatchingModel(
            cfg,
            _LinearDilationBackbone(alpha=0.2),
            ode_stepper=custom_pytree_euler,
        )
        samples = model.sample(4, rngs=nnx.Rngs(11))
        assert samples.shape == (4, 3)
        assert calls == 1  # Traced once inside integrate's jax.lax.scan

        lp = model.log_prob(samples)
        assert lp.shape == (4,)
        assert calls == 2  # Traced once inside log_prob's augmented PyTree jax.lax.scan

        # Custom ode_stepper under x_start and noise parameterizations still uses open boundary steps:
        x0_32 = jnp.array([[1.2, -0.7], [-0.4, 1.5]], dtype=jnp.float32)
        rot_32 = jnp.array(
            [[math.cos(1.0), -math.sin(1.0)], [math.sin(1.0), math.cos(1.0)]],
            dtype=jnp.float32,
        )
        exact_x1_32 = x0_32 @ rot_32.T
        for pred_type in ("x_start", "noise"):
            custom_perturbed = FlowMatchingModel(
                FlowMatchingConfig(
                    name=f"custom_boundary_{pred_type}",
                    input_shape=(2,),
                    prediction_type=pred_type,
                    num_steps=16,
                ),
                _HarmonicParameterizedOracleBackbone(
                    prediction_type=pred_type,
                    perturbation=1e-3,
                ),
                ode_stepper=rk4_step,
            )
            out_custom = custom_perturbed.integrate(x0_32, num_steps=16)
            assert float(jnp.max(jnp.abs(out_custom - exact_x1_32))) < 0.02

    @pytest.mark.parametrize("prediction_type", ["velocity", "x_start", "noise"])
    def test_guided_velocity_is_the_combination_of_the_two_velocities(
        self, prediction_type: Literal["velocity", "x_start", "noise"]
    ) -> None:
        """One 2B pass whose velocity is ``v_u + s (v_c - v_u)`` for every prediction type.

        Guidance combines the raw predictions before the conversion to a velocity, which is
        affine in the prediction with the coefficients of both halves equal, so the result is
        the combination of the two velocities.
        """
        observed_batch_sizes: list[int] = []

        class _CountingCondBackbone(_ConditionalVelocityBackbone):
            def __call__(
                self,
                x: jax.Array,
                t: jax.Array,
                *,
                conditioning: jax.Array | None = None,
            ) -> jax.Array:
                observed_batch_sizes.append(int(x.shape[0]))
                return super().__call__(x, t, conditioning=conditioning)

        rngs = nnx.Rngs(default=jax.random.key(31))
        backbone = _CountingCondBackbone(features=4, cond_dim=3, rngs=rngs)
        cfg = FlowMatchingConfig(
            name="cfg_2b", input_shape=(4,), num_steps=4, prediction_type=prediction_type
        )
        model = FlowMatchingModel(cfg, backbone)

        x_t = jax.random.normal(jax.random.key(1), (3, 4))
        t = jnp.array([0.2, 0.5, 0.8], dtype=jnp.float32)
        cond = jax.random.normal(jax.random.key(2), (3, 3))
        uncond = jnp.zeros_like(cond)
        guidance = ClassifierFreeGuidance(unconditional_conditioning=uncond, scale=2.5)

        observed_batch_sizes.clear()
        v_cfg = model.velocity(x_t, t, conditioning=cond, guidance=guidance)
        assert observed_batch_sizes == [6]

        v_cond = model.velocity(x_t, t, conditioning=cond)
        v_uncond = model.velocity(x_t, t, conditioning=uncond)
        with jax.enable_x64(True):
            vc_64 = v_cond.astype(jnp.float64)
            vu_64 = v_uncond.astype(jnp.float64)
            cfg_fn = lambda vc, vu: vu + 2.5 * (vc - vu)
            expected_64 = cfg_fn(vc_64, vu_64)
            kappa_cfg = mixed_condition_number(cfg_fn, vc_64, vu_64)
        assert_forward_error(
            v_cfg, expected_64, condition=kappa_cfg, what=f"2B guided {prediction_type} velocity"
        )

    def test_guidance_without_conditioning_is_refused(self) -> None:
        """Guidance needs the conditioning it guides towards."""
        rngs = nnx.Rngs(default=jax.random.key(31))
        model = FlowMatchingModel(
            FlowMatchingConfig(name="cfg_refusal", input_shape=(4,)),
            _ConditionalVelocityBackbone(features=4, cond_dim=3, rngs=rngs),
        )
        guidance = ClassifierFreeGuidance(unconditional_conditioning=jnp.zeros((3, 3)), scale=2.5)

        with pytest.raises(ValueError, match="conditioning"):
            model.velocity(jnp.zeros((3, 4)), jnp.asarray(0.5), guidance=guidance)

    def test_exact_and_hutchinson_log_prob_match_analytic_pushforward_gaussian(self) -> None:
        """Exact trace log_prob matches analytic pushforward N(0, exp(2*alpha) I); Hutchinson is unbiased."""
        alpha = 0.35
        dim = 3
        cfg = FlowMatchingConfig(
            name="log_prob_flow",
            input_shape=(dim,),
            solver="rk4",
            num_steps=32,
        )
        FlowMatchingModel(cfg, _LinearDilationBackbone(alpha=alpha))

        class _DilationParameterizedBackbone(nnx.Module):
            def __init__(self, rate: float, *, pred_type: str) -> None:
                self.rate = rate
                self.pred_type = pred_type

            def __call__(self, x: jax.Array, t: jax.Array, **kwargs: Any) -> jax.Array:
                del kwargs
                t_col = t[:, None]
                vel = self.rate * x
                if self.pred_type == "velocity":
                    return vel
                if self.pred_type == "x_start":
                    return x + (1.0 - t_col) * vel
                return x - t_col * vel

        with jax.enable_x64(True):
            x1 = jnp.array(
                [[0.4, -0.8, 1.1], [-1.2, 0.3, 0.5]],
                dtype=jnp.float64,
            )
            alpha_64 = jnp.asarray(alpha, dtype=jnp.float64)

            def _analytic_lp_fn(x_in: jax.Array, a_in: jax.Array) -> jax.Array:
                x0_exact = jnp.exp(-a_in) * x_in
                return (
                    -0.5 * jnp.sum(jnp.square(x0_exact), axis=-1)
                    - 0.5 * dim * math.log(2.0 * math.pi)
                    - dim * a_in
                )

            analytic_lp = _analytic_lp_fn(x1, alpha_64)
            kappa_lp = mixed_condition_number(_analytic_lp_fn, x1, alpha_64)
            for pred_type in ("velocity", "x_start", "noise"):
                p_model = FlowMatchingModel(
                    FlowMatchingConfig(
                        name=f"log_prob_{pred_type}",
                        input_shape=(dim,),
                        solver="rk4",
                        num_steps=32,
                        prediction_type=pred_type,
                    ),
                    _DilationParameterizedBackbone(alpha, pred_type=pred_type),
                )
                exact_lp = p_model.log_prob(x1, config=FlowLogProbConfig(num_steps=512))
                assert_forward_error(
                    exact_lp,
                    analytic_lp,
                    condition=kappa_lp,
                    what=f"exact CNF log_prob ({pred_type})",
                )

        # Non-diagonal linear field: test Rademacher Hutchinson trace unbiasedness across R=48 draws
        a_mat = jnp.array(
            [[0.20, -0.15, 0.10], [0.25, -0.10, -0.05], [-0.10, 0.20, 0.15]],
            dtype=jnp.float32,
        )
        mat_model = FlowMatchingModel(cfg, _MatrixVelocityBackbone(a_mat))
        x1_32 = jnp.array([[0.5, -0.4, 0.7]], dtype=jnp.float32)
        ref_lp_32 = float(mat_model.log_prob(x1_32, config=FlowLogProbConfig(num_steps=16))[0])

        draws = np.array(
            [
                float(
                    mat_model.log_prob(
                        x1_32,
                        rngs=nnx.Rngs(default=jax.random.key(100 + r)),
                        config=FlowLogProbConfig(num_steps=16, hutchinson_samples=8),
                    )[0]
                )
                for r in range(48)
            ],
            dtype=np.float64,
        )
        se = float(np.std(draws, ddof=1)) / math.sqrt(len(draws))
        assert se > 0.0
        # Two-sided alpha ~ 0.001 Student-t critical value for df=47 is 3.51
        assert abs(float(np.mean(draws)) - ref_lp_32) <= 3.51 * se


class TestFlowTrainerExtensions:
    """Verify FlowTrainer conditioning, loss_mask, target agreement, and Sinkhorn OT coupling."""

    def test_flow_trainer_rejects_mismatched_model_prediction_type(self) -> None:
        """FlowTrainer fails fast when its prediction_type disagrees with FlowMatchingConfig."""
        rngs = nnx.Rngs(default=jax.random.key(5))
        backbone = _ConditionalVelocityBackbone(features=4, cond_dim=3, rngs=rngs)
        model = FlowMatchingModel(
            FlowMatchingConfig(name="fm_vel", input_shape=(4,), prediction_type="velocity"),
            backbone,
        )
        trainer = FlowTrainer(FlowTrainingConfig(prediction_type="x_start"))
        with pytest.raises(ValueError, match="disagrees with model.config.prediction_type"):
            trainer.compute_loss(model, {"x": jnp.ones((2, 4))}, jax.random.key(0))

    @pytest.mark.parametrize("pred_type", ["velocity", "x_start", "noise"])
    def test_flow_trainer_supports_conditioning_mask_and_all_prediction_types(
        self,
        pred_type: Literal["velocity", "x_start", "noise"],
    ) -> None:
        """FlowTrainer computes masked conditional loss across velocity, x_start, and noise targets."""
        with jax.enable_x64(True):
            rngs = nnx.Rngs(default=jax.random.key(51))
            backbone = _ConditionalVelocityBackbone(features=4, cond_dim=3, rngs=rngs)
            fm_cfg = FlowMatchingConfig(
                name=f"fm_{pred_type}",
                input_shape=(4,),
                prediction_type=pred_type,
            )
            model = FlowMatchingModel(fm_cfg, backbone)
            trainer = FlowTrainer(
                FlowTrainingConfig(
                    time_sampling="logit_normal",
                    prediction_type=pred_type,
                )
            )

            x_clean = jax.random.normal(jax.random.key(1), (4, 4), dtype=jnp.float64)
            cond = jax.random.normal(jax.random.key(2), (4, 3), dtype=jnp.float64)
            mask = jnp.array([[1.0], [1.0], [0.0], [1.0]], dtype=jnp.float64)

            batch_a = {"x": x_clean, "conditioning": cond, "loss_mask": mask}
            x_corrupted = x_clean.at[2].set(999.0)
            batch_b = {"x": x_corrupted, "conditioning": cond, "loss_mask": mask}

            step_key = jax.random.key(77)
            loss_a, _ = trainer.compute_loss(model, batch_a, step_key)
            loss_b, _ = trainer.compute_loss(model, batch_b, step_key)

            time_key, noise_key, _ = jax.random.split(step_key, 3)
            t_64 = trainer.sample_time(4, time_key).astype(jnp.float64)
            x0_64 = jax.random.normal(noise_key, x_clean.shape, dtype=jnp.float64)
            x_t_a, u_t_a = trainer.compute_conditional_vector_field(x0_64, x_clean, t_64)
            tgt_a = trainer._select_target(x0_64, x_clean, u_t_a)
            pred_a = model(x_t_a, t_64.squeeze(-1), conditioning=cond)
            valid_idx = jnp.array([0, 1, 3])

            p_valid_64 = pred_a[valid_idx]
            t_valid_64 = tgt_a[valid_idx]
            mse_fn = lambda p, tgt: jnp.mean(jnp.square(p - tgt))
            ref_64 = mse_fn(p_valid_64, t_valid_64)
            kappa = mixed_condition_number(mse_fn, p_valid_64, t_valid_64)

        assert_forward_error(
            loss_a, ref_64, condition=kappa, what=f"masked FlowTrainer A ({pred_type})"
        )
        assert_forward_error(
            loss_b, ref_64, condition=kappa, what=f"masked FlowTrainer B ({pred_type})"
        )

    def test_sinkhorn_minibatch_coupling_shortens_expected_transport_distance(self) -> None:
        """Sinkhorn OT coupling pairs source noise closer to target data while preserving row alignment."""
        x1 = jnp.concatenate(
            [
                jnp.full((8, 2), -4.0, dtype=jnp.float32),
                jnp.full((8, 2), 4.0, dtype=jnp.float32),
            ],
            axis=0,
        )
        trainer_ind = FlowTrainer(FlowTrainingConfig(coupling="independent"))
        trainer_ot = FlowTrainer(
            FlowTrainingConfig(
                coupling="sinkhorn",
                sinkhorn_epsilon=0.05,
            )
        )

        zero_model = FlowMatchingModel(
            FlowMatchingConfig(name="zero_vel", input_shape=(2,)),
            _LinearDilationBackbone(alpha=0.0),
        )
        ind_costs = [
            float(trainer_ind.compute_loss(zero_model, {"x": x1}, jax.random.key(200 + r))[0])
            for r in range(24)
        ]
        ot_costs = [
            float(trainer_ot.compute_loss(zero_model, {"x": x1}, jax.random.key(200 + r))[0])
            for r in range(24)
        ]
        assert float(np.mean(ot_costs)) < float(np.mean(ind_costs)) - 1.0

        x0_probe = jax.random.normal(jax.random.key(250), x1.shape, dtype=jnp.float32)
        assert jnp.array_equal(
            trainer_ind.couple_source_noise(x0_probe, x1, jax.random.key(251)),
            x0_probe,
        )
        coupled = trainer_ot.couple_source_noise(x0_probe, x1, jax.random.key(251))
        assert float(jnp.mean(jnp.square(x1 - coupled))) < float(
            jnp.mean(jnp.square(x1 - x0_probe))
        )

    def test_default_sinkhorn_ot_coupling_converges_source_marginal_within_threshold(self) -> None:
        """Default FlowTrainingConfig Sinkhorn parameters converge batch=64, dim=2 L1 row error <= 1e-4."""
        cfg = FlowTrainingConfig(coupling="sinkhorn")
        x0 = jax.random.normal(jax.random.key(301), (64, 2), dtype=jnp.float32)
        x1 = jax.random.normal(jax.random.key(302), (64, 2), dtype=jnp.float32) * 3.0 + 1.5
        cost = jnp.sum(jnp.square(x0[:, None, :] - x1[None, :, :]), axis=-1) / 2.0
        active = jnp.ones((64,), dtype=jnp.bool_)

        plan = _sinkhorn_ot_coupling(
            cost,
            active,
            rel_epsilon=cfg.sinkhorn_epsilon,
            max_iter=cfg.sinkhorn_iters,
            threshold=cfg.sinkhorn_threshold,
        )
        uniform_target = jnp.full((64,), 1.0 / 64.0, dtype=jnp.float32)
        row_l1_err = float(jnp.sum(jnp.abs(jnp.sum(plan, axis=1) - uniform_target)))
        col_l1_err = float(jnp.sum(jnp.abs(jnp.sum(plan, axis=0) - uniform_target)))
        assert row_l1_err <= cfg.sinkhorn_threshold
        assert col_l1_err <= cfg.sinkhorn_threshold

    def test_sinkhorn_coupling_isolates_zero_masked_rows_in_loss_and_gradients(self) -> None:
        """Zero-masked rows receive zero OT marginal mass and cannot perturb active losses or grads."""
        rngs = nnx.Rngs(default=jax.random.key(311))
        backbone = _ConditionalVelocityBackbone(features=3, cond_dim=2, rngs=rngs)
        model = FlowMatchingModel(
            FlowMatchingConfig(name="ot_mask_isolation", input_shape=(3,)),
            backbone,
        )
        trainer = FlowTrainer(FlowTrainingConfig(coupling="sinkhorn"))

        x_clean = jax.random.normal(jax.random.key(312), (6, 3), dtype=jnp.float32)
        cond = jax.random.normal(jax.random.key(313), (6, 2), dtype=jnp.float32)
        mask = jnp.array([[1.0], [1.0], [0.0], [1.0], [0.0], [1.0]], dtype=jnp.float32)

        batch_a = {"x": x_clean, "conditioning": cond, "loss_mask": mask}
        x_corrupted = x_clean.at[2].set(999.0).at[4].set(-777.0)
        batch_b = {"x": x_corrupted, "conditioning": cond, "loss_mask": mask}
        step_key = jax.random.key(314)

        (loss_a, _), grads_a = nnx.value_and_grad(
            lambda m: trainer.compute_loss(m, batch_a, step_key),
            has_aux=True,
        )(model)
        (loss_b, _), grads_b = nnx.value_and_grad(
            lambda m: trainer.compute_loss(m, batch_b, step_key),
            has_aux=True,
        )(model)

        # Masked rows are replaced by exact zeros via jnp.where(active_mask, ...) before cost/OT/forward,
        # producing identical IEEE-754 intermediate tensors for batch_a and batch_b.
        assert jnp.array_equal(loss_a, loss_b)
        for leaf_a, leaf_b in zip(jax.tree.leaves(grads_a), jax.tree.leaves(grads_b), strict=True):
            assert jnp.array_equal(leaf_a, leaf_b)

    def test_sinkhorn_coupling_nonconvergence_fallback_error_and_transform_safety(
        self,
    ) -> None:
        """Default non-convergence falls back purely on-device; error mode fails fast."""
        backbone = _LinearDilationBackbone(alpha=0.1)
        model = FlowMatchingModel(
            FlowMatchingConfig(name="sinkhorn_status", input_shape=(2,)),
            backbone,
        )
        x0 = jax.random.normal(jax.random.key(321), (32, 2), dtype=jnp.float32)
        x1 = jax.random.normal(jax.random.key(322), (32, 2), dtype=jnp.float32) * 3.0
        key = jax.random.key(323)

        with pytest.raises(ValueError, match="sinkhorn_on_nonconvergence"):
            FlowTrainingConfig(
                coupling="sinkhorn",
                sinkhorn_on_nonconvergence="ignore",  # type: ignore[arg-type]
            )

        converged_trainer = FlowTrainer(
            FlowTrainingConfig(
                coupling="sinkhorn",
                sinkhorn_epsilon=0.05,
                sinkhorn_iters=500,
                sinkhorn_threshold=1e-4,
            )
        )
        loss, metrics = converged_trainer.compute_loss(model, {"x": x1}, key)
        assert bool(jnp.isfinite(loss))
        assert bool(metrics["ot_converged"]) is True
        assert float(metrics["ot_marginal_error"]) <= 1e-4

        fallback_trainer = FlowTrainer(
            FlowTrainingConfig(
                coupling="sinkhorn",
                sinkhorn_epsilon=1e-3,
                sinkhorn_iters=2,
                sinkhorn_threshold=1e-6,
            )
        )
        fb_loss, fb_metrics = jax.jit(
            lambda data, k: fallback_trainer.compute_loss(model, {"x": data}, k)
        )(x1, key)
        assert bool(jnp.isfinite(fb_loss))
        assert bool(fb_metrics["ot_converged"]) is False
        assert float(fb_metrics["ot_marginal_error"]) > 1e-6

        coupled_fb = jax.jit(fallback_trainer.couple_source_noise)(x0, x1, key)
        assert jnp.array_equal(coupled_fb, x0)

        # Differentiating through couple_source_noise / compute_loss w.r.t. x1 must remain
        # finite even on unconverged Sinkhorn solves (eps must be stop_gradient-detached).
        grad_x1 = jax.grad(lambda data: fallback_trainer.compute_loss(model, {"x": data}, key)[0])(
            x1
        )
        assert bool(jnp.all(jnp.isfinite(grad_x1)))

        # Default fallback mode emits zero host callbacks, so jax.export succeeds.
        exported = jax.export.export(jax.jit(fallback_trainer.couple_source_noise))(
            jax.ShapeDtypeStruct(x0.shape, x0.dtype),
            jax.ShapeDtypeStruct(x1.shape, x1.dtype),
            jax.ShapeDtypeStruct(key.shape, key.dtype),
        )
        assert exported is not None

        strict_trainer = FlowTrainer(
            FlowTrainingConfig(
                coupling="sinkhorn",
                sinkhorn_epsilon=1e-3,
                sinkhorn_iters=2,
                sinkhorn_threshold=1e-6,
                sinkhorn_on_nonconvergence="error",
            )
        )
        with pytest.raises(Exception, match="Sinkhorn OT coupling did not converge"):
            strict_trainer.compute_loss(model, {"x": x1}, key)

        @nnx.jit
        def jitted_loss(m: FlowMatchingModel, batch: dict[str, jax.Array], k: jax.Array):
            return strict_trainer.compute_loss(m, batch, k)

        with pytest.raises(Exception, match="Sinkhorn OT coupling did not converge"):
            jax.block_until_ready(jitted_loss(model, {"x": x1}, key))


class TestFlowMatchingCleanEstimateProjection:
    """Verify runtime and declarative x0_projection on FlowMatchingModel.integrate and sample."""

    @pytest.mark.parametrize("solver", ["euler", "midpoint", "rk4"])
    def test_integrate_and_sample_enforce_clean_estimate_projection(self, solver: str) -> None:
        """Both StaticThresholdConfig and callable CleanEstimateProjector enforce feasibility."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            model = FlowMatchingModel(
                FlowMatchingConfig(
                    name=f"proj_{solver}",
                    input_shape=(3,),
                    solver=solver,
                    num_steps=8,
                ),
                _LinearDilationBackbone(alpha=1.5),
            )
            x_init = jnp.array([[2.0, -3.0, 0.5], [-1.5, 4.0, -2.5]], dtype=jnp.float64)

            # Declarative StaticThresholdConfig enforces box bounds on terminal sample.
            box_cfg = StaticThresholdConfig(min_value=-0.75, max_value=0.75)
            out_box = model.integrate(x_init, x0_projection=box_cfg)
            assert out_box.shape == x_init.shape
            assert out_box.dtype == jnp.float64
            assert bool(jnp.all(out_box >= -0.75 - 1e-12))
            assert bool(jnp.all(out_box <= 0.75 + 1e-12))

            # Runtime CleanEstimateProjector receives (B,) t, alpha = t and sigma = 1 - t
            # (x_t = t x1 + (1 - t) x0) and enforces sum == 1.
            seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

            def hyperplane_proj(
                x0: jax.Array,
                *,
                t: jax.Array | None = None,
                alpha: jax.Array | None = None,
                sigma: jax.Array | None = None,
            ) -> jax.Array:
                assert t is not None and alpha is not None and sigma is not None
                seen_shapes.append((t.shape, alpha.shape, sigma.shape))
                # Verify alpha == t and sigma == 1 - t along the linear flow path, the terminal
                # projection included: any discrepancy shifts the target away from 1.0 and
                # fails assert_forward_error below.
                one = jnp.ones((), dtype=x0.dtype)
                diff = jnp.max(jnp.abs(sigma - (one - t))) + jnp.max(jnp.abs(alpha - t))
                target = one + diff
                shift = (jnp.sum(x0, axis=-1, keepdims=True) - target) / jnp.asarray(
                    x0.shape[-1], dtype=x0.dtype
                )
                return x0 - shift

            out_hp = model.integrate(x_init, x0_projection=hyperplane_proj)
            assert seen_shapes and all(s == ((2,), (2,), (2,)) for s in seen_shapes)
            assert_forward_error(
                jnp.sum(out_hp, axis=-1),
                jnp.ones((2,), dtype=jnp.float64),
                condition=10.0,
                what=f"flow x0_projection hyperplane sum ({solver})",
            )

            # reverse=True with x0_projection stays finite and preserves shape/dtype without
            # terminal projection overwriting the reversed endpoint.
            out_rev = model.integrate(x_init, reverse=True, x0_projection=box_cfg)
            assert out_rev.shape == x_init.shape
            assert bool(jnp.all(jnp.isfinite(out_rev)))

            # Single-step integration with prediction_type="noise" + x0_projection has both
            # endpoints singular and must take one interior step (no double-step or 1/eps blowup).
            class _ConstNoiseBackbone(nnx.Module):
                def __call__(self, x: jax.Array, t: jax.Array, **_kw: Any) -> jax.Array:
                    one = jnp.ones((), dtype=x.dtype)
                    tb = t.reshape((x.shape[0],) + (1,) * (x.ndim - 1))
                    # Choose noise eps = x_t - t * v_const (v_const = 1) with small perturbation.
                    return x - tb * (one - jnp.asarray(1e-3, dtype=x.dtype))

            noise_model = FlowMatchingModel(
                FlowMatchingConfig(
                    name=f"noise_1step_{solver}",
                    input_shape=(2,),
                    prediction_type="noise",
                    solver=solver,
                    num_steps=1,
                ),
                _ConstNoiseBackbone(),
            )
            z0 = jnp.zeros((1, 2), dtype=jnp.float64)
            id_proj = lambda x0, *, t=None, alpha=None, sigma=None: x0
            out_1_fwd = noise_model.integrate(z0, x0_projection=id_proj)
            out_1_rev = noise_model.integrate(z0, reverse=True, x0_projection=id_proj)
            assert_forward_error(
                out_1_fwd,
                jnp.full((1, 2), 0.999, dtype=jnp.float64),
                condition=10.0,
                what=f"noise num_steps=1 forward ({solver})",
            )
            assert_forward_error(
                out_1_rev,
                jnp.full((1, 2), -0.999, dtype=jnp.float64),
                condition=10.0,
                what=f"noise num_steps=1 reverse ({solver})",
            )

            # sample() forwards x0_projection cleanly; nnx.jit + reverse-mode grad stay finite.
            drawn = model.sample(
                2,
                rngs=nnx.Rngs(sample=jax.random.key(9)),
                x0_projection=box_cfg,
            )
            assert bool(jnp.all(drawn >= -0.75 - 1e-12))
            assert bool(jnp.all(drawn <= 0.75 + 1e-12))

            @nnx.jit
            def jitted_integrate(m: FlowMatchingModel, z: jax.Array) -> jax.Array:
                return m.integrate(z, x0_projection=hyperplane_proj)

            assert_forward_error(
                jnp.sum(jitted_integrate(model, x_init), axis=-1),
                jnp.ones((2,), dtype=jnp.float64),
                condition=10.0,
                what=f"nnx.jit flow x0_projection ({solver})",
            )

            grad_x = jax.grad(
                lambda z: jnp.sum(model.integrate(z, x0_projection=hyperplane_proj) ** 2)
            )(x_init)
            assert bool(jnp.all(jnp.isfinite(grad_x)))
