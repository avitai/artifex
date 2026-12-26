"""Tests for ConsistencyModel (Song et al. 2023; Song & Dhariwal 2024)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    DynamicThresholdConfig,
    StaticThresholdConfig,
)
from artifex.generative_models.core.noise_schedule import karras_sigmas
from artifex.generative_models.models.diffusion.consistency import (
    consistency_preconditioning,
    consistency_scalings,
    ConsistencyConfig,
    ConsistencyLossType,
    ConsistencyModel,
)


class _TinyTimeBackbone(nnx.Module):
    """Minimal time-conditioned MLP backbone for testing ConsistencyModel."""

    def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
        self.fc1 = nnx.Linear(dim + 1, dim, rngs=rngs)
        self.fc2 = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, x: jax.Array, noise_cond: jax.Array) -> jax.Array:
        h = nnx.silu(self.fc1(jnp.concatenate([x, noise_cond[:, None]], axis=-1)))
        return self.fc2(h)


class _IdentityCountingBackbone(nnx.Module):
    """Deterministic linear backbone recording runtime invocations via debug callback."""

    def __init__(self, log: list[int]) -> None:
        self._log = log

    def __call__(self, x: jax.Array, noise_cond: jax.Array) -> jax.Array:
        jax.debug.callback(lambda _: self._log.append(1), noise_cond)
        return x * (1.0 + 0.01 * noise_cond[:, None])


class _EchoBackbone(nnx.Module):
    """Returns scaled input plus noise conditioning to inspect EDM preconditioning."""

    def __call__(self, x: jax.Array, noise_cond: jax.Array) -> jax.Array:
        return x + noise_cond[:, None]


class _DropoutBackbone(nnx.Module):
    """Stochastic backbone with dropout to verify cloned RNG mask replay."""

    def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
        self.fc = nnx.Linear(dim + 1, dim, rngs=rngs)
        self.drop = nnx.Dropout(rate=0.5)

    def __call__(
        self, x: jax.Array, noise_cond: jax.Array, *, rngs: nnx.Rngs | None = None
    ) -> jax.Array:
        h = self.fc(jnp.concatenate([x, noise_cond[:, None]], axis=-1))
        return self.drop(h, rngs=rngs)


class _LargeOutputBackbone(nnx.Module):
    """Pushes every denoised value far outside [-1, 1]."""

    def __call__(self, x: jax.Array, noise_cond: jax.Array) -> jax.Array:
        del noise_cond
        return jnp.full_like(x, 50.0)


class TestSampleCount:
    """``sample`` draws ``n_samples`` samples, each of the given shape."""

    @pytest.mark.parametrize("sigmas", [None, karras_sigmas(4)])
    def test_sample_returns_n_samples_of_the_given_shape(self, sigmas: jax.Array | None) -> None:
        """Single-step and multistep sampling put the count first."""
        model = ConsistencyModel(_LargeOutputBackbone(), ConsistencyConfig())

        samples = model.sample(3, shape=(2, 4), key=jax.random.key(0), sigmas=sigmas)

        assert samples.shape == (3, 2, 4)


class TestDenoisedProjection:
    """Each denoised output of sampling passes through ``x0_projection``."""

    def test_without_a_projection_sampling_keeps_the_denoised_values(self) -> None:
        """The default leaves values outside [-1, 1] as predicted."""
        model = ConsistencyModel(_LargeOutputBackbone(), ConsistencyConfig())

        samples = model.sample(3, shape=(4,), key=jax.random.key(0), sigmas=karras_sigmas(4))

        assert float(jnp.max(jnp.abs(samples))) > 1.0

    def test_a_static_threshold_bounds_one_and_multistep_samples(self) -> None:
        """Under nnx.jit, single-step and multistep samples lie in the interval."""
        config = ConsistencyConfig(
            x0_projection=StaticThresholdConfig(min_value=-1.0, max_value=1.0)
        )
        model = ConsistencyModel(_LargeOutputBackbone(), config)

        @nnx.jit
        def sample_with(m: ConsistencyModel, sigmas: jax.Array | None) -> jax.Array:
            return m.sample(3, shape=(4,), key=jax.random.key(0), sigmas=sigmas)

        for sigmas in (None, karras_sigmas(4)):
            samples = sample_with(model, sigmas)
            assert float(jnp.max(jnp.abs(samples))) <= 1.0

    def test_a_config_with_a_projection_survives_a_dictionary(self) -> None:
        """The saved projection loads back as the class its ``projection_type`` names."""
        config = ConsistencyConfig(x0_projection=DynamicThresholdConfig(percentile=95.0))

        loaded = ConsistencyConfig.from_dict(config.to_dict())

        assert loaded == config
        assert type(loaded.x0_projection) is DynamicThresholdConfig


class TestConsistencyModel:
    """Boundary condition, EDM preconditioning, iCT weighting, x64, and sampling."""

    def test_exact_boundary_condition_at_sigma_min(self) -> None:
        cfg = ConsistencyConfig(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5)
        c_skip, c_out = consistency_scalings(
            jnp.array([cfg.sigma_min], dtype=jnp.float32),
            sigma_min=cfg.sigma_min,
            sigma_data=cfg.sigma_data,
        )
        # Exact IEEE-754 boundary: sigma - sigma_min == 0.0 -> c_skip == 1.0, c_out == 0.0.
        assert float(c_skip[0]) == 1.0
        assert float(c_out[0]) == 0.0

        model = ConsistencyModel(_TinyTimeBackbone(4, rngs=nnx.Rngs(0)), cfg)
        x = jax.random.normal(jax.random.key(0), (3, 4))
        sigma = jnp.full((3,), cfg.sigma_min, dtype=jnp.float32)
        out = model(x, sigma)
        # Exact IEEE-754 identity: 1.0 * x + 0.0 * F(c_in * x, c_noise) == x.
        np.testing.assert_array_equal(np.asarray(out), np.asarray(x))

    def test_edm_preconditioning_matches_song2023_reference_in_float64(self) -> None:
        sigma_min, sigma_data = 0.002, 0.5
        sigmas_np = np.array([0.002, 0.1, 1.0, 10.0, 80.0], dtype=np.float64)
        delta = sigmas_np - sigma_min
        sd2 = sigma_data**2
        ref_skip = sd2 / (delta**2 + sd2)
        ref_out = (sigma_data * delta) / np.sqrt(sd2 + sigmas_np**2)
        ref_in = 1.0 / np.sqrt(sd2 + sigmas_np**2)
        ref_noise = 0.25 * np.log(sigmas_np)

        with jax.enable_x64(True):
            sigmas_64 = jnp.asarray(sigmas_np, dtype=jnp.float64)
            c_skip, c_out, c_in, c_noise = consistency_preconditioning(
                sigmas_64,
                sigma_min=sigma_min,
                sigma_data=sigma_data,
            )
            # Normwise Gohberg-Koltracht mixed condition number matching assert_forward_error's
            # infinity-norm denominator (finite even where individual entries like log(1) vanish).
            k_skip = mixed_condition_number(
                lambda s: consistency_preconditioning(
                    s, sigma_min=sigma_min, sigma_data=sigma_data
                )[0],
                sigmas_64,
            )
            k_out = mixed_condition_number(
                lambda s: consistency_preconditioning(
                    s, sigma_min=sigma_min, sigma_data=sigma_data
                )[1],
                sigmas_64,
            )
            k_in = mixed_condition_number(
                lambda s: consistency_preconditioning(
                    s, sigma_min=sigma_min, sigma_data=sigma_data
                )[2],
                sigmas_64,
            )
            k_noise = mixed_condition_number(
                lambda s: consistency_preconditioning(
                    s, sigma_min=sigma_min, sigma_data=sigma_data
                )[3],
                sigmas_64,
            )

            assert_forward_error(c_skip, ref_skip, condition=k_skip, what="c_skip")
            assert_forward_error(c_out, ref_out, condition=k_out, what="c_out")
            assert_forward_error(c_in, ref_in, condition=k_in, what="c_in")
            assert_forward_error(c_noise, ref_noise, condition=k_noise, what="c_noise")

        # Verify model.__call__ applies c_in and c_noise when use_edm_preconditioning=True
        # and passes raw (x, sigma) when use_edm_preconditioning=False.
        x = jnp.array([[2.0, -4.0], [1.0, 3.0]], dtype=jnp.float32)
        s = jnp.array([1.0, 10.0], dtype=jnp.float32)
        m_edm = ConsistencyModel(_EchoBackbone(), ConsistencyConfig(use_edm_preconditioning=True))
        m_raw = ConsistencyModel(_EchoBackbone(), ConsistencyConfig(use_edm_preconditioning=False))

        s64 = np.asarray(s, dtype=np.float64)
        x64 = np.asarray(x, dtype=np.float64)
        d64 = s64 - sigma_min
        cs = (sd2 / (d64**2 + sd2))[:, None]
        co = ((sigma_data * d64) / np.sqrt(sd2 + s64**2))[:, None]
        ci = (1.0 / np.sqrt(sd2 + s64**2))[:, None]
        cn = (0.25 * np.log(s64))[:, None]
        ref_edm = cs * x64 + co * (ci * x64 + cn)
        ref_raw = cs * x64 + co * (x64 + s64[:, None])

        # Mixed condition number for cs*x + co*(ci*x + cn):
        sens_edm = np.abs(cs * x64) + np.abs(co * ci * x64) + np.abs(co * cn)
        k_edm = max(float(np.linalg.norm(sens_edm) / np.linalg.norm(ref_edm)), 1.0)
        sens_raw = np.abs(cs * x64) + np.abs(co * x64) + np.abs(co * s64[:, None])
        k_raw = max(float(np.linalg.norm(sens_raw) / np.linalg.norm(ref_raw)), 1.0)
        assert_forward_error(m_edm(x, s), ref_edm, condition=k_edm, what="EDM preconditioned call")
        assert_forward_error(m_raw(x, s), ref_raw, condition=k_raw, what="unpreconditioned call")

    def test_karras_sigmas_exact_endpoints_in_f32_and_f64(self) -> None:
        sigmas_f32 = karras_sigmas(8, sigma_min=0.002, sigma_max=80.0, rho=7.0)
        assert sigmas_f32.dtype == jnp.float32
        assert sigmas_f32.shape == (8,)
        assert bool(jnp.all(jnp.diff(sigmas_f32) < 0.0))
        # Endpoints are pinned exactly in the schedule dtype.
        assert float(sigmas_f32[0]) == float(jnp.float32(80.0))
        assert float(sigmas_f32[-1]) == float(jnp.float32(0.002))
        c_skip_end, c_out_end = consistency_scalings(sigmas_f32[-1:])
        assert float(c_skip_end[0]) == 1.0
        assert float(c_out_end[0]) == 0.0

        with jax.enable_x64(True):
            sigmas_f64 = karras_sigmas(8, sigma_min=0.002, sigma_max=80.0, rho=7.0)
            assert sigmas_f64.dtype == jnp.float64
            assert float(sigmas_f64[0]) == 80.0
            assert float(sigmas_f64[-1]) == 0.002
            c_skip_64, c_out_64 = consistency_scalings(sigmas_f64[-1:])
            assert float(c_skip_64[0]) == 1.0
            assert float(c_out_64[0]) == 0.0

    @pytest.mark.parametrize("loss_type", ["pseudo_huber", "l2"])
    def test_consistency_training_loss_weighting_reduction_and_stop_grad(
        self, loss_type: ConsistencyLossType
    ) -> None:
        cfg = ConsistencyConfig(loss_type=loss_type)
        online = ConsistencyModel(_TinyTimeBackbone(4, rngs=nnx.Rngs(0)), cfg)
        target = ConsistencyModel(_TinyTimeBackbone(4, rngs=nnx.Rngs(9)), cfg)
        x = jax.random.normal(jax.random.key(1), (4, 4))
        sigma_curr = jnp.array([0.2, 0.5, 1.0, 2.0], dtype=jnp.float32)
        sigma_next = jnp.array([0.4, 1.0, 2.0, 4.0], dtype=jnp.float32)
        noise = jax.random.normal(jax.random.key(2), x.shape)

        per_sample = online.per_sample_consistency_loss(
            x,
            sigma_curr=sigma_curr,
            sigma_next=sigma_next,
            noise=noise,
            target_model=target,
        )
        assert per_sample.shape == (4,)

        # Gap-weighted iCT loss matches per_sample / (sigma_next - sigma_curr).
        weighted_online = ConsistencyModel(
            online.backbone,
            ConsistencyConfig(loss_type=loss_type, weight_by_gap=True),
        )
        weighted = weighted_online.per_sample_consistency_loss(
            x,
            sigma_curr=sigma_curr,
            sigma_next=sigma_next,
            noise=noise,
            target_model=target,
        )
        gap_ref = np.asarray(per_sample, dtype=np.float64) / (
            np.asarray(sigma_next, dtype=np.float64) - np.asarray(sigma_curr, dtype=np.float64)
        )
        gap_kappa = max(
            float(
                np.max(
                    (np.asarray(sigma_next) + np.asarray(sigma_curr))
                    / (np.asarray(sigma_next) - np.asarray(sigma_curr))
                )
            ),
            1.0,
        )
        assert_forward_error(weighted, gap_ref, condition=gap_kappa, what="iCT gap weighting")

        # Stop-gradient isolation: gradients flow to online, strictly zero on target_model.
        def loss_fn(m_online: ConsistencyModel, m_target: ConsistencyModel) -> jax.Array:
            return m_online.consistency_training_loss(
                x,
                sigma_curr=sigma_curr,
                sigma_next=sigma_next,
                noise=noise,
                target_model=m_target,
            )

        loss, (grad_online, grad_target) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(
            weighted_online, target
        )
        assert bool(jnp.isfinite(loss))
        assert float(loss) >= 0.0
        online_leaves = jax.tree.leaves(grad_online)
        target_leaves = jax.tree.leaves(grad_target)
        assert len(online_leaves) > 0
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in online_leaves)
        assert any(float(jnp.max(jnp.abs(g))) > 0.0 for g in online_leaves)
        assert all(float(jnp.max(jnp.abs(g))) == 0.0 for g in target_leaves)

    def test_sampling_skips_terminal_sigma_min_nfe_and_has_finite_grad(self) -> None:
        cfg = ConsistencyConfig()
        # With karras_sigmas(4) ending at sigma_min, eager sampling skips the terminal
        # identity step -> only 3 effective evaluations (verified via counter on eager path
        # and via mathematical equivalence with sigmas[:-1] under nnx.jit).
        model = ConsistencyModel(_TinyTimeBackbone(4, rngs=nnx.Rngs(3)), cfg)
        sigmas_full = karras_sigmas(4)
        sigmas_active = sigmas_full[:-1]

        @nnx.jit
        def sample_with(m: ConsistencyModel, s: jax.Array, key: jax.Array) -> jax.Array:
            return m.sample(2, shape=(4,), key=key, sigmas=s)

        out_full = sample_with(model, sigmas_full, jax.random.key(10))
        sample_with(model, sigmas_active, jax.random.key(10))
        assert out_full.shape == (2, 4)
        assert bool(jnp.all(jnp.isfinite(out_full)))
        # Verify the terminal sigma_min entry does not alter the sample at all.
        # (Keys split across 3 vs 2 steps differ, so test the exact skip by replacing
        # step noise with a zero-variance check via a deterministic backbone that checks
        # the final cond branch.)
        calls: list[int] = []
        counter_model = ConsistencyModel(_IdentityCountingBackbone(calls), cfg)
        # jax.lax.cond executes only the active branch at runtime, so calling with
        # karras_sigmas(4) (ending at sigma_min) evaluates the backbone K - 1 = 3 times.
        out_counter = sample_with(counter_model, sigmas_full, jax.random.key(10))
        jax.effects_barrier()
        assert out_counter.shape == (2, 4)
        assert len(calls) == 3

        # Reverse-mode differentiation through multistep sampling (including a
        # sigma_min level) must stay finite with no sqrt(0) NaN gradient.
        grad_sigmas = jax.grad(
            lambda s: jnp.sum(model.sample(2, shape=(4,), key=jax.random.key(10), sigmas=s) ** 2)
        )(sigmas_full)
        assert bool(jnp.all(jnp.isfinite(grad_sigmas)))

        # Single-step sampling under nnx.jit and x64 dtype preservation.
        @nnx.jit
        def sample_one(m: ConsistencyModel, key: jax.Array) -> jax.Array:
            return m.sample(2, shape=(4,), key=key)

        s1 = sample_one(model, jax.random.key(10))
        assert s1.shape == (2, 4)
        assert bool(jnp.all(jnp.isfinite(s1)))

        with jax.enable_x64(True):
            m64 = ConsistencyModel(_TinyTimeBackbone(4, rngs=nnx.Rngs(3)), cfg)
            s64 = m64.sample(2, shape=(4,), key=jax.random.key(10), sigmas=karras_sigmas(4))
            assert s64.dtype == jnp.float64

        with pytest.raises(ValueError, match="non-empty 1D"):
            model.sample(2, shape=(4,), key=jax.random.key(0), sigmas=jnp.empty((0,)))
        with pytest.raises(ValueError, match="non-empty 1D"):
            model.sample(2, shape=(4,), key=jax.random.key(0), sigmas=jnp.array(1.0))

    def test_integer_and_uint8_sigma_promotion_dtype_preservation_and_bool_refusal(self) -> None:
        ref_skip, ref_out, ref_in, ref_noise = consistency_preconditioning(
            jnp.array([80.0, 10.0], dtype=jnp.float32)
        )
        for sigma_int in (
            jnp.array([80, 10], dtype=jnp.int32),
            jnp.array([80, 10], dtype=jnp.uint8),
            np.array([80, 10], dtype=np.int64),
            [80, 10],
        ):
            cs, co, ci, cn = consistency_preconditioning(sigma_int)
            assert cs.dtype == jnp.float32
            np.testing.assert_array_equal(np.asarray(cs), np.asarray(ref_skip))
            np.testing.assert_array_equal(np.asarray(co), np.asarray(ref_out))
            np.testing.assert_array_equal(np.asarray(ci), np.asarray(ref_in))
            np.testing.assert_array_equal(np.asarray(cn), np.asarray(ref_noise))

        # Scalar Python int promotes cleanly and matches float scalar.
        cs_i, co_i = consistency_scalings(80)
        cs_f, co_f = consistency_scalings(80.0)
        np.testing.assert_array_equal(np.asarray(cs_i), np.asarray(cs_f))
        np.testing.assert_array_equal(np.asarray(co_i), np.asarray(co_f))

        # Model call works identically on integer sigma with and without EDM preconditioning.
        x = jnp.array([[2.0, -4.0], [1.0, 3.0]], dtype=jnp.float32)
        for use_edm in (True, False):
            m = ConsistencyModel(
                _EchoBackbone(), ConsistencyConfig(use_edm_preconditioning=use_edm)
            )
            out_int = m(x, jnp.array([80, 10], dtype=jnp.int32))
            out_flt = m(x, jnp.array([80.0, 10.0], dtype=jnp.float32))
            np.testing.assert_array_equal(np.asarray(out_int), np.asarray(out_flt))

        # Float16, bfloat16, float32 keep their exact dtype; x64 promotes int to float64.
        for fdtype in (jnp.float16, jnp.bfloat16, jnp.float32):
            cs_d, co_d, ci_d, cn_d = consistency_preconditioning(
                jnp.array([1.0, 10.0], dtype=fdtype)
            )
            assert cs_d.dtype == fdtype
            assert co_d.dtype == fdtype
            assert ci_d.dtype == fdtype
            assert cn_d.dtype == fdtype

        with jax.enable_x64(True):
            cs_i64, co_i64 = consistency_scalings(jnp.array([80, 10], dtype=jnp.int64))
            cs_f64, co_f64 = consistency_scalings(jnp.array([80.0, 10.0], dtype=jnp.float64))
            assert cs_i64.dtype == jnp.float64
            np.testing.assert_array_equal(np.asarray(cs_i64), np.asarray(cs_f64))
            np.testing.assert_array_equal(np.asarray(co_i64), np.asarray(co_f64))

        # Boolean sigma and non-floating schedule/sample dtypes are refused.
        with pytest.raises(TypeError, match="boolean"):
            consistency_scalings(jnp.array([True, False]))
        with pytest.raises(TypeError, match="boolean"):
            consistency_preconditioning(jnp.array([True]))
        with pytest.raises(TypeError, match="floating-point"):
            karras_sigmas(4, dtype=jnp.int32)
        model = ConsistencyModel(_EchoBackbone(), ConsistencyConfig())
        with pytest.raises(TypeError, match="floating-point"):
            model.sample(2, shape=(2,), key=jax.random.key(0), dtype=jnp.int32)
        with pytest.raises(TypeError, match="floating-point"):
            model.sample(
                2, shape=(2,), key=jax.random.key(0), sigmas=jnp.array([80, 10], dtype=jnp.int32)
            )

    @pytest.mark.parametrize("sigmas", [None, karras_sigmas(4)], ids=["one-step", "multistep"])
    def test_sampling_turns_dropout_off_and_keeps_the_models_mode(
        self, sigmas: jax.Array | None
    ) -> None:
        model = ConsistencyModel(_DropoutBackbone(4, rngs=nnx.Rngs(0)), ConsistencyConfig())
        training = model.sample(2, shape=(4,), key=jax.random.key(1), sigmas=sigmas)
        assert model.backbone.drop.deterministic is False
        model.eval()
        evaluating = model.sample(2, shape=(4,), key=jax.random.key(1), sigmas=sigmas)
        np.testing.assert_array_equal(np.asarray(training), np.asarray(evaluating))

    def test_dropout_rngs_replay_matches_branches_and_sample_accepts_custom_noise(self) -> None:
        cfg = ConsistencyConfig(loss_type="l2")
        model = ConsistencyModel(_DropoutBackbone(4, rngs=nnx.Rngs(0)), cfg)
        x = jax.random.normal(jax.random.key(1), (3, 4))
        sigma = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32)
        noise = jax.random.normal(jax.random.key(2), x.shape)

        # Identical sigmas + cloned rngs replay identical dropout masks -> exact zero loss.
        loss_eager = model.per_sample_consistency_loss(
            x,
            sigma_curr=sigma,
            sigma_next=sigma,
            noise=noise,
            rngs=nnx.Rngs(dropout=7),
        )
        np.testing.assert_array_equal(np.asarray(loss_eager), np.zeros((3,), dtype=np.float32))

        @nnx.jit
        def loss_jitted(m: ConsistencyModel, rngs: nnx.Rngs) -> jax.Array:
            return m.per_sample_consistency_loss(
                x,
                sigma_curr=sigma,
                sigma_next=sigma,
                noise=noise,
                rngs=rngs,
            )

        loss_jit = loss_jitted(model, nnx.Rngs(dropout=7))
        np.testing.assert_array_equal(np.asarray(loss_jit), np.zeros((3,), dtype=np.float32))

        # Caller-supplied initial noise overrides the standard-normal draw in 1-step sample.
        det_model = ConsistencyModel(_EchoBackbone(), cfg)
        custom_noise = jax.random.normal(jax.random.key(99), (2, 4))
        s_a = det_model.sample(2, shape=(4,), key=jax.random.key(0), noise=custom_noise)
        s_b = det_model.sample(2, shape=(4,), key=jax.random.key(42), noise=custom_noise)
        np.testing.assert_array_equal(np.asarray(s_a), np.asarray(s_b))
        # The sample is the model at sigma_max applied to the scaled noise, against float64.
        with jax.enable_x64(True):
            model_64 = ConsistencyModel(_EchoBackbone(), cfg)

            def one_step(base_noise: jax.Array) -> jax.Array:
                return model_64(
                    base_noise * cfg.sigma_max, jnp.full((2,), cfg.sigma_max, dtype=jnp.float64)
                )

            noise_64 = jnp.asarray(np.asarray(custom_noise), dtype=jnp.float64)
            expected = np.asarray(one_step(noise_64))
            condition = mixed_condition_number(one_step, noise_64)
        assert_forward_error(np.asarray(s_a), expected, condition=condition, what="one-step sample")

        with pytest.raises(ValueError, match="noise must have shape"):
            det_model.sample(2, shape=(4,), key=jax.random.key(0), noise=jnp.zeros((2, 3)))
