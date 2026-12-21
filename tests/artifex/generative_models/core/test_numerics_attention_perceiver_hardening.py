"""Hardening tests for SDE/ODE strict dtypes, chunked broadcast attention, and Perceiver/DiT norms."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.layers.attention_backend import (
    AttentionBackend,
    select_attention_backend,
)
from artifex.generative_models.core.layers.flash_attention import (
    chunked_dot_product_attention,
    ChunkedAttentionConfig,
    FlashMultiHeadAttention,
)
from artifex.generative_models.core.layers.transformers import TransformerEncoderBlock
from artifex.generative_models.core.sampling.ode import (
    euler_step,
    gauss_legendre2_step,
    midpoint_step,
    ode_sampling,
    ralston3_step,
    rk4_step,
)
from artifex.generative_models.core.sampling.sde import (
    euler_maruyama_step,
    milstein_step,
    sde_sampling,
)
from artifex.generative_models.models.backbones.dit import DiffusionTransformer, DiTBlock
from artifex.generative_models.models.backbones.perceiver import (
    Perceiver,
    PerceiverConfig,
    PerceiverCrossAttentionBlock,
    PerceiverCrossAttentionConfig,
    PerceiverResampler,
    PerceiverResamplerConfig,
)


class TestSdeAndOdeStrictDtypeAndScan:
    """SDE/ODE steppers and samplers preserve input dtype under strict dtype promotion."""

    @pytest.mark.parametrize("method", ["euler_maruyama", "milstein"])
    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.bfloat16])
    def test_sde_sampling_preserves_dtype_under_strict_promotion(
        self, method: str, dtype: jnp.dtype
    ) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            init = jnp.array([1.0, -0.5], dtype=dtype)
            zero = jnp.asarray(0.1, dtype=dtype)
            drift = lambda x, t: -x * (jnp.ones((), dtype=dtype) + t)
            diffusion = lambda x, _t: zero * (jnp.ones((), dtype=dtype) + jnp.abs(x))
            traj, times = sde_sampling(
                drift,
                diffusion,
                init,
                (0.0, 0.5),
                key=jax.random.key(7),
                n_steps=8,
                method=method,  # type: ignore[arg-type]
                return_trajectory=True,
            )
            assert traj.dtype == dtype
            assert times.dtype == dtype
            assert traj.shape == (9, 2)
            assert bool(jnp.all(jnp.isfinite(traj)))

            step_em = euler_maruyama_step(
                init, jnp.asarray(0.0, dtype=dtype), 0.05, drift, diffusion, key=jax.random.key(1)
            )
            step_mil = milstein_step(
                init, jnp.asarray(0.0, dtype=dtype), 0.05, drift, diffusion, key=jax.random.key(2)
            )
            assert step_em.dtype == dtype
            assert step_mil.dtype == dtype

    @pytest.mark.parametrize("method", ["euler", "midpoint", "rk4"])
    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.bfloat16])
    def test_ode_sampling_scan_preserves_dtype_under_strict_promotion(
        self, method: str, dtype: jnp.dtype
    ) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            init = jnp.array([[1.0, 0.0]], dtype=dtype)
            vf = lambda x, _t: jnp.stack([-x[:, 1], x[:, 0]], axis=-1)
            traj, times = ode_sampling(
                vf,
                init,
                (0.0, 0.5),
                method=method,  # type: ignore[arg-type]
                n_steps=16,
                return_trajectory=True,
            )
            assert traj.dtype == dtype
            assert times.dtype == dtype
            assert traj.shape == (17, 1, 2)
            assert times.shape == (17,)
            if dtype == jnp.float64 and method == "rk4":
                # Exact discrete RK4 stability polynomial R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24
                # at z = i * (0.5 / 16) for the linear rotation ODE dx/dt = [[-0, -1], [1, 0]] x.
                z = 1j * (0.5 / 16.0)
                r_z = 1.0 + z + (z**2) / 2.0 + (z**3) / 6.0 + (z**4) / 24.0
                exact_rk4_complex = r_z**16
                exact_rk4 = np.array(
                    [[exact_rk4_complex.real, exact_rk4_complex.imag]], dtype=np.float64
                )
                assert_forward_error(
                    traj[-1],
                    exact_rk4,
                    condition=1.0,
                    what="float64 RK4 scan vs exact R(ih)^16",
                )

    def test_all_pytree_ode_steppers_trace_under_strict_promotion(self) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            state = {
                "a": jnp.array([1.0, -2.0], dtype=jnp.float64),
                "b": jnp.array([0.5], dtype=jnp.float32),
            }
            vf = lambda s, _t: {"a": -s["a"], "b": -s["b"]}
            for stepper in (
                euler_step,
                midpoint_step,
                ralston3_step,
                rk4_step,
                gauss_legendre2_step,
            ):
                out = stepper(state, 0.0, 0.05, vf)
                assert out["a"].dtype == jnp.float64
                assert out["b"].dtype == jnp.float32


class TestChunkedAttentionBroadcastAndBackendDispatch:
    """Chunked attention preserves size-1 broadcast axes, guards masked bias NaNs, and honors XLA."""

    def test_broadcast_bias_and_mask_avoid_bhqs_materialization_and_match_float64(self) -> None:
        # Shape (B=2, Q=64, H=4, D=16), S=64 with (1, 1, 1, S) quadrature log-weight bias
        # and (B, 1, 1, S) padding mask.
        key = jax.random.key(11)
        k1, k2, k3, k4 = jax.random.split(key, 4)
        q = jax.random.normal(k1, (2, 37, 4, 16), dtype=jnp.float32)
        k = jax.random.normal(k2, (2, 41, 4, 16), dtype=jnp.float32)
        v = jax.random.normal(k3, (2, 41, 4, 16), dtype=jnp.float32)
        bias = jax.random.normal(k4, (1, 1, 1, 41), dtype=jnp.float32) * 0.25
        mask = (jnp.arange(41)[None, :] < jnp.array([[35], [29]]))[:, None, None, :]

        cfg = ChunkedAttentionConfig(query_chunk_size=16, key_chunk_size=16)
        out = chunked_dot_product_attention((q, k, v), bias=bias, mask=mask, config=cfg)

        with jax.enable_x64(True):
            q64 = q.astype(jnp.float64) / math.sqrt(16.0)
            k64 = k.astype(jnp.float64)
            v64 = v.astype(jnp.float64)
            b64 = bias.astype(jnp.float64)

            def _dense_attn(
                qa: jax.Array, ka: jax.Array, va: jax.Array, ba: jax.Array
            ) -> jax.Array:
                logits = jnp.einsum("bqhd,bkhd->bhqk", qa, ka) + ba
                logits = jnp.where(mask, logits, -1e30)
                weights = jax.nn.softmax(logits, axis=-1)
                weights = jnp.where(mask, weights, 0.0)
                return jnp.einsum("bhqk,bkhd->bqhd", weights, va)

            ref64 = _dense_attn(q64, k64, v64, b64)
            # Exact Gohberg-Koltracht mixed condition number m(f, (q, k, v, b)) per (b, h) slice.
            num = 0.0
            for bi in range(q64.shape[0]):
                for hi in range(q64.shape[2]):
                    q_sl = q64[bi, :, hi, :]
                    k_sl = k64[bi, :, hi, :]
                    v_sl = v64[bi, :, hi, :]
                    b_sl = b64[0, 0, 0, :]
                    m_sl = mask[bi, 0, 0, :]

                    def _slice_fn(
                        qs: jax.Array,
                        ks: jax.Array,
                        vs: jax.Array,
                        bs: jax.Array,
                        ms: jax.Array = m_sl,
                    ) -> jax.Array:
                        lg = qs @ ks.T + bs[None, :]
                        lg = jnp.where(ms[None, :], lg, -1e30)
                        wt = jnp.where(ms[None, :], jax.nn.softmax(lg, axis=-1), 0.0)
                        return wt @ vs

                    j_q, j_k, j_v, j_b = jax.jacfwd(_slice_fn, argnums=(0, 1, 2, 3))(
                        q_sl, k_sl, v_sl, b_sl
                    )
                    num += float(
                        jnp.sum(jnp.abs(j_q) * jnp.abs(q_sl)[None, None, :, :])
                        + jnp.sum(jnp.abs(j_k) * jnp.abs(k_sl)[None, None, :, :])
                        + jnp.sum(jnp.abs(j_v) * jnp.abs(v_sl)[None, None, :, :])
                        + jnp.sum(jnp.abs(j_b) * jnp.abs(b_sl)[None, None, :])
                    )
            m_cond = max(1.0, num / float(jnp.sum(jnp.abs(ref64))))

        assert_forward_error(
            out,
            np.asarray(ref64, dtype=np.float64),
            condition=m_cond,
            what="chunked attention with (1,1,1,S) bias and (B,1,1,S) mask",
        )

        # Verify large-sequence broadcast bias does not materialize O(B*H*Q*S) in HLO.
        q_big = jax.ShapeDtypeStruct((2, 256, 8, 16), jnp.float32)
        k_big = jax.ShapeDtypeStruct((2, 256, 8, 16), jnp.float32)
        v_big = jax.ShapeDtypeStruct((2, 256, 8, 16), jnp.float32)
        b_big = jax.ShapeDtypeStruct((1, 1, 1, 256), jnp.float32)
        m_big = jax.ShapeDtypeStruct((2, 1, 1, 256), jnp.bool_)
        ma = (
            jax.jit(
                lambda qa, ka, va, ba, ma_in: chunked_dot_product_attention(
                    (qa, ka, va), bias=ba, mask=ma_in, config=cfg
                )
            )
            .lower(q_big, k_big, v_big, b_big, m_big)
            .compile()
            .memory_analysis()
        )
        assert ma is not None
        # A single dense (2, 8, 256, 256) float32 tensor is 4 MiB; broadcast-tiled stays well under.
        dense_bhqs_bytes = 2 * 8 * 256 * 256 * 4
        assert ma.temp_size_in_bytes < dense_bhqs_bytes // 2

    def test_masked_nan_and_neg_inf_in_bias_have_finite_output_and_zero_grad(self) -> None:
        key = jax.random.key(21)
        k1, k2, k3 = jax.random.split(key, 3)
        q = jax.random.normal(k1, (2, 10, 2, 8), dtype=jnp.float32)
        k = jax.random.normal(k2, (2, 12, 2, 8), dtype=jnp.float32)
        v = jax.random.normal(k3, (2, 12, 2, 8), dtype=jnp.float32)
        mask = (jnp.arange(12)[None, :] < 8)[:, None, None, :]
        bias = jnp.zeros((1, 1, 1, 12), dtype=jnp.float32)
        bias = bias.at[..., 8].set(jnp.nan).at[..., 9].set(-jnp.inf).at[..., 10].set(jnp.inf)

        cfg = ChunkedAttentionConfig(query_chunk_size=4, key_chunk_size=4)

        def loss_fn(qa: jax.Array, ka: jax.Array, va: jax.Array, ba: jax.Array) -> jax.Array:
            out = chunked_dot_product_attention((qa, ka, va), bias=ba, mask=mask, config=cfg)
            return jnp.mean(out**2)

        val, (gq, gk, gv, gb) = jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3))(q, k, v, bias)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(gq)))
        assert bool(jnp.all(jnp.isfinite(gk)))
        assert bool(jnp.all(jnp.isfinite(gv)))
        assert bool(jnp.all(jnp.isfinite(gb)))
        np.testing.assert_array_equal(np.asarray(gb[..., 8:]), np.zeros((1, 1, 1, 4)))

    def test_select_attention_backend_honors_chunked_and_explicit_precision_over_cudnn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert (
            select_attention_backend(
                dtype=jnp.bfloat16,
                head_dim=64,
                device_kind="gpu",
                compute_capability=(9, 0),
                deterministic=True,
                dropout_rate=0.0,
                sow_weights=False,
                use_chunked=True,
            )
            is AttentionBackend.XLA
        )
        assert (
            select_attention_backend(
                dtype=jnp.bfloat16,
                head_dim=64,
                device_kind="gpu",
                compute_capability=(9, 0),
                deterministic=True,
                dropout_rate=0.0,
                sow_weights=False,
                has_explicit_precision=True,
            )
            is AttentionBackend.XLA
        )

        # FlashMultiHeadAttention.resolve_backend must agree with dispatch when precision is set.
        monkeypatch.setattr(
            "artifex.generative_models.core.layers.flash_attention.local_device_profile",
            lambda: ("gpu", (9, 0)),
        )
        mha_high = FlashMultiHeadAttention(
            num_heads=4,
            in_features=64,
            dtype=jnp.bfloat16,
            decode=False,
            precision=jax.lax.Precision.HIGHEST,
            rngs=nnx.Rngs(0),
        )
        assert mha_high.resolve_backend(deterministic=True, sow_weights=False) is (
            AttentionBackend.XLA
        )


class TestPerceiverDiTAndTransformerHardening:
    """Pre-norm/proj NaN masking, non-fast-variance LayerNorm stability, and normalize_qk."""

    @pytest.mark.parametrize("attend_to_latents", [False, True])
    def test_perceiver_resampler_blocks_masked_nan_before_proj_and_norm(
        self, attend_to_latents: bool
    ) -> None:
        resampler = PerceiverResampler(
            PerceiverResamplerConfig(
                latent_dim=16,
                context_dim=12,
                depth=1,
                num_heads=4,
                attend_to_latents=attend_to_latents,
                normalize_qk=True,
            ),
            rngs=nnx.Rngs(5),
        )
        latents = jax.random.normal(jax.random.key(0), (2, 4, 16))
        ctx = jax.random.normal(jax.random.key(1), (2, 6, 12))
        ctx = ctx.at[:, 4:, :].set(jnp.nan)
        mask = jnp.array([[True, True, True, True, False, False]] * 2)

        def loss_fn(m: PerceiverResampler, lat: jax.Array, c: jax.Array) -> jax.Array:
            return jnp.mean(m(lat, c, context_mask=mask) ** 2)

        loss, (grads_m, grad_lat, grad_ctx) = nnx.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            resampler, latents, ctx
        )
        assert bool(jnp.isfinite(loss))
        assert bool(jnp.all(jnp.isfinite(grad_lat)))
        assert bool(jnp.all(jnp.isfinite(grad_ctx)))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads_m))
        np.testing.assert_array_equal(np.asarray(grad_ctx[:, 4:, :]), np.zeros((2, 2, 12)))

    def test_large_offset_inputs_remain_stable_with_exact_layer_norm_variance(self) -> None:
        offset = 1.0e4
        q = offset + jax.random.normal(jax.random.key(0), (2, 4, 16), dtype=jnp.float32) * 0.1
        c = offset + jax.random.normal(jax.random.key(1), (2, 6, 16), dtype=jnp.float32) * 0.1
        cond = jax.random.normal(jax.random.key(2), (2, 16), dtype=jnp.float32)

        perceiver_block = PerceiverCrossAttentionBlock(
            PerceiverCrossAttentionConfig(
                query_dim=16, context_dim=16, num_heads=4, normalize_qk=True
            ),
            rngs=nnx.Rngs(1),
        )
        dit_block = DiTBlock(hidden_size=16, num_heads=4, normalize_qk=True, rngs=nnx.Rngs(2))
        enc_block = TransformerEncoderBlock(
            hidden_dim=16, num_heads=4, normalize_qk=True, rngs=nnx.Rngs(3)
        )

        assert perceiver_block.query_norm.use_fast_variance is False
        assert perceiver_block.context_norm.use_fast_variance is False
        assert dit_block.norm1.use_fast_variance is False
        assert dit_block.norm2.use_fast_variance is False
        assert enc_block.norm1.use_fast_variance is False
        assert enc_block.norm2.use_fast_variance is False

        for name, fn in [
            ("perceiver", lambda x: jnp.mean(perceiver_block(x, c) ** 2)),
            ("dit", lambda x: jnp.mean(dit_block(x, cond, deterministic=True) ** 2)),
            ("encoder", lambda x: jnp.mean(enc_block(x) ** 2)),
        ]:
            val, grad = jax.value_and_grad(fn)(q)
            assert bool(jnp.isfinite(val)), f"{name} produced non-finite value on offset 1e4"
            assert bool(jnp.all(jnp.isfinite(grad))), f"{name} produced non-finite grad"

    def test_perceiver_and_dit_forward_normalize_qk(self) -> None:
        perceiver = Perceiver(
            PerceiverConfig(
                input_dim=12,
                latent_dim=16,
                num_latents=4,
                num_heads=4,
                processor_depth=1,
                query_dim=8,
                normalize_qk=True,
            ),
            rngs=nnx.Rngs(10),
        )
        assert perceiver.encoder.layers[0].cross_attn.normalize_qk is True
        assert perceiver.processor is not None
        assert perceiver.processor.layers[0].attention.normalize_qk is True
        assert perceiver.decoder is not None
        assert perceiver.decoder.cross_attn.normalize_qk is True

        dit = DiffusionTransformer(
            img_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=16,
            depth=1,
            num_heads=4,
            normalize_qk=True,
            rngs=nnx.Rngs(11),
        )
        assert dit.blocks[0].attn.normalize_qk is True
        assert dit.final_layer.norm_final.use_fast_variance is False
