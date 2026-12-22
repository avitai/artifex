"""Tests for IterativePolicyAdapter Flow-GRPO SDE window and Dr.GRPO advantages in GRPOTrainer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import FlowMatchingConfig
from artifex.generative_models.models.flow import FlowMatchingModel
from artifex.generative_models.training.rl import (
    flow_sde_step_mean_std,
    FlowGRPOPolicyAdapter,
    FlowSDERolloutConfig,
    GeneratedBatch,
    GeneratedSequenceBatch,
    GroupRolloutBatch,
    GRPOConfig,
    GRPOTrainer,
    IterativeGenerationBatch,
    IterativePolicyAdapter,
    rollout_flow_grpo_window,
    SequencePolicyAdapter,
    SequenceRolloutBatch,
    validate_flow_sde_window,
)
from artifex.generative_models.training.rl.flow_rollout import gaussian_transition_log_prob


class _SmallFlowNet(nnx.Module):
    """Compact conditional velocity network for Flow-GRPO tests."""

    def __init__(self, dim: int = 3, cond_dim: int = 2, *, rngs: nnx.Rngs) -> None:
        self.x_proj = nnx.Linear(dim, 12, rngs=rngs)
        self.t_proj = nnx.Linear(1, 12, rngs=rngs)
        self.c_proj = nnx.Linear(cond_dim, 12, rngs=rngs)
        self.out_proj = nnx.Linear(12, dim, rngs=rngs)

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


class _TinySequenceNet(nnx.Module):
    """Minimal autoregressive logits model for adapter-mismatch refusal tests."""

    def __init__(self, vocab_size: int = 6, *, rngs: nnx.Rngs) -> None:
        self.embed = nnx.Embed(vocab_size, 8, rngs=rngs)
        self.head = nnx.Linear(8, vocab_size, rngs=rngs)

    def __call__(self, tokens: jax.Array) -> jax.Array:
        return self.head(self.embed(tokens))


class TestGRPOAdvantageEstimators:
    """Verify Dr.GRPO mean-centered advantages and zero-variance group masking."""

    def test_grpo_config_validates_advantage_estimator(self) -> None:
        """Invalid advantage_estimator or negative zero_variance_atol raises ValueError."""
        with pytest.raises(ValueError, match="advantage_estimator"):
            GRPOConfig(
                advantage_estimator="gae",  # type: ignore[arg-type]  # intentional invalid literal to verify runtime ValueError
            )
        with pytest.raises(ValueError, match="zero_variance_atol"):
            GRPOConfig(zero_variance_atol=-1e-5)
        with pytest.raises(ValueError, match="max_horizon"):
            GRPOConfig(max_horizon=0)

    def test_drgrpo_centers_without_std_division_and_zeros_tied_groups(self) -> None:
        """Dr.GRPO computes unbiased mean-centered group advantages and zeros zero-var groups."""
        model = _SmallFlowNet(rngs=nnx.Rngs(0))
        opt = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = GRPOTrainer(
            model,
            opt,
            GRPOConfig(
                num_generations=4,
                entropy_coeff=0.0,
                advantage_estimator="drgrpo",
                skip_zero_variance_groups=True,
            ),
            policy_adapter=FlowGRPOPolicyAdapter(model),
        )

        rewards = jnp.array([-2.5, -0.5, 1.5, 3.5, 10.0, 10.0, 10.0, 10.0], dtype=jnp.float32)
        adv = trainer.normalize_group_rewards(rewards, group_size=4)
        with jax.enable_x64(True):
            r0_64 = rewards[:4].astype(jnp.float64)
            center_fn = lambda r: r - jnp.mean(r)
            ref0_64 = center_fn(r0_64)
            kappa = mixed_condition_number(center_fn, r0_64)
        assert_forward_error(adv[:4], ref0_64, condition=kappa, what="Dr.GRPO active group")
        # Active-group mask selects exact IEEE-754 zeros for constant tied groups.
        assert jnp.array_equal(adv[4:], jnp.zeros((4,), dtype=jnp.float32))

    def test_standard_grpo_zeros_tied_groups_without_noise_amplification(self) -> None:
        """Standard GRPO with skip_zero_variance_groups=True maps constant groups to exact 0."""
        model = _SmallFlowNet(rngs=nnx.Rngs(0))
        opt = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = GRPOTrainer(
            model,
            opt,
            GRPOConfig(
                num_generations=3,
                entropy_coeff=0.0,
                advantage_estimator="grpo",
                skip_zero_variance_groups=True,
            ),
            policy_adapter=FlowGRPOPolicyAdapter(model),
        )
        rewards = jnp.array([4.0, 4.0, 4.0, 1.0, 2.0, 3.0], dtype=jnp.float32)
        adv = trainer.normalize_group_rewards(rewards, group_size=3)
        # Active-group mask selects exact IEEE-754 zeros for tied group 0.
        assert jnp.array_equal(adv[:3], jnp.zeros((3,), dtype=jnp.float32))
        with jax.enable_x64(True):
            r1_64 = rewards[3:].astype(jnp.float64)
            norm_fn = lambda r: (r - jnp.mean(r)) / (jnp.std(r) + 1e-8)
            ref1_64 = norm_fn(r1_64)
            kappa = mixed_condition_number(norm_fn, r1_64)
        assert_forward_error(adv[3:], ref1_64, condition=kappa, what="GRPO active group")
        # Antisymmetric centered inputs [-1.0, 0.0, 1.0] yield (-a + 0.0) + a == 0.0 in IEEE-754.
        assert float(jnp.mean(adv[3:])) == 0.0
        assert adv[5] > 0.0 > adv[3]

    def test_drgrpo_sequence_loss_uses_constant_horizon_normalization(self) -> None:
        """Dr.GRPO normalizes sequence surrogate loss by batch_size * max_action_len instead of sum(mask)."""
        seq_model = _TinySequenceNet(vocab_size=6, rngs=nnx.Rngs(9))
        opt = nnx.Optimizer(seq_model, optax.adam(1e-3), wrt=nnx.Param)
        tokens = jnp.array([[1, 2, 3, 4, 5], [1, 3, 2, 0, 0]], dtype=jnp.int32)
        # Action slots correspond to positions 1..4 (shape (2, 4) -> 8 total slots, 5 active tokens)
        resp_mask = jnp.array(
            [[0.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0]],
            dtype=jnp.float32,
        )
        adapter = SequencePolicyAdapter(seq_model)
        seq_batch = GeneratedSequenceBatch(
            generation=GeneratedBatch(
                outputs=tokens,
                rewards=jnp.array([2.0, -2.0], dtype=jnp.float32),
            ),
            response_mask=resp_mask,
        )
        placeholder_rollout = SequenceRolloutBatch(
            sequence_batch=seq_batch,
            old_log_probs=jnp.zeros((2, 4), dtype=jnp.float32),
        )
        current_lps = adapter.action_log_probs(placeholder_rollout)
        rollout = SequenceRolloutBatch(
            sequence_batch=seq_batch,
            old_log_probs=current_lps,
        )
        grouped = GroupRolloutBatch(rollout=rollout, group_size=2)

        trainer_dr = GRPOTrainer(
            seq_model,
            opt,
            GRPOConfig(
                num_generations=2,
                advantage_estimator="drgrpo",
                beta=0.0,
                entropy_coeff=0.0,
            ),
        )
        loss_dr, _ = trainer_dr.compute_loss(grouped)

        # At ratio == 1.0, centered advantages are [+2.0, -2.0]:
        # row 0 has 4 active tokens (+2.0 each -> +8.0), row 1 has 1 active token (-2.0) -> sum = +6.0.
        # Constant-horizon Dr.GRPO divides -sum by 2 * 4 = 8 -> -6.0 / 8.0 = -0.75 (vs -6.0 / 5.0 = -1.2).
        with jax.enable_x64(True):
            rewards_64 = jnp.array([2.0, -2.0], dtype=jnp.float64)
            mask_64 = rollout.action_mask.astype(jnp.float64)

            def _dr_ref(r_in: jax.Array, m_in: jax.Array) -> jax.Array:
                adv_64 = (r_in - jnp.mean(r_in))[:, None] * m_in
                return -jnp.sum(adv_64 * m_in) / 8.0

            ref_64 = np.asarray(_dr_ref(rewards_64, mask_64))
            kappa = mixed_condition_number(_dr_ref, rewards_64, mask_64)

        assert_forward_error(loss_dr, ref_64, condition=kappa, what="Dr.GRPO constant-horizon loss")

        # Configured max_horizon=8 normalizes by batch_size * max_horizon = 2 * 8 = 16 across padded batches:
        trainer_dr_h8 = GRPOTrainer(
            seq_model,
            opt,
            GRPOConfig(
                num_generations=2,
                advantage_estimator="drgrpo",
                max_horizon=8,
                beta=0.0,
                entropy_coeff=0.0,
            ),
        )
        loss_dr_h8, _ = trainer_dr_h8.compute_loss(grouped)
        assert_forward_error(
            loss_dr_h8,
            0.5 * ref_64,
            condition=kappa,
            what="Dr.GRPO explicit max_horizon=8 loss",
        )


class TestFlowGRPOSDEWindowAndTrainer:
    """Verify Flow-GRPO score-corrected SDE transitions, window guard, and GRPOTrainer updates."""

    def test_sde_mean_reduces_to_euler_at_zero_noise_and_guards_drift_inversion(self) -> None:
        """At noise_level=0 SDE mean matches Euler; excessive early-step noise raises ValueError."""
        x_k = jax.random.normal(jax.random.key(1), (4, 3), dtype=jnp.float32)
        v_k = jax.random.normal(jax.random.key(2), (4, 3), dtype=jnp.float32)
        t_k = jnp.full((4,), 0.4, dtype=jnp.float32)
        dt_k = jnp.asarray(0.1, dtype=jnp.float32)

        mean_0, std_0 = flow_sde_step_mean_std(
            x_k,
            v_k,
            t_k,
            dt_k,
            noise_level=0.0,
        )
        with jax.enable_x64(True):
            x_64 = x_k.astype(jnp.float64)
            v_64 = v_k.astype(jnp.float64)
            dt_64 = dt_k.astype(jnp.float64)
            euler_fn = lambda x, v, dt: x + dt * v
            ref_64 = euler_fn(x_64, v_64, dt_64)
            kappa = mixed_condition_number(euler_fn, x_64, v_64, dt_64)
        assert_forward_error(
            mean_0,
            ref_64,
            condition=kappa,
            what="Flow-GRPO zero-noise Euler limit",
        )
        assert jnp.all(std_0 == jnp.float32(0.0))

        # Published Flow-GRPO SDE step recurrence (Liu et al., 2025, arXiv:2505.05470):
        # On a 10-step uniform grid [0, 0.1, ..., 1.0], sigmas = 1 - t has sigmas[1] = 0.9,
        # so at step 0 (t=0, sigma=1) std_dev_t = 0.7 * sqrt(1 / (1 - 0.9)) and std = 0.700.
        grid10 = jnp.linspace(0.0, 1.0, 11, dtype=jnp.float32)
        sigmas10 = 1.0 - grid10
        sigma_max = sigmas10[1]
        x_next = jax.random.normal(jax.random.key(3), (4, 3), dtype=jnp.float32)
        for step_idx in range(10):
            t_step = grid10[step_idx]
            dt_step = grid10[step_idx + 1] - t_step
            mean_k, std_k = flow_sde_step_mean_std(x_k, v_k, t_step, dt_step, noise_level=0.7)
            lp_k = gaussian_transition_log_prob(x_next, mean_k, std_k)
            with jax.enable_x64(True):
                x64 = x_k.astype(jnp.float64)
                v64 = v_k.astype(jnp.float64)
                xn64 = x_next.astype(jnp.float64)
                sig64 = jnp.float64(1.0) - t_step.astype(jnp.float64)
                dt64 = dt_step.astype(jnp.float64)
                smax64 = sigma_max.astype(jnp.float64)

                def _ref_mean_fn(
                    xin: jax.Array,
                    vin: jax.Array,
                    sin: jax.Array,
                    dtin: jax.Array,
                    smax_in: jax.Array = smax64,
                ) -> jax.Array:
                    s_den = jnp.where(sin >= 1.0, smax_in, sin)
                    g_ref = 0.7 * jnp.sqrt(sin / (1.0 - s_den))
                    return (
                        xin * (1.0 - (g_ref**2) * dtin / (2.0 * sin))
                        + vin * (1.0 + (g_ref**2) * (1.0 - sin) / (2.0 * sin)) * dtin
                    )

                def _ref_lp_fn(
                    xnin: jax.Array,
                    xin: jax.Array,
                    vin: jax.Array,
                    sin: jax.Array = sig64,
                    dtin: jax.Array = dt64,
                    smax_in: jax.Array = smax64,
                ) -> jax.Array:
                    mu_ref = _ref_mean_fn(xin, vin, sin, dtin, smax_in)
                    s_den = jnp.where(sin >= 1.0, smax_in, sin)
                    sd_ref = 0.7 * jnp.sqrt(sin / (1.0 - s_den)) * jnp.sqrt(dtin)
                    z_ref = (xnin - mu_ref) / sd_ref
                    return jnp.mean(
                        -0.5 * jnp.square(z_ref) - jnp.log(sd_ref) - 0.5 * jnp.log(2.0 * jnp.pi),
                        axis=-1,
                    )

                ref_mean_64 = _ref_mean_fn(x64, v64, sig64, dt64)
                kappa_mean = mixed_condition_number(_ref_mean_fn, x64, v64, sig64, dt64)
                s_den64 = jnp.where(sig64 >= 1.0, smax64, sig64)
                ref_std_64 = jnp.broadcast_to(
                    0.7 * jnp.sqrt(sig64 / (1.0 - s_den64)) * jnp.sqrt(dt64),
                    x64.shape,
                )
                ref_lp_64 = _ref_lp_fn(xn64, x64, v64)
                kappa_lp = mixed_condition_number(_ref_lp_fn, xn64, x64, v64)
            assert_forward_error(
                mean_k,
                ref_mean_64,
                condition=kappa_mean,
                what=f"Flow-GRPO SDE step-{step_idx} mean",
            )
            assert_forward_error(
                std_k,
                ref_std_64,
                condition=2.0,
                what=f"Flow-GRPO SDE step-{step_idx} std",
            )
            assert_forward_error(
                lp_k,
                ref_lp_64,
                condition=kappa_lp,
                what=f"Flow-GRPO SDE step-{step_idx} log_prob",
            )
            if step_idx == 0:
                assert_forward_error(
                    std_k[0, 0],
                    np.float64(0.7),
                    condition=1.0,
                    what="step-0 std == 0.700 on 10-step uniform grid",
                )

        # Windows starting at index 0 are valid at noise_level=0.7 (min coef = 0.755):
        min_coef = validate_flow_sde_window(grid10, (0, 1), noise_level=0.7)
        assert min_coef > 0.75

        with pytest.raises(ValueError, match="inverts state"):
            validate_flow_sde_window(grid10, (0, 1), noise_level=2.0)

        # Traced schedule under jax.jit also fails at runtime when an active SDE step inverts state:
        tiny_model = _SmallFlowNet(dim=3, cond_dim=2, rngs=nnx.Rngs(5))
        jit_rollout = jax.jit(
            lambda g: (
                rollout_flow_grpo_window(
                    tiny_model,
                    jnp.ones((2, 3), dtype=jnp.float32),
                    g,
                    rngs=nnx.Rngs(6),
                    config=FlowSDERolloutConfig(
                        sde_step_mask=jnp.array([False, True]),
                        noise_level=2.0,
                    ),
                ).generation.outputs
            )
        )
        valid_out = jit_rollout(jnp.array([0.0, 0.85, 1.0], dtype=jnp.float32))
        assert valid_out.shape == (2, 3)
        with pytest.raises((jax.errors.JaxRuntimeError, ValueError), match="Flow-GRPO time_grid"):
            jit_rollout(jnp.array([0.0, 0.05, 1.0], dtype=jnp.float32)).block_until_ready()

    def _build_grouped_flow_rollout(
        self,
        model: FlowMatchingModel,
        *,
        noise_level: float = 0.6,
    ) -> GroupRolloutBatch[IterativeGenerationBatch]:
        base_cond = jax.random.normal(jax.random.key(21), (2, 2))
        cond = jnp.repeat(base_cond, repeats=3, axis=0)
        x_init = jax.random.normal(jax.random.key(22), (6, 3))
        time_grid = jnp.linspace(0.0, 1.0, 7, dtype=jnp.float32)
        sde_mask = jnp.array([False, False, True, True, False, False])

        iter_batch = rollout_flow_grpo_window(
            model,
            x_init,
            time_grid,
            rngs=nnx.Rngs(default=jax.random.key(33)),
            config=FlowSDERolloutConfig(
                sde_step_mask=sde_mask,
                noise_level=noise_level,
                conditioning=cond,
            ),
        )
        target = jnp.array([1.0, -1.0, 0.5], dtype=jnp.float32)
        rewards = -jnp.sum(jnp.square(iter_batch.generation.outputs - target), axis=-1)
        scored_gen = GeneratedBatch(
            outputs=iter_batch.generation.outputs,
            conditioning=iter_batch.generation.conditioning,
            generation_metadata=iter_batch.generation.generation_metadata,
            rewards=rewards,
        )
        scored_iter = IterativeGenerationBatch(
            generation=scored_gen,
            step_indices=iter_batch.step_indices,
            transition_log_probs=iter_batch.transition_log_probs,
            trajectory_mask=iter_batch.trajectory_mask,
        )
        return GroupRolloutBatch(rollout=scored_iter, group_size=3)

    def test_partial_sde_window_auto_binds_reference_refuses_nonzero_entropy_and_skips_ode_steps(
        self,
    ) -> None:
        """GRPOTrainer auto-binds reference_model, refuses entropy_coeff != 0, and scores only window steps."""
        rngs = nnx.Rngs(default=jax.random.key(13))
        fm_cfg = FlowMatchingConfig(name="flow_grpo", input_shape=(3,), num_steps=6)
        policy_net = _SmallFlowNet(dim=3, cond_dim=2, rngs=rngs)
        model = FlowMatchingModel(fm_cfg, policy_net)
        ref_model = nnx.clone(model)

        grouped_batch = self._build_grouped_flow_rollout(model, noise_level=0.6)
        iter_batch = grouped_batch.rollout
        assert iter_batch.trajectory_mask is not None
        assert jnp.array_equal(
            iter_batch.trajectory_mask[0],
            jnp.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=jnp.float32),
        )

        adapter = FlowGRPOPolicyAdapter(model, noise_level=0.6)
        assert isinstance(adapter, IterativePolicyAdapter)

        opt = nnx.Optimizer(model, optax.adam(5e-3), wrt=nnx.Param)
        # Non-zero entropy_coeff (including GRPOConfig default 0.01) must fail fast with ValueError.
        with pytest.raises(ValueError, match="entropy_coeff=0.0"):
            GRPOTrainer(
                model,
                opt,
                GRPOConfig(num_generations=3),
                reference_model=ref_model,
                policy_adapter=adapter,
            )

        # Verify custom velocity_fn works consistently across rollout_flow_grpo_window and adapter,
        # and adapter calls velocity_fn ONLY on the 2 active stochastic steps out of 6 total steps!
        vel_calls = 0

        def _inc_vel_calls() -> None:
            nonlocal vel_calls
            vel_calls += 1

        def counting_vel(
            m: nnx.Module, x: jax.Array, t: jax.Array, cond: jax.Array | None
        ) -> jax.Array:
            jax.debug.callback(_inc_vel_calls)
            return 0.5 * m.velocity(x, t, conditioning=cond)

        custom_rollout = rollout_flow_grpo_window(
            model,
            jax.random.normal(jax.random.key(22), (6, 3)),
            jnp.linspace(0.0, 1.0, 7, dtype=jnp.float32),
            rngs=nnx.Rngs(default=jax.random.key(33)),
            config=FlowSDERolloutConfig(
                sde_step_mask=jnp.array([False, False, True, True, False, False]),
                noise_level=0.6,
                conditioning=grouped_batch.rollout.generation.conditioning,
                velocity_fn=counting_vel,
            ),
        )
        vel_calls = 0
        custom_adapter = FlowGRPOPolicyAdapter(model, noise_level=0.6, velocity_fn=counting_vel)
        recomputed_lps = custom_adapter.transition_log_probs(custom_rollout)
        assert vel_calls == 2
        assert custom_rollout.transition_log_probs is not None
        with jax.enable_x64(True):
            ref_custom_64 = custom_rollout.transition_log_probs.astype(jnp.float64)
        assert_forward_error(
            recomputed_lps,
            ref_custom_64,
            condition=1.0,
            what="velocity_fn parity between rollout and adapter",
        )

        trainer = GRPOTrainer(
            model,
            opt,
            GRPOConfig(
                num_generations=3,
                clip_param=0.2,
                beta=0.05,
                entropy_coeff=0.0,
                advantage_estimator="drgrpo",
            ),
            reference_model=ref_model,
            policy_adapter=adapter,
        )
        assert isinstance(trainer.reference_adapter, FlowGRPOPolicyAdapter)

        loss_init, metrics_init = trainer.compute_loss(grouped_batch)
        assert jnp.isfinite(loss_init)
        assert "entropy" not in metrics_init
        assert float(metrics_init["kl_penalty"]) == 0.0

        before_kernel = model.backbone.out_proj.kernel[...].copy()
        loss_step, _ = trainer.train_step(grouped_batch)
        after_kernel = model.backbone.out_proj.kernel[...]
        assert jnp.isfinite(loss_step)
        assert not jnp.allclose(before_kernel, after_kernel)

        # After parameter update policy != ref_model, proving auto-bound reference_model KL is active!
        _, metrics_after = trainer.compute_loss(grouped_batch)
        assert float(metrics_after["kl_penalty"]) > 0.0

    def test_mismatched_reference_adapter_raises_type_error(self) -> None:
        """Passing a SequencePolicyAdapter reference on iterative rollouts (or vice versa) raises TypeError."""
        rngs = nnx.Rngs(default=jax.random.key(41))
        fm_cfg = FlowMatchingConfig(name="flow_mismatch", input_shape=(3,), num_steps=6)
        model = FlowMatchingModel(fm_cfg, _SmallFlowNet(dim=3, cond_dim=2, rngs=rngs))
        seq_ref = _TinySequenceNet(rngs=rngs)

        opt_iter = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        with pytest.raises(TypeError, match="IterativePolicyAdapter"):
            GRPOTrainer(
                model,
                opt_iter,
                GRPOConfig(num_generations=3, entropy_coeff=0.0),
                policy_adapter=FlowGRPOPolicyAdapter(model, noise_level=0.6),
                reference_adapter=SequencePolicyAdapter(seq_ref),
            )

        seq_model = _TinySequenceNet(rngs=rngs)
        opt_seq = nnx.Optimizer(seq_model, optax.adam(1e-3), wrt=nnx.Param)
        seq_rollout = SequenceRolloutBatch(
            sequence_batch=GeneratedSequenceBatch(
                generation=GeneratedBatch(
                    outputs=jnp.array([[1, 2, 3], [1, 4, 2]], dtype=jnp.int32),
                    rewards=jnp.array([1.0, -1.0], dtype=jnp.float32),
                ),
                response_mask=jnp.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=jnp.float32),
            ),
            old_log_probs=jnp.zeros((2, 2), dtype=jnp.float32),
        )
        grouped_seq = GroupRolloutBatch(rollout=seq_rollout, group_size=2)
        bad_seq_trainer = GRPOTrainer(
            seq_model,
            opt_seq,
            GRPOConfig(num_generations=2),
            policy_adapter=SequencePolicyAdapter(seq_model),
            reference_adapter=FlowGRPOPolicyAdapter(model),
        )
        with pytest.raises(TypeError, match="SequenceRolloutPolicyAdapter reference_adapter"):
            bad_seq_trainer.compute_loss(grouped_seq)

    def test_tied_rewards_produce_exact_zero_gradient(self) -> None:
        """When all rewards are tied and policy == reference, iterative GRPO gives exact 0 gradient."""
        rngs = nnx.Rngs(default=jax.random.key(55))
        fm_cfg = FlowMatchingConfig(name="flow_tied_grad", input_shape=(3,), num_steps=6)
        model = FlowMatchingModel(fm_cfg, _SmallFlowNet(dim=3, cond_dim=2, rngs=rngs))
        ref_model = nnx.clone(model)

        grouped = self._build_grouped_flow_rollout(model, noise_level=0.6)
        tied_gen = GeneratedBatch(
            outputs=grouped.rollout.generation.outputs,
            conditioning=grouped.rollout.generation.conditioning,
            generation_metadata=grouped.rollout.generation.generation_metadata,
            rewards=jnp.full((6,), 1.25, dtype=jnp.float32),
        )
        tied_batch = GroupRolloutBatch(
            rollout=IterativeGenerationBatch(
                generation=tied_gen,
                step_indices=grouped.rollout.step_indices,
                transition_log_probs=grouped.rollout.transition_log_probs,
                trajectory_mask=grouped.rollout.trajectory_mask,
            ),
            group_size=3,
        )

        opt = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = GRPOTrainer(
            model,
            opt,
            GRPOConfig(num_generations=3, entropy_coeff=0.0),
            reference_model=ref_model,
            policy_adapter=FlowGRPOPolicyAdapter(model, noise_level=0.6),
        )
        grads = nnx.grad(lambda m, b: trainer.create_loss_fn()(m, b)[0])(model, tied_batch)
        for g_leaf in jax.tree.leaves(grads):
            assert jnp.array_equal(g_leaf, jnp.zeros_like(g_leaf))

    def test_flow_grpo_closed_form_gaussian_kl_is_dimension_invariant_and_matches_float64(
        self,
    ) -> None:
        """Closed-form Gaussian KL matches float64 and stays invariant across D in (1, 4, 64, 1024)."""
        fm_cfg = FlowMatchingConfig(name="flow_closed_kl", input_shape=(3,), num_steps=6)
        policy_model = FlowMatchingModel(
            fm_cfg,
            _SmallFlowNet(dim=3, cond_dim=2, rngs=nnx.Rngs(default=jax.random.key(61))),
        )
        ref_model = FlowMatchingModel(
            fm_cfg,
            _SmallFlowNet(dim=3, cond_dim=2, rngs=nnx.Rngs(default=jax.random.key(62))),
        )
        grouped = self._build_grouped_flow_rollout(policy_model, noise_level=0.6)
        opt = nnx.Optimizer(policy_model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = GRPOTrainer(
            policy_model,
            opt,
            GRPOConfig(num_generations=3, beta=0.5, entropy_coeff=0.0),
            reference_model=ref_model,
            policy_adapter=FlowGRPOPolicyAdapter(policy_model, noise_level=0.6),
        )
        _, metrics = trainer.compute_loss(grouped)

        meta = grouped.rollout.generation.generation_metadata
        assert meta is not None
        traj_32 = meta["trajectory_states"]
        grid_32 = meta["time_grid"]
        cond_32 = grouped.rollout.generation.conditioning

        means_p_32 = []
        means_q_32 = []
        stds_32 = []
        for k in (2, 3):
            xk = traj_32[:, k, :]
            tk = grid_32[:, k]
            dtk = grid_32[:, k + 1] - tk
            vp = policy_model.velocity(xk, tk, conditioning=cond_32)
            vq = ref_model.velocity(xk, tk, conditioning=cond_32)
            mp, sk = flow_sde_step_mean_std(xk, vp, tk, dtk, noise_level=0.6)
            mq, _ = flow_sde_step_mean_std(xk, vq, tk, dtk, noise_level=0.6)
            means_p_32.append(mp)
            means_q_32.append(mq)
            stds_32.append(sk)

        mp_stack = jnp.stack(means_p_32, axis=1)
        mq_stack = jnp.stack(means_q_32, axis=1)
        std_stack = jnp.stack(stds_32, axis=1)

        with jax.enable_x64(True):
            mp_64 = mp_stack.astype(jnp.float64)
            mq_64 = mq_stack.astype(jnp.float64)
            std_64 = std_stack.astype(jnp.float64)
            kl_fn = lambda mp_in, mq_in, s_in: 0.5 * jnp.mean(jnp.square((mp_in - mq_in) / s_in))
            ref_kl_64 = kl_fn(mp_64, mq_64, std_64)
            kappa_kl = mixed_condition_number(kl_fn, mp_64, mq_64, std_64)

        assert_forward_error(
            metrics["kl_penalty"],
            ref_kl_64,
            condition=kappa_kl,
            what="closed-form Flow-GRPO Gaussian KL",
        )

        # Dimension invariance across D in (1, 4, 64, 1024) for a constant velocity offset delta_v = 0.25:
        class _ConstVelNet(nnx.Module):
            def __init__(self, val: float) -> None:
                self.val = nnx.Param(jnp.asarray(val, dtype=jnp.float32))

            def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
                del t
                return jnp.broadcast_to(self.val[...], x.shape)

        kls_by_dim: list[jax.Array] = []
        for dim in (1, 4, 64, 1024):
            cfg_d = FlowMatchingConfig(name=f"kl_d_{dim}", input_shape=(dim,), num_steps=4)
            m_p = FlowMatchingModel(cfg_d, _ConstVelNet(0.25))
            m_q = FlowMatchingModel(cfg_d, _ConstVelNet(0.0))
            rollout_d = rollout_flow_grpo_window(
                m_p,
                jnp.zeros((4, dim), dtype=jnp.float32),
                jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32),
                rngs=nnx.Rngs(default=jax.random.key(90 + dim)),
                config=FlowSDERolloutConfig(
                    window_bounds=(2, 1),
                    noise_level=0.5,
                ),
            )
            scored_d = GroupRolloutBatch(
                rollout=IterativeGenerationBatch(
                    generation=GeneratedBatch(
                        outputs=rollout_d.generation.outputs,
                        generation_metadata=rollout_d.generation.generation_metadata,
                        rewards=jnp.array([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32),
                    ),
                    step_indices=rollout_d.step_indices,
                    transition_log_probs=rollout_d.transition_log_probs,
                    trajectory_mask=rollout_d.trajectory_mask,
                ),
                group_size=2,
            )
            tr_d = GRPOTrainer(
                m_p,
                nnx.Optimizer(m_p, optax.adam(1e-3), wrt=nnx.Param),
                GRPOConfig(num_generations=2, beta=1.0, entropy_coeff=0.0),
                reference_model=m_q,
                policy_adapter=FlowGRPOPolicyAdapter(m_p, noise_level=0.5),
            )
            _, met_d = tr_d.compute_loss(scored_d)
            kls_by_dim.append(met_d["kl_penalty"])

        with jax.enable_x64(True):
            # Step k=2 on 4-step grid: t=0.5, dt=0.25, sigma=0.5 -> g = 0.5 * sqrt(0.5 / 0.5) = 0.5,
            # v_coef = (1 + 0.25 * 0.5 / 1.0) * 0.25 = 1.125 * 0.25 = 0.28125,
            # std = 0.5 * sqrt(0.25) = 0.25, delta_mu = 0.28125 * 0.25 -> 0.5 * (delta_mu / std)^2.
            dv_64 = jnp.float64(0.25)
            dt_64 = jnp.float64(0.25)
            dim_kl_fn = lambda dv, dt_s: (
                0.5 * jnp.square((1.125 * dt_s * dv) / (0.5 * jnp.sqrt(dt_s)))
            )
            expected_dim_kl_64 = dim_kl_fn(dv_64, dt_64)
            kappa_dim_kl = mixed_condition_number(dim_kl_fn, dv_64, dt_64)
        for dim, kl_val in zip((1, 4, 64, 1024), kls_by_dim, strict=True):
            assert_forward_error(
                kl_val,
                expected_dim_kl_64,
                condition=kappa_dim_kl,
                what=f"dimension-invariant Flow-GRPO KL (D={dim})",
            )

    def test_rollout_flow_grpo_window_jits_traced_schedules_and_supports_stateful_backbone(
        self,
    ) -> None:
        """rollout_flow_grpo_window traces once across dynamic schedules and updates stateful backbones."""

        class _StatefulRLFlowNet(nnx.Module):
            def __init__(self, dim: int = 3, *, rngs: nnx.Rngs) -> None:
                self.x_proj = nnx.Linear(dim, 10, rngs=rngs)
                self.t_proj = nnx.Linear(1, 10, rngs=rngs)
                self.bn = nnx.BatchNorm(10, rngs=rngs)
                self.dropout = nnx.Dropout(rate=0.1, rngs=rngs)
                self.out_proj = nnx.Linear(10, dim, rngs=rngs)

            def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
                h = self.x_proj(x) + self.t_proj(t[:, None])
                h = self.bn(h)
                h = self.dropout(nnx.silu(h))
                return self.out_proj(h)

        rngs = nnx.Rngs(default=jax.random.key(71))
        backbone = _StatefulRLFlowNet(dim=3, rngs=rngs)
        model = FlowMatchingModel(
            FlowMatchingConfig(name="stateful_rl_flow", input_shape=(3,), num_steps=6),
            backbone,
        )
        model.train()
        ref_model = nnx.clone(model)
        ref_model.train()

        traces = 0

        @nnx.jit
        def _compiled_rollout(
            m: FlowMatchingModel,
            x0: jax.Array,
            grid: jax.Array,
            mask: jax.Array,
            key: jax.Array,
        ) -> IterativeGenerationBatch:
            nonlocal traces
            traces += 1
            return rollout_flow_grpo_window(
                m,
                x0,
                grid,
                rngs=nnx.Rngs(default=key),
                config=FlowSDERolloutConfig(
                    sde_step_mask=mask,
                    noise_level=0.5,
                ),
            )

        x_init = jax.random.normal(jax.random.key(72), (6, 3), dtype=jnp.float32)
        grid_a = jnp.linspace(0.0, 1.0, 7, dtype=jnp.float32)
        mask_a = jnp.array([False, False, True, True, False, False])
        grid_b = jnp.array([0.0, 0.2, 0.4, 0.6, 0.75, 0.9, 1.0], dtype=jnp.float32)
        mask_b = jnp.array([False, False, False, True, True, False])

        count_before = int(backbone.dropout.rngs.count[...])
        batch_a = _compiled_rollout(model, x_init, grid_a, mask_a, jax.random.key(73))
        batch_b = _compiled_rollout(model, x_init, grid_b, mask_b, jax.random.key(74))
        assert traces == 1
        assert batch_a.generation.outputs.shape == (6, 3)
        assert batch_b.generation.outputs.shape == (6, 3)
        assert int(backbone.dropout.rngs.count[...]) == count_before + 12
        assert float(jnp.max(jnp.abs(backbone.bn.mean[...]))) > 0.0

        scored_b = IterativeGenerationBatch(
            generation=GeneratedBatch(
                outputs=batch_b.generation.outputs,
                conditioning=batch_b.generation.conditioning,
                generation_metadata=batch_b.generation.generation_metadata,
                rewards=jnp.array([1.0, 0.0, -1.0, 2.0, 0.5, -0.5], dtype=jnp.float32),
            ),
            step_indices=batch_b.step_indices,
            transition_log_probs=batch_b.transition_log_probs,
            trajectory_mask=batch_b.trajectory_mask,
        )
        opt = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = GRPOTrainer(
            model,
            opt,
            GRPOConfig(num_generations=3, beta=0.1, entropy_coeff=0.0),
            reference_model=ref_model,
            policy_adapter=FlowGRPOPolicyAdapter(
                model,
                noise_level=0.5,
                window_bounds=(3, 2),
            ),
        )
        ref_count_before = int(ref_model.backbone.dropout.rngs.count[...])
        grouped_b = GroupRolloutBatch(rollout=scored_b, group_size=3)

        # Eager train_step passes reference_model explicitly into nnx.value_and_grad.
        count_before_eager = int(backbone.dropout.rngs.count[...])
        eager_loss, eager_metrics = trainer.train_step(grouped_b)
        assert int(backbone.dropout.rngs.count[...]) == count_before_eager + 2
        assert int(ref_model.backbone.dropout.rngs.count[...]) == ref_count_before
        assert jnp.isfinite(eager_loss)
        assert jnp.isfinite(eager_metrics["kl_penalty"])

        # Compiled loss_fn + value_and_grad with explicit reference_model evaluates only 2 window steps.
        loss_fn = trainer.create_loss_fn()

        @nnx.jit
        def _compiled_step(
            m: FlowMatchingModel,
            r: FlowMatchingModel,
            o: nnx.Optimizer,
            b: GroupRolloutBatch[IterativeGenerationBatch],
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            (loss_out, metrics_out), grads_out = nnx.value_and_grad(
                loss_fn,
                argnums=0,
                has_aux=True,
            )(m, b, r)
            o.update(m, grads_out)
            return loss_out, metrics_out

        count_before_jit = int(backbone.dropout.rngs.count[...])
        loss_val, metrics = _compiled_step(model, ref_model, opt, grouped_b)
        assert int(backbone.dropout.rngs.count[...]) == count_before_jit + 2
        assert int(ref_model.backbone.dropout.rngs.count[...]) == ref_count_before
        assert jnp.isfinite(loss_val)
        assert jnp.isfinite(metrics["kl_penalty"])

    def test_window_sliced_adapter_sub_parameter_reverse_memory_and_vmap(self) -> None:
        """Window-sliced scan avoids O(steps * param_bytes) reverse-mode copies and composes with vmap."""

        class _WideFlowNet(nnx.Module):
            def __init__(self, dim: int = 8, width: int = 512, *, rngs: nnx.Rngs) -> None:
                # mid kernel alone is 512 * 512 * 4 = 1,048,576 bytes (1.0 MiB).
                self.x_in = nnx.Linear(dim, width, rngs=rngs)
                self.t_in = nnx.Linear(1, width, rngs=rngs)
                self.mid = nnx.Linear(width, width, use_bias=False, rngs=rngs)
                self.out = nnx.Linear(width, dim, rngs=rngs)

            def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
                h = nnx.silu(self.x_in(x) + self.t_in(t[:, None]))
                return self.out(nnx.silu(self.mid(h)))

        net = _WideFlowNet(rngs=nnx.Rngs(101))
        graphdef, params = nnx.split(net, nnx.Param)
        param_bytes = sum(int(leaf.nbytes) for leaf in jax.tree.leaves(params))
        assert param_bytes >= 1024 * 1024

        temps: list[int] = []
        for n_steps in (4, 10, 20):
            grid = jnp.linspace(0.0, 1.0, n_steps + 1, dtype=jnp.float32)
            rb = rollout_flow_grpo_window(
                net,
                jnp.ones((3, 8), dtype=jnp.float32),
                grid,
                rngs=nnx.Rngs(102),
                config=FlowSDERolloutConfig(window_bounds=(0, 2), noise_level=0.7),
            )

            def _grad_fn(p: nnx.State, rb_in: IterativeGenerationBatch = rb) -> jax.Array:
                m_in = nnx.merge(graphdef, p)
                return jnp.sum(
                    FlowGRPOPolicyAdapter(m_in, noise_level=0.7).transition_log_probs(rb_in)
                )

            compiled = jax.jit(jax.grad(_grad_fn)).lower(params).compile()
            temps.append(int(compiled.memory_analysis().temp_size_in_bytes))

        # Going from 4 to 20 total rollout steps adds only the (batch, num_steps, dim) padded output
        # (< 16 KiB), not 16 * param_bytes (>= 16 MiB) of per-step parameter copies, and total temp
        # memory stays within one active-step parameter-gradient workspace (< 2 * param_bytes):
        assert abs(temps[2] - temps[0]) < 16 * 1024
        assert temps[2] < 2 * param_bytes

        # jax.vmap over batched rollouts runs without broadcasting module state across batch elements:
        small_net = _SmallFlowNet(dim=8, cond_dim=2, rngs=nnx.Rngs(105))
        grid6 = jnp.linspace(0.0, 1.0, 7, dtype=jnp.float32)
        rb_a = rollout_flow_grpo_window(
            small_net,
            jnp.ones((3, 8), dtype=jnp.float32),
            grid6,
            rngs=nnx.Rngs(103),
            config=FlowSDERolloutConfig(window_bounds=(0, 2), noise_level=0.7),
        )
        rb_b = rollout_flow_grpo_window(
            small_net,
            2.0 * jnp.ones((3, 8), dtype=jnp.float32),
            grid6,
            rngs=nnx.Rngs(104),
            config=FlowSDERolloutConfig(window_bounds=(0, 2), noise_level=0.7),
        )
        stacked = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), rb_a, rb_b)
        vmapped_lps = jax.vmap(
            lambda b_in: FlowGRPOPolicyAdapter(small_net, noise_level=0.7).transition_log_probs(
                b_in
            )
        )(stacked)
        assert vmapped_lps.shape == (2, 3, 6)
        assert jnp.all(jnp.isfinite(vmapped_lps))

    def test_rollout_compiled_concrete_grid_and_iterative_config_guards(self) -> None:
        """rollout_flow_grpo_window runs under nnx.jit and jax.jit with concrete grid; guards fire."""
        net = _SmallFlowNet(dim=3, cond_dim=2, rngs=nnx.Rngs(201))
        fm_cfg = FlowMatchingConfig(name="jit_concrete_grid", input_shape=(3,), num_steps=4)
        fm = FlowMatchingModel(fm_cfg, net)
        grid = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32)
        x0 = jnp.ones((4, 3), dtype=jnp.float32)
        cond = jnp.ones((4, 2), dtype=jnp.float32)

        for cfg in (
            FlowSDERolloutConfig(window_bounds=(0, 2), noise_level=0.7, conditioning=cond),
            FlowSDERolloutConfig(
                sde_step_mask=(True, False, True, False),
                noise_level=0.7,
                conditioning=cond,
            ),
        ):
            eager_b = rollout_flow_grpo_window(
                fm,
                x0,
                grid,
                rngs=nnx.Rngs(202),
                config=cfg,
            )
            nnx_jit_b = nnx.jit(
                lambda m, c=cfg: rollout_flow_grpo_window(
                    m,
                    x0,
                    grid,
                    rngs=nnx.Rngs(202),
                    config=c,
                )
            )(fm)
            jax_jit_b = jax.jit(
                lambda z, c=cfg: rollout_flow_grpo_window(
                    fm,
                    z,
                    grid,
                    rngs=nnx.Rngs(202),
                    config=c,
                )
            )(x0)
            assert_forward_error(
                nnx_jit_b.generation.outputs,
                np.asarray(eager_b.generation.outputs, dtype=np.float64),
                condition=2.0,
                what="nnx.jit concrete-grid rollout outputs",
            )
            assert_forward_error(
                jax_jit_b.generation.outputs,
                np.asarray(eager_b.generation.outputs, dtype=np.float64),
                condition=2.0,
                what="jax.jit concrete-grid rollout outputs",
            )

        with pytest.raises(ValueError, match="inverts state"):
            nnx.jit(
                lambda m: rollout_flow_grpo_window(
                    m,
                    x0,
                    grid,
                    rngs=nnx.Rngs(203),
                    config=FlowSDERolloutConfig(window_bounds=(0, 2), noise_level=2.0),
                )
            )(fm)

        # FlowGRPOPolicyAdapter refuses any disagreement between its window_bounds and the rollout:
        rb_03 = rollout_flow_grpo_window(
            fm,
            x0,
            grid,
            rngs=nnx.Rngs(204),
            config=FlowSDERolloutConfig(window_bounds=(0, 3), noise_level=0.7, conditioning=cond),
        )
        mismatched_adapter = FlowGRPOPolicyAdapter(fm, noise_level=0.7, window_bounds=(1, 2))
        with pytest.raises(ValueError, match="disagrees"):
            mismatched_adapter.transition_log_probs(rb_03)
        with pytest.raises(ValueError, match="disagrees"):
            nnx.jit(
                lambda m, b: FlowGRPOPolicyAdapter(
                    m, noise_level=0.7, window_bounds=(1, 2)
                ).transition_log_probs(b)
            )(fm, rb_03)
        mismatched_start_adapter = FlowGRPOPolicyAdapter(fm, noise_level=0.7, window_bounds=(1, 3))
        with pytest.raises(ValueError, match="disagrees"):
            mismatched_start_adapter.transition_log_probs(rb_03)

        # GRPOConfig.max_horizon is sequence-only and must be refused on iterative batches:
        rb = rollout_flow_grpo_window(
            fm,
            x0,
            grid,
            rngs=nnx.Rngs(205),
            config=FlowSDERolloutConfig(window_bounds=(0, 2), noise_level=0.7, conditioning=cond),
        )
        scored = IterativeGenerationBatch(
            generation=GeneratedBatch(
                outputs=rb.generation.outputs,
                conditioning=rb.generation.conditioning,
                generation_metadata=rb.generation.generation_metadata,
                rewards=jnp.array([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32),
            ),
            step_indices=rb.step_indices,
            transition_log_probs=rb.transition_log_probs,
            trajectory_mask=rb.trajectory_mask,
        )
        grouped = GroupRolloutBatch(rollout=scored, group_size=2)
        bad_trainer = GRPOTrainer(
            fm,
            nnx.Optimizer(fm, optax.adam(1e-3), wrt=nnx.Param),
            GRPOConfig(
                num_generations=2,
                entropy_coeff=0.0,
                advantage_estimator="drgrpo",
                max_horizon=8,
            ),
            policy_adapter=FlowGRPOPolicyAdapter(fm, noise_level=0.7),
        )
        with pytest.raises(ValueError, match="max_horizon"):
            bad_trainer.compute_loss(grouped)
