"""GRPO trainer over grouped autoregressive sequence and iterative diffusion/flow rollouts."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.training.rl.adapters import (
    SequencePolicyAdapter,
)
from artifex.generative_models.training.rl.configs import GRPOConfig
from artifex.generative_models.training.rl.flow_rollout import gaussian_transition_kl
from artifex.generative_models.training.rl.protocols import (
    IterativePolicyAdapter,
    SequenceRolloutPolicyAdapter,
)
from artifex.generative_models.training.rl.types import (
    GroupRolloutBatch,
    IterativeGenerationBatch,
    SequenceRolloutBatch,
)
from artifex.generative_models.training.rl.utils import (
    _clipped_surrogate_min,
    compute_constant_horizon_surrogate_loss,
    compute_masked_clipped_surrogate_loss,
    compute_masked_kl_divergence,
    compute_masked_policy_entropy,
    masked_mean,
)


AnyGRPOPolicyAdapter = SequenceRolloutPolicyAdapter | IterativePolicyAdapter
AnyGRPORolloutBatch = SequenceRolloutBatch | IterativeGenerationBatch


class GRPOTrainer:
    """Group Relative Policy Optimization trainer for sequence and iterative rollouts.

    References:
        - Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H.,
          Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing
          the Limits of Mathematical Reasoning in Open Language Models.
          arXiv:2402.03300.
        - Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., &
          Lin, M. (2025). Understanding R1-Zero-Like Training: A Critical
          Perspective (Dr.GRPO). arXiv:2503.20783.
        - Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P.,
          Zhang, D., & Ouyang, W. (2025). Flow-GRPO: Training Flow Matching
          Models via Online RL. arXiv:2505.05470.
    """

    def __init__(
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        config: GRPOConfig | None = None,
        reference_model: nnx.Module | None = None,
        *,
        policy_adapter: AnyGRPOPolicyAdapter | None = None,
        reference_adapter: AnyGRPOPolicyAdapter | None = None,
    ) -> None:
        """Initialize the GRPO trainer."""
        self.model = model
        self.optimizer = optimizer
        self.config = config if config is not None else GRPOConfig()
        self.reference_model = reference_model
        self.policy_adapter: AnyGRPOPolicyAdapter = (
            policy_adapter if policy_adapter is not None else SequencePolicyAdapter(model)
        )
        self.reference_adapter: AnyGRPOPolicyAdapter | None = self._init_reference_adapter(
            reference_model=reference_model,
            policy_adapter=policy_adapter,
            reference_adapter=reference_adapter,
        )
        self._validate_iterative_adapter_config()

    @staticmethod
    def _init_reference_adapter(
        *,
        reference_model: nnx.Module | None,
        policy_adapter: AnyGRPOPolicyAdapter | None,
        reference_adapter: AnyGRPOPolicyAdapter | None,
    ) -> AnyGRPOPolicyAdapter | None:
        """Build or bind the initial reference policy adapter."""
        if reference_adapter is not None:
            return reference_adapter
        if reference_model is None:
            return None
        if policy_adapter is None:
            return SequencePolicyAdapter(reference_model)
        bind = getattr(policy_adapter, "bind", None)
        if not callable(bind):
            raise TypeError(
                "GRPOTrainer requires policy_adapter to implement bind(model) "
                "when reference_model is provided without reference_adapter."
            )
        return cast(AnyGRPOPolicyAdapter, bind(reference_model))

    def _validate_iterative_adapter_config(self) -> None:
        """Validate iterative adapter entropy and reference-adapter invariants."""
        if not isinstance(self.policy_adapter, IterativePolicyAdapter):
            return
        if self.config.entropy_coeff != 0.0:
            raise ValueError(
                "Iterative GRPO transitions have parameter-independent Gaussian entropy; "
                "set GRPOConfig(entropy_coeff=0.0) "
                f"(got entropy_coeff={self.config.entropy_coeff})."
            )
        if self.reference_adapter is not None and not isinstance(
            self.reference_adapter, IterativePolicyAdapter
        ):
            raise TypeError(
                "IterativePolicyAdapter policy_adapter requires an IterativePolicyAdapter "
                "reference_adapter."
            )

    def _resolve_policy_adapter(
        self,
        model: nnx.Module | None = None,
    ) -> AnyGRPOPolicyAdapter:
        """Return the active policy adapter, rebound without mutating shared trainer state."""
        adapter = self.policy_adapter
        if model is None or getattr(adapter, "model", None) is model:
            return adapter

        bind = getattr(adapter, "bind", None)
        if callable(bind):
            return cast(AnyGRPOPolicyAdapter, bind(model))

        if hasattr(adapter, "model"):
            msg = (
                "Transform-compatible GRPO loss functions require policy adapters "
                "to implement bind(model) when they capture a model instance."
            )
            raise TypeError(msg)
        return adapter

    def _resolve_reference_adapter(
        self,
        reference_model: nnx.Module | None = None,
    ) -> AnyGRPOPolicyAdapter | None:
        """Return the active reference adapter, rebound without mutating trainer state."""
        adapter = self.reference_adapter
        if adapter is None:
            return None
        source_ref = self.reference_model if reference_model is None else reference_model
        ref_target = (
            None
            if source_ref is None
            else nnx.view(
                source_ref,
                only=nnx.Module,
                raise_if_not_found=False,
                deterministic=True,
                use_running_average=True,
            )
        )
        if ref_target is None:
            return adapter

        bind = getattr(adapter, "bind", None)
        if callable(bind):
            return cast(AnyGRPOPolicyAdapter, bind(ref_target))

        if getattr(adapter, "model", None) is source_ref:
            return adapter
        if hasattr(adapter, "model"):
            msg = (
                "Transform-compatible GRPO loss functions require reference adapters "
                "to implement bind(model) when they capture a model instance."
            )
            raise TypeError(msg)
        return adapter

    def _compute_group_advantages(
        self,
        rewards: jax.Array,
        group_size: int,
        eps: float = 1e-8,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-sample group advantages and active-group indicator mask."""
        num_prompts = rewards.shape[0] // group_size
        grouped = rewards.reshape(num_prompts, group_size)
        group_mean = jnp.mean(grouped, axis=1, keepdims=True)
        group_std = jnp.std(grouped, axis=1, keepdims=True)
        centered = grouped - group_mean

        if self.config.skip_zero_variance_groups and group_size >= 2:
            active_group = group_std > self.config.zero_variance_atol
        elif group_size < 2:
            active_group = jnp.zeros_like(group_std, dtype=jnp.bool_)
        else:
            active_group = jnp.ones_like(group_std, dtype=jnp.bool_)

        if self.config.advantage_estimator == "drgrpo":
            raw_adv = centered
        else:
            safe_std = jnp.where(active_group, group_std + eps, jnp.ones_like(group_std))
            raw_adv = centered / safe_std

        advantages = jnp.where(active_group, raw_adv, jnp.zeros_like(raw_adv))
        return advantages.reshape(-1), jnp.mean(active_group.astype(rewards.dtype))

    def normalize_group_rewards(
        self,
        rewards: jax.Array,
        group_size: int,
        eps: float = 1e-8,
    ) -> jax.Array:
        """Compute group-relative advantages under ``self.config.advantage_estimator``."""
        advantages, _ = self._compute_group_advantages(rewards, group_size, eps=eps)
        return advantages

    def _compute_sequence_loss(
        self,
        batch: GroupRolloutBatch[SequenceRolloutBatch],
        policy_adapter: SequenceRolloutPolicyAdapter,
        reference_adapter: SequenceRolloutPolicyAdapter | None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        rollout = batch.rollout
        if rollout.old_log_probs is None or rollout.sequence_rewards is None:
            msg = (
                "GRPOTrainer requires old_log_probs and sequence rewards on "
                "GroupRolloutBatch.rollout"
            )
            raise ValueError(msg)

        sequence_advantages, active_frac = self._compute_group_advantages(
            rollout.sequence_rewards,
            batch.group_size,
        )
        action_mask = rollout.action_mask
        broadcast_advantages = sequence_advantages[:, None] * action_mask

        action_log_probs = policy_adapter.action_log_probs(rollout)
        if self.config.advantage_estimator == "drgrpo":
            active_tokens = action_mask > 0
            safe_lp = jnp.where(active_tokens, action_log_probs, jnp.zeros_like(action_log_probs))
            safe_old = jnp.where(
                active_tokens,
                rollout.old_log_probs,
                jnp.zeros_like(rollout.old_log_probs),
            )
            surrogate_terms = _clipped_surrogate_min(
                safe_lp,
                safe_old,
                broadcast_advantages,
                self.config.clip_param,
            )
            policy_loss = compute_constant_horizon_surrogate_loss(
                surrogate_terms,
                action_mask,
                max_horizon=self.config.max_horizon,
            )
        else:
            policy_loss = compute_masked_clipped_surrogate_loss(
                action_log_probs,
                rollout.old_log_probs,
                broadcast_advantages,
                action_mask,
                self.config.clip_param,
            )

        policy_log_probs = policy_adapter.log_prob_distributions(rollout)
        entropy = compute_masked_policy_entropy(policy_log_probs, action_mask)

        kl_penalty = jnp.array(0.0, dtype=policy_loss.dtype)
        if reference_adapter is not None:
            reference_log_probs = reference_adapter.log_prob_distributions(rollout)
            kl_penalty = compute_masked_kl_divergence(
                policy_log_probs,
                reference_log_probs,
                action_mask,
            )

        total_loss = (
            policy_loss + self.config.beta * kl_penalty - self.config.entropy_coeff * entropy
        )
        metrics = {
            "policy_loss": policy_loss,
            "entropy": entropy,
            "kl_penalty": kl_penalty,
            "total_loss": total_loss,
            "advantages_mean": jnp.mean(sequence_advantages),
            "advantages_std": jnp.std(sequence_advantages),
            "active_groups_fraction": active_frac,
        }
        return total_loss, metrics

    def _validate_iterative_grpo_config(self) -> None:
        if self.config.entropy_coeff != 0.0:
            raise ValueError(
                "Iterative GRPO transitions have parameter-independent Gaussian entropy; "
                "set GRPOConfig(entropy_coeff=0.0) "
                f"(got entropy_coeff={self.config.entropy_coeff})."
            )
        if self.config.max_horizon is not None:
            raise ValueError(
                "Iterative GRPO normalizes over active stochastic transition steps rather "
                "than sequence max_horizon; set GRPOConfig(max_horizon=None) "
                f"(got max_horizon={self.config.max_horizon})."
            )

    def _compute_iterative_loss(
        self,
        batch: GroupRolloutBatch[IterativeGenerationBatch],
        policy_adapter: IterativePolicyAdapter,
        reference_adapter: IterativePolicyAdapter | None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        self._validate_iterative_grpo_config()
        rollout = batch.rollout
        rewards = rollout.generation.rewards
        if rollout.transition_log_probs is None or rewards is None:
            raise ValueError(
                "GRPOTrainer requires transition_log_probs and generation.rewards on "
                "IterativeGenerationBatch"
            )

        advantages, active_frac = self._compute_group_advantages(rewards, batch.group_size)
        step_mask = (
            jnp.ones_like(rollout.transition_log_probs)
            if rollout.trajectory_mask is None
            else rollout.trajectory_mask.astype(rollout.transition_log_probs.dtype)
        )
        broadcast_advantages = advantages[:, None] * step_mask

        joint_fn = getattr(policy_adapter, "transition_log_probs_and_mean_std", None)
        if reference_adapter is not None and callable(joint_fn):
            new_log_probs, mean_p, std_p = cast(
                tuple[jax.Array, jax.Array, jax.Array],
                joint_fn(rollout),
            )
        else:
            new_log_probs = policy_adapter.transition_log_probs(rollout)
            mean_p, std_p = (
                policy_adapter.transition_mean_std(rollout)
                if reference_adapter is not None
                else (new_log_probs, new_log_probs)
            )

        policy_loss = compute_masked_clipped_surrogate_loss(
            new_log_probs,
            rollout.transition_log_probs,
            broadcast_advantages,
            step_mask,
            self.config.clip_param,
        )

        kl_penalty = jnp.array(0.0, dtype=policy_loss.dtype)
        if reference_adapter is not None:
            mean_q, _ = reference_adapter.transition_mean_std(rollout)
            mean_q = jax.lax.stop_gradient(mean_q)
            batch_size, num_steps = step_mask.shape
            feat_shape = mean_p.shape[2:]
            per_step_kl = gaussian_transition_kl(
                mean_p.reshape((batch_size * num_steps, *feat_shape)),
                mean_q.reshape((batch_size * num_steps, *feat_shape)),
                std_p.reshape((batch_size * num_steps, *feat_shape)),
            ).reshape(batch_size, num_steps)
            kl_penalty = masked_mean(per_step_kl, step_mask)
        elif rollout.reference_transition_log_probs is not None:
            log_ratio = rollout.reference_transition_log_probs - new_log_probs
            per_step_kl = jnp.expm1(log_ratio) - log_ratio
            kl_penalty = masked_mean(per_step_kl, step_mask)

        total_loss = policy_loss + self.config.beta * kl_penalty
        metrics = {
            "policy_loss": policy_loss,
            "kl_penalty": kl_penalty,
            "total_loss": total_loss,
            "advantages_mean": jnp.mean(advantages),
            "advantages_std": jnp.std(advantages),
            "active_groups_fraction": active_frac,
        }
        return total_loss, metrics

    def _compute_loss_with_adapters(
        self,
        batch: GroupRolloutBatch[Any],
        policy_adapter: AnyGRPOPolicyAdapter,
        reference_adapter: AnyGRPOPolicyAdapter | None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Dispatch GRPO loss across sequence and iterative grouped rollout batches."""
        if isinstance(batch.rollout, IterativeGenerationBatch):
            if not isinstance(policy_adapter, IterativePolicyAdapter):
                raise TypeError(
                    "IterativeGenerationBatch requires an IterativePolicyAdapter policy_adapter"
                )
            if reference_adapter is not None and not isinstance(
                reference_adapter, IterativePolicyAdapter
            ):
                raise TypeError(
                    "IterativeGenerationBatch requires an IterativePolicyAdapter reference_adapter"
                )
            return self._compute_iterative_loss(
                cast(GroupRolloutBatch[IterativeGenerationBatch], batch),
                policy_adapter,
                reference_adapter,
            )

        if not isinstance(policy_adapter, SequenceRolloutPolicyAdapter):
            raise TypeError(
                "SequenceRolloutBatch requires a SequenceRolloutPolicyAdapter policy_adapter"
            )
        if reference_adapter is not None and not isinstance(
            reference_adapter, SequenceRolloutPolicyAdapter
        ):
            raise TypeError(
                "SequenceRolloutBatch requires a SequenceRolloutPolicyAdapter reference_adapter"
            )
        return self._compute_sequence_loss(
            cast(GroupRolloutBatch[SequenceRolloutBatch], batch),
            policy_adapter,
            reference_adapter,
        )

    def compute_loss(
        self,
        batch: GroupRolloutBatch[Any],
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute GRPO loss for a grouped sequence or iterative rollout batch."""
        return self._compute_loss_with_adapters(
            batch,
            self._resolve_policy_adapter(),
            self._resolve_reference_adapter(),
        )

    def create_loss_fn(self):
        """Create a transform-friendly GRPO loss function taking explicit models."""

        def loss_fn(
            model: nnx.Module,
            batch: GroupRolloutBatch[Any],
            reference_model: nnx.Module | None = None,
        ) -> tuple[jax.Array, dict[str, Any]]:
            return self._compute_loss_with_adapters(
                batch,
                self._resolve_policy_adapter(model),
                self._resolve_reference_adapter(reference_model),
            )

        return loss_fn

    def train_step(
        self,
        batch: GroupRolloutBatch[Any],
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Perform a single GRPO update step passing ``reference_model`` explicitly."""
        loss_fn = self.create_loss_fn()
        (loss, metrics), grads = nnx.value_and_grad(loss_fn, argnums=0, has_aux=True)(
            self.model,
            batch,
            self.reference_model,
        )
        self.optimizer.update(self.model, grads)
        return loss, metrics
