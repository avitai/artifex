"""Utility functions for RL training algorithms.

This module provides core functions that are shared across different RL trainers,
following the DRY principle to avoid code duplication.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def compute_discounted_returns(
    rewards: jax.Array,
    gamma: float,
) -> jax.Array:
    """Compute discounted returns from rewards.

    For a sequence of rewards [r_0, r_1, ..., r_T], computes:
    G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...

    Args:
        rewards: Array of rewards with shape (T,).
        gamma: Discount factor in [0, 1].

    Returns:
        Array of discounted returns with shape (T,).
    """

    def _scan_fn(carry: jax.Array, reward: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Scan function for backward pass."""
        future_return = carry
        current_return = reward + gamma * future_return
        return current_return, current_return

    # Scan backwards through rewards
    _, returns = jax.lax.scan(
        _scan_fn,
        jnp.array(0.0),
        rewards,
        reverse=True,
    )

    return returns


def compute_gae_advantages(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> jax.Array:
    """Compute Generalized Advantage Estimation (GAE).

    GAE provides a trade-off between bias and variance in advantage estimation.
    A_t = sum_{l=0}^{infty} (gamma * lambda)^l * delta_{t+l}
    where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

    Args:
        rewards: Array of rewards with shape (T,).
        values: Array of state values with shape (T+1,), including next value.
        dones: Array of done flags with shape (T,). True if episode ended.
        gamma: Discount factor.
        gae_lambda: GAE lambda parameter for bias-variance trade-off.

    Returns:
        Array of advantages with shape (T,).
    """
    # Convert dones to float mask (0 if done, 1 if not done)
    not_done_mask = 1.0 - dones.astype(jnp.float32)

    # Compute TD residuals (deltas)
    # delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    deltas = rewards + gamma * values[1:] * not_done_mask - values[:-1]

    def _scan_fn(
        carry: jax.Array, inputs: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """Scan function for GAE computation."""
        gae = carry
        delta, not_done = inputs
        gae = delta + gamma * gae_lambda * not_done * gae
        return gae, gae

    # Scan backwards through deltas
    _, advantages = jax.lax.scan(
        _scan_fn,
        jnp.array(0.0),
        (deltas, not_done_mask),
        reverse=True,
    )

    return advantages


def normalize_advantages(
    advantages: jax.Array,
    eps: float = 1e-8,
) -> jax.Array:
    """Normalize advantages to zero mean and unit variance.

    This is a variance reduction technique that stabilizes training.

    Args:
        advantages: Array of advantages to normalize.
        eps: Small constant for numerical stability.

    Returns:
        Normalized advantages.
    """
    mean = jnp.mean(advantages)
    std = jnp.std(advantages)
    return (advantages - mean) / (std + eps)


def masked_mean(
    values: jax.Array,
    mask: jax.Array,
    eps: float = 1e-8,
) -> jax.Array:
    """Compute a mask-aware mean over rollout-aligned tensors."""
    mask = mask.astype(values.dtype)
    total = jnp.sum(values * mask)
    normalizer = jnp.maximum(jnp.sum(mask), eps)
    return total / normalizer


def masked_normalize(
    values: jax.Array,
    mask: jax.Array,
    eps: float = 1e-8,
) -> jax.Array:
    """Normalize values over masked positions only."""
    mask = mask.astype(values.dtype)
    mean = masked_mean(values, mask, eps)
    variance = masked_mean((values - mean) ** 2, mask, eps)
    std = jnp.sqrt(variance + eps)
    normalized = (values - mean) / std
    return normalized * mask


def compute_policy_entropy(log_probs: jax.Array) -> jax.Array:
    """Compute entropy of policy distribution.

    Entropy H = -sum(p * log(p)) = -sum(exp(log_p) * log_p)

    Args:
        log_probs: Log probabilities with shape (..., num_actions).
            Should be normalized (sum to 1 in probability space).

    Returns:
        Scalar entropy value (mean over batch if applicable).
    """
    # Convert log probs to probs
    probs = jnp.exp(log_probs)

    # Compute entropy: -sum(p * log(p))
    entropy = -jnp.sum(probs * log_probs, axis=-1)

    # Return mean entropy over batch
    return jnp.mean(entropy)


def compute_masked_policy_entropy(
    log_probs: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Compute mean policy entropy over masked rollout positions."""
    probs = jnp.exp(log_probs)
    entropy = -jnp.sum(probs * log_probs, axis=-1)
    return masked_mean(entropy, mask)


def compute_kl_divergence(
    policy_log_probs: jax.Array,
    ref_log_probs: jax.Array,
) -> jax.Array:
    """Compute KL divergence between policy and reference distributions.

    KL(p || q) = sum(p * (log(p) - log(q)))

    Args:
        policy_log_probs: Log probabilities from current policy.
        ref_log_probs: Log probabilities from reference policy.

    Returns:
        Mean KL divergence.
    """
    # KL = sum(exp(log_p) * (log_p - log_q))
    probs = jnp.exp(policy_log_probs)
    kl = jnp.sum(probs * (policy_log_probs - ref_log_probs), axis=-1)
    return jnp.mean(kl)


def compute_masked_kl_divergence(
    policy_log_probs: jax.Array,
    ref_log_probs: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Compute mean KL divergence over masked rollout positions."""
    probs = jnp.exp(policy_log_probs)
    kl = jnp.sum(probs * (policy_log_probs - ref_log_probs), axis=-1)
    return masked_mean(kl, mask)


def compute_clipped_surrogate_loss(
    log_probs: jax.Array,
    old_log_probs: jax.Array,
    advantages: jax.Array,
    clip_param: float,
) -> jax.Array:
    """Compute PPO clipped surrogate loss.

    L^CLIP = E[min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)]

    Args:
        log_probs: Log probabilities from current policy.
        old_log_probs: Log probabilities from old policy.
        advantages: Advantage estimates.
        clip_param: Clipping parameter epsilon.

    Returns:
        Clipped surrogate loss (negated for minimization).
    """
    # Compute probability ratios
    ratios = jnp.exp(log_probs - old_log_probs)

    # Unclipped objective
    surr1 = ratios * advantages

    # Clipped objective
    clipped_ratios = jnp.clip(ratios, 1.0 - clip_param, 1.0 + clip_param)
    surr2 = clipped_ratios * advantages

    # Take minimum (pessimistic bound)
    # Negate because we want to maximize the objective but minimize the loss
    return -jnp.mean(jnp.minimum(surr1, surr2))


def _clipped_surrogate_min(
    log_probs: jax.Array,
    old_log_probs: jax.Array,
    advantages: jax.Array,
    clip_param: float,
) -> jax.Array:
    """Compute element-wise ``min(ratio * adv, clip(ratio) * adv)`` PPO surrogate terms."""
    ratios = jnp.exp(log_probs - old_log_probs)
    surr1 = ratios * advantages
    clipped_ratios = jnp.clip(ratios, 1.0 - clip_param, 1.0 + clip_param)
    surr2 = clipped_ratios * advantages
    return jnp.minimum(surr1, surr2)


def compute_masked_clipped_surrogate_loss(
    log_probs: jax.Array,
    old_log_probs: jax.Array,
    advantages: jax.Array,
    mask: jax.Array,
    clip_param: float,
) -> jax.Array:
    """Compute a PPO clipped surrogate loss averaged over active masked rollout positions."""
    active = mask > 0
    safe_lp = jnp.where(active, log_probs, jnp.zeros_like(log_probs))
    safe_old_lp = jnp.where(active, old_log_probs, jnp.zeros_like(old_log_probs))
    clipped_min = _clipped_surrogate_min(safe_lp, safe_old_lp, advantages, clip_param)
    return -masked_mean(clipped_min, mask)


def compute_constant_horizon_surrogate_loss(
    surrogate_terms: jax.Array,
    mask: jax.Array,
    *,
    max_horizon: int | None = None,
) -> jax.Array:
    """Reduce PPO clipped surrogate terms under Dr.GRPO fixed-horizon normalization.

    Normalizes the masked sum by ``batch_size * max_horizon`` (falling back to the batch's
    padded width ``mask.shape[-1]`` when ``max_horizon is None``) rather than the variable
    active-token count ``sum(mask)``, removing response-length bias (Liu et al., 2025,
    arXiv:2503.20783).
    """
    typed_mask = mask.astype(surrogate_terms.dtype)
    if max_horizon is None:
        denom = float(max(mask.size, 1))
    else:
        leading = int(mask.size // max(mask.shape[-1], 1)) if mask.ndim >= 1 else 1
        denom = float(max(leading * max_horizon, 1))
    return -jnp.sum(surrogate_terms * typed_mask) / denom
