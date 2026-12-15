"""Configuration classes for RL training algorithms.

This module provides dataclass configurations for reinforcement learning trainers:
- REINFORCEConfig: Basic policy gradient with variance reduction
- PPOConfig: Proximal Policy Optimization with GAE
- GRPOConfig: Group Relative Policy Optimization (critic-free, DeepSeek-style)
- DPOConfig: Direct Preference Optimization with SimPO support
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(slots=True)
class REINFORCEConfig:
    """Configuration for REINFORCE policy gradient algorithm.

    Attributes:
        gamma: Discount factor for computing returns. Default 0.99.
        normalize_returns: Whether to normalize returns for variance reduction.
        entropy_coeff: Coefficient for entropy bonus to encourage exploration.
    """

    gamma: float = 0.99
    normalize_returns: bool = True
    entropy_coeff: float = 0.01


@dataclass(slots=True)
class PPOConfig:
    """Configuration for Proximal Policy Optimization.

    Implements PPO with clipped surrogate objective and GAE.

    Attributes:
        gamma: Discount factor for computing returns. Default 0.99.
        gae_lambda: Lambda for Generalized Advantage Estimation. Default 0.95.
        clip_param: Clipping parameter for surrogate objective. Default 0.2.
        vf_coeff: Coefficient for value function loss. Default 0.5.
        entropy_coeff: Coefficient for entropy bonus. Default 0.01.
        max_grad_norm: Maximum global gradient norm for clipping. Default 0.5.
    """

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    vf_coeff: float = 0.5
    entropy_coeff: float = 0.01
    max_grad_norm: float = 0.5


@dataclass(slots=True)
class GRPOConfig:
    """Configuration for Group Relative Policy Optimization.

    GRPO is a critic-free RL algorithm from DeepSeek-R1 that:
    - Generates multiple completions per prompt (num_generations)
    - Normalizes advantages within each group
    - Uses PPO-style clipping
    - Saves ~50% memory by eliminating the value network

    Attributes:
        num_generations: Number of completions to generate per prompt. Default 4.
        clip_param: Clipping parameter for surrogate objective. Default 0.2.
        beta: KL penalty coefficient for regularization. Default 0.01.
        entropy_coeff: Coefficient for entropy bonus. Default 0.01.
        advantage_estimator: Group advantage formulation ('grpo' standard deviation-normalized
            advantages per Shao et al., 2024, arXiv:2402.03300; or 'drgrpo' unbiased mean-centered
            advantages ``R_i - mean(R)`` without group-std division and with fixed-horizon sequence
            length normalization ``1 / (batch_size * max_horizon)`` per Liu et al., 2025,
            arXiv:2503.20783).
        max_horizon: Optional fixed sequence/trajectory horizon ``max_len`` for Dr.GRPO surrogate
            loss normalization ``1 / (batch_size * max_horizon)``; defaults to the batch's padded
            width when ``None``.
        skip_zero_variance_groups: Zero out tied reward groups instead of dividing by eps.
        zero_variance_atol: Group standard-deviation threshold treated as zero variance.
    """

    num_generations: int = 4
    clip_param: float = 0.2
    beta: float = 0.01
    entropy_coeff: float = 0.01
    advantage_estimator: Literal["grpo", "drgrpo"] = "grpo"
    max_horizon: int | None = None
    skip_zero_variance_groups: bool = True
    zero_variance_atol: float = 1e-8

    def __post_init__(self) -> None:
        """Validate GRPO configuration invariants.

        Raises:
            ValueError: If ``advantage_estimator``, ``max_horizon``, or ``zero_variance_atol``
                is invalid.
        """
        if self.advantage_estimator not in ("grpo", "drgrpo"):
            raise ValueError(
                f"advantage_estimator must be 'grpo' or 'drgrpo', got '{self.advantage_estimator}'"
            )
        if self.max_horizon is not None and self.max_horizon <= 0:
            raise ValueError(f"max_horizon must be positive, got {self.max_horizon}")
        if self.zero_variance_atol < 0.0:
            raise ValueError(
                f"zero_variance_atol must be non-negative, got {self.zero_variance_atol}"
            )


@dataclass(slots=True)
class DPOConfig:
    """Configuration for Direct Preference Optimization.

    DPO enables preference learning without an explicit reward model.
    SimPO mode (reference_free=True) eliminates the need for a reference model
    and optionally enforces a positive target reward margin ``simpo_gamma``
    (Meng et al., NeurIPS 2024).

    Attributes:
        beta: Reward scaling parameter. Higher values = stronger preference.
            Default 0.1.
        label_smoothing: Label smoothing for preference loss. Default 0.0.
        reference_free: Whether to use SimPO-style reference-free training.
            When True, no reference model is needed. Default False.
        simpo_gamma: Non-negative target reward margin subtracted from
            ``beta * (chosen - rejected)`` when ``reference_free=True``.
            Default 0.0.
    """

    beta: float = 0.1
    label_smoothing: float = 0.0
    reference_free: bool = False
    simpo_gamma: float = 0.0

    def __post_init__(self) -> None:
        """Validate DPO hyperparameters."""
        if self.simpo_gamma < 0.0:
            raise ValueError(f"simpo_gamma must be non-negative, got {self.simpo_gamma}")
