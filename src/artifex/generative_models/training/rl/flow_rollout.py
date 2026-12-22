"""Flow-GRPO score-corrected SDE transitions, window validation, and rollout utilities.

References:
    - Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P., Zhang, D., &
      Ouyang, W. (2025). Flow-GRPO: Training Flow Matching Models via Online RL.
      arXiv:2505.05470.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.control_flow.errors import error_if
from substrax.math import as_bool_mask, safe_divide, safe_sqrt

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.losses.divergence import gaussian_kl_divergence
from artifex.generative_models.core.model_outputs import (
    extract_model_prediction,
    FLOW_PREDICTION_KEYS,
)
from artifex.generative_models.training.rl.types import (
    GeneratedBatch,
    IterativeGenerationBatch,
)


__all__ = [
    "FlowSDERolloutConfig",
    "evaluate_flow_velocity",
    "flow_sde_step_mean_std",
    "gaussian_transition_kl",
    "gaussian_transition_log_prob",
    "rollout_flow_grpo_window",
    "validate_flow_sde_window",
]


@dataclass(frozen=True, slots=True)
class FlowSDERolloutConfig:
    """Configuration for partial ODE-to-SDE Flow-GRPO trajectory rollouts.

    Attributes:
        sde_step_mask: Optional boolean selector of shape ``(num_steps,)`` marking
            stochastic SDE steps. May be omitted when ``window_bounds`` is specified.
        window_bounds: Optional static ``(window_start, window_length)`` pair selecting
            a contiguous stochastic SDE window ``[window_start, window_start + window_length)``
            and storing sliced window states for :class:`FlowGRPOPolicyAdapter`.
        noise_level: Non-negative SDE diffusion scale ``a``.
        conditioning: Optional conditioning PyTree forwarded to ``model``.
        velocity_fn: Optional custom ``(model, x, t, conditioning) -> v`` callable.
    """

    sde_step_mask: jax.Array | Sequence[bool] | None = None
    window_bounds: tuple[int, int] | None = None
    noise_level: float = 0.7
    conditioning: Any | None = None
    velocity_fn: Callable[..., jax.Array] | None = None

    def __post_init__(self) -> None:
        """Validate non-negative diffusion scale and static window bounds.

        Raises:
            ValueError: If ``noise_level`` or ``window_bounds`` is negative.
        """
        if self.noise_level < 0.0:
            raise ValueError(f"noise_level must be non-negative, got {self.noise_level}")
        if self.window_bounds is not None:
            start, length = self.window_bounds
            if start < 0 or length < 0:
                raise ValueError(
                    f"window_bounds=(start, length) must be non-negative, got {self.window_bounds}"
                )


def has_active_mutable_state(
    model: nnx.Module,
    batch_or_rng_state: nnx.State,
    other_state: nnx.State,
) -> bool:
    """Return ``True`` when ``model`` carries mutable non-parameter state in active train mode."""
    if other_state:
        return True
    if not batch_or_rng_state:
        return False
    return any(
        getattr(mod, "deterministic", None) is False
        or getattr(mod, "use_running_average", None) is False
        for _, mod in nnx.iter_modules(model)
    )


def _sde_step_state_coef_and_ceiling(
    grid: np.ndarray,
    k: int,
    *,
    noise_level: float,
) -> tuple[float, float]:
    """Compute ``(x_k_coef, max_noise_level)`` for stochastic step ``k`` on ``grid``."""
    num_steps = grid.shape[0] - 1
    if k < 0 or k >= num_steps:
        raise ValueError(f"SDE step index {k} out of range [0, {num_steps})")
    t_k = float(grid[k])
    dt_k = float(grid[k + 1] - grid[k])
    if dt_k <= 0.0:
        raise ValueError(f"time_grid must be strictly increasing at step {k}, got dt={dt_k}")
    sigma_k = 1.0 - t_k
    one_minus_sigma = dt_k if sigma_k >= 1.0 else max(1.0 - sigma_k, 1e-12)
    coef = 1.0 - (noise_level**2) * dt_k / (2.0 * one_minus_sigma)
    a_max = math.sqrt(2.0 * one_minus_sigma / max(dt_k, 1e-12))
    return coef, a_max


def validate_flow_sde_window(
    time_grid: jax.Array | np.ndarray | Sequence[float],
    sde_step_indices: Sequence[int],
    *,
    noise_level: float = 0.7,
) -> float:
    """Validate that the score-corrected Flow-GRPO SDE mean preserves positive state coefficient.

    For forward time ``t in [0, 1)`` (noise scale ``sigma = 1 - t``, substituting
    ``sigmas[1] = 1 - dt_0`` in the ``1 - sigma`` denominator at ``t = 0``), the
    score-corrected SDE mean scales ``x_k`` by ``1 - a^2 * dt_k / (2 * (1 - sigma_denom))``.
    When that coefficient falls to ``<= 0``, the transition inverts ``x_k``
    (Liu et al., 2025, arXiv:2505.05470).

    Args:
        time_grid: 1D increasing time schedule of shape ``(num_steps + 1,)`` in ``[0, 1]``.
        sde_step_indices: Stochastic step indices within ``range(num_steps)``.
        noise_level: Non-negative SDE diffusion scale ``a``.

    Returns:
        Minimum ``x_k``-coefficient observed across ``sde_step_indices``.

    Raises:
        ValueError: If ``noise_level < 0`` or any stochastic step index is out of range or
            inverts ``x_k``.
    """
    if noise_level < 0.0:
        raise ValueError(f"noise_level must be non-negative, got {noise_level}")
    grid = np.asarray(time_grid, dtype=np.float64)
    if not sde_step_indices:
        return 1.0

    steps_eval = [
        (k, *_sde_step_state_coef_and_ceiling(grid, k, noise_level=noise_level))
        for k in sde_step_indices
    ]
    worst_k, worst_coef, a_max = min(steps_eval, key=lambda item: item[1])
    if worst_coef <= 0.0:
        raise ValueError(
            f"Flow-GRPO noise_level={noise_level:.3f} inverts state at step {worst_k} "
            f"(x-coefficient={worst_coef:.3f} <= 0); keep noise_level < {a_max:.3f} "
            "or place the stochastic window later in the schedule."
        )
    return worst_coef


def flow_sde_step_mean_std(
    x_k: jax.Array,
    v_k: jax.Array,
    t_k: jax.Array,
    dt_k: jax.Array,
    *,
    noise_level: float = 0.7,
) -> tuple[jax.Array, jax.Array]:
    """Compute score-corrected Flow-GRPO Gaussian transition ``(mean, std)`` on ``t in [0, 1)``.

    Matches the Flow-GRPO SDE discretization (Liu et al., 2025, arXiv:2505.05470): retains
    exact ``sigma = 1 - t`` in the numerator and drift terms, substitutes ``sigmas[1] = 1 - dt_0``
    in the ``1 - sigma`` denominator when ``sigma == 1`` (``t == 0``, so ``1 - sigmas[1] = dt_0``),
    and returns the unfloored standard deviation ``g * sqrt(dt)``.

    Args:
        x_k: State tensor at step ``k`` of shape ``(batch, ...)``.
        v_k: Velocity tensor ``dx/dt`` at step ``k`` matching ``x_k.shape``.
        t_k: Scalar or ``(batch,)`` forward time in ``[0, 1)``.
        dt_k: Positive step duration ``t_{k+1} - t_k``.
        noise_level: Non-negative SDE diffusion scale ``a``.

    Returns:
        Tuple ``(mean, std)`` broadcast-aligned with ``x_k``.
    """
    batch_size = x_k.shape[0]
    t_vec = jnp.broadcast_to(jnp.asarray(t_k, dtype=x_k.dtype), (batch_size,))
    dt_vec = jnp.broadcast_to(jnp.asarray(dt_k, dtype=x_k.dtype), (batch_size,))
    t_bcast = expand_dims_to_match(t_vec, x_k.ndim)
    dt_bcast = expand_dims_to_match(dt_vec, x_k.ndim)

    sigma = jnp.maximum(1.0 - t_bcast, 0.0)
    safe_dt = jnp.maximum(dt_bcast, 0.0)
    one_minus_sigma_denom = jnp.where(sigma >= 1.0, safe_dt, 1.0 - sigma)
    g = noise_level * safe_sqrt(safe_divide(sigma, one_minus_sigma_denom))
    g2 = jnp.square(g)

    x_coef = 1.0 - safe_divide(g2, 2.0 * sigma) * dt_bcast
    v_coef = (1.0 + safe_divide(g2 * (1.0 - sigma), 2.0 * sigma)) * dt_bcast
    mean = x_coef * x_k + v_coef * v_k
    std = jnp.broadcast_to(g * safe_sqrt(safe_dt), x_k.shape)
    return mean, std


def gaussian_transition_log_prob(
    x_next: jax.Array,
    mean: jax.Array,
    std: jax.Array,
) -> jax.Array:
    """Compute dimension-averaged isotropic Gaussian transition log-density per sample."""
    batch_size = x_next.shape[0]
    feat_dim = max(int(np.prod(x_next.shape[1:])), 1)
    std_full = jnp.broadcast_to(std, x_next.shape)
    positive = std_full > 0.0
    safe_std = jnp.where(positive, std_full, jnp.ones_like(std_full))
    safe_x = jnp.where(positive, x_next, mean)
    elem_lp = jnp.where(
        positive,
        distrax.Normal(loc=mean, scale=safe_std).log_prob(safe_x),
        jnp.zeros_like(x_next),
    )
    return jnp.mean(elem_lp.reshape(batch_size, feat_dim), axis=-1)


def gaussian_transition_kl(
    mean_p: jax.Array,
    mean_q: jax.Array,
    std: jax.Array,
) -> jax.Array:
    """Compute closed-form dimension-averaged Gaussian transition KL divergence.

    In Flow-GRPO (Liu et al., 2025, arXiv:2505.05470), the policy and reference
    transitions share identical diffusion variance ``std^2 = g^2 * dt``, yielding the
    analytical Gaussian KL ``0.5 * mean(((mean_p - mean_q) / std)^2)``. Because ``std^2``
    retains the factor ``dt``, a KL penalty weight ``beta_no_dt`` calibrated against an
    unscaled ``g^2`` denominator corresponds to ``GRPOConfig(beta=beta_no_dt * dt)``.
    """
    batch_size = mean_p.shape[0]
    feat_dim = max(int(np.prod(mean_p.shape[1:])), 1)
    std_full = jnp.broadcast_to(std, mean_p.shape)
    positive = std_full > 0.0
    safe_std = jnp.where(positive, std_full, jnp.ones_like(std_full))
    scaled_diff = jnp.where(positive, (mean_p - mean_q) / safe_std, jnp.zeros_like(mean_p))
    per_sample_sum = gaussian_kl_divergence(
        scaled_diff.reshape(batch_size, feat_dim),
        jnp.zeros((batch_size, feat_dim), dtype=mean_p.dtype),
        reduction="none",
    )
    return per_sample_sum / float(feat_dim)


def evaluate_flow_velocity(
    model: nnx.Module,
    x_k: jax.Array,
    t_vec: jax.Array,
    conditioning: Any | None,
    velocity_fn: Callable[..., jax.Array] | None = None,
) -> jax.Array:
    """Evaluate velocity ``v(x_k, t_vec)`` via custom callable, ``.velocity``, or ``__call__``."""
    if velocity_fn is not None:
        return velocity_fn(model, x_k, t_vec, conditioning)
    vel_method = getattr(model, "velocity", None)
    if callable(vel_method):
        raw_out: Any = vel_method(x_k, t_vec, conditioning=conditioning)
    elif conditioning is not None:
        raw_out = model(x_k, t_vec, conditioning=conditioning)
    else:
        raw_out = model(x_k, t_vec)
    return extract_model_prediction(
        raw_out,
        keys=FLOW_PREDICTION_KEYS,
    )


def _try_host_bool_mask(raw_mask: Any) -> np.ndarray | None:
    """Materialize a concrete boolean mask on the host, or ``None`` when traced."""
    try:
        return np.asarray(as_bool_mask(raw_mask), dtype=bool)
    except jax.errors.TracerArrayConversionError:
        return None


def _resolve_bounded_window_mask(
    cfg: FlowSDERolloutConfig,
    num_steps: int,
    window_bounds: tuple[int, int],
) -> tuple[jax.Array, tuple[int, int], np.ndarray | None]:
    """Resolve ``sde_step_mask`` when ``cfg.window_bounds`` is explicitly configured."""
    win_start, win_len = window_bounds
    if win_start + win_len > num_steps:
        raise ValueError(f"window_bounds={window_bounds} exceeds num_steps={num_steps}")
    derived_host = np.zeros((num_steps,), dtype=bool)
    derived_host[win_start : win_start + win_len] = True
    if cfg.sde_step_mask is None:
        return jnp.asarray(derived_host, dtype=jnp.bool_), window_bounds, derived_host

    mask_arr = as_bool_mask(jnp.asarray(cfg.sde_step_mask))
    if mask_arr.shape != (num_steps,):
        raise ValueError(f"sde_step_mask must have shape ({num_steps},), got {mask_arr.shape}")
    provided_host = _try_host_bool_mask(cfg.sde_step_mask)
    if provided_host is not None and not np.array_equal(provided_host, derived_host):
        raise ValueError("sde_step_mask disagrees with window_bounds")
    return mask_arr, window_bounds, provided_host


def _resolve_unbounded_step_mask(
    cfg: FlowSDERolloutConfig,
    num_steps: int,
) -> tuple[jax.Array, tuple[int, int] | None, np.ndarray | None]:
    """Resolve ``sde_step_mask`` and infer contiguous ``window_bounds`` when concrete."""
    if cfg.sde_step_mask is None:
        raise ValueError("FlowSDERolloutConfig requires sde_step_mask or window_bounds")
    mask_arr = as_bool_mask(jnp.asarray(cfg.sde_step_mask))
    if mask_arr.shape != (num_steps,):
        raise ValueError(f"sde_step_mask must have shape ({num_steps},), got {mask_arr.shape}")
    mask_host = _try_host_bool_mask(cfg.sde_step_mask)
    if mask_host is None:
        return mask_arr, None, None
    active_idx = [idx for idx, flag in enumerate(mask_host.tolist()) if flag]
    if not active_idx:
        return mask_arr, (0, 0), mask_host
    if active_idx[-1] - active_idx[0] + 1 == len(active_idx):
        return mask_arr, (active_idx[0], len(active_idx)), mask_host
    return mask_arr, None, mask_host


def _resolve_mask_and_window(
    cfg: FlowSDERolloutConfig,
    time_grid: jax.Array,
    num_steps: int,
) -> tuple[jax.Array, tuple[int, int] | None]:
    """Resolve boolean ``sde_step_mask`` and static contiguous ``window_bounds`` when concrete."""
    if cfg.window_bounds is not None:
        mask_arr, resolved_window, mask_host = _resolve_bounded_window_mask(
            cfg, num_steps, cfg.window_bounds
        )
    else:
        mask_arr, resolved_window, mask_host = _resolve_unbounded_step_mask(cfg, num_steps)

    if mask_host is not None:
        try:
            grid_host = np.asarray(time_grid, dtype=np.float64)
        except jax.errors.TracerArrayConversionError:
            pass
        else:
            stoch_indices = [idx for idx, flag in enumerate(mask_host.tolist()) if flag]
            validate_flow_sde_window(
                grid_host,
                stoch_indices,
                noise_level=cfg.noise_level,
            )

    return mask_arr, resolved_window


def rollout_flow_grpo_window(
    model: nnx.Module,
    x_init: jax.Array,
    time_grid: jax.Array,
    *,
    rngs: nnx.Rngs,
    config: FlowSDERolloutConfig | None = None,
) -> IterativeGenerationBatch:
    """Roll out a partial ODE-to-SDE Flow-GRPO trajectory window (Liu et al., arXiv:2505.05470).

    Deterministic steps (``sde_step_mask[k] == False``) advance via forward Euler and receive
    ``trajectory_mask[:, k] = 0.0``; stochastic steps (``sde_step_mask[k] == True``) sample from
    the score-corrected Gaussian SDE kernel and record per-step transition log-probabilities.

    Args:
        model: Flow model exposing ``velocity(x, t, conditioning=...)`` or ``__call__``.
        x_init: Initial Gaussian states at ``time_grid[0]`` of shape ``(batch, ...)``.
        time_grid: 1D increasing time schedule of shape ``(num_steps + 1,)``.
        rngs: Call-time NNX RNG container (reads ``rngs.sample()``).
        config: :class:`FlowSDERolloutConfig` specifying ``sde_step_mask`` or ``window_bounds``,
            ``noise_level``, ``conditioning``, and optional ``velocity_fn``.

    Returns:
        Typed ``IterativeGenerationBatch`` carrying ``trajectory_states``, ``time_grid``,
        optional sliced ``window_states`` / ``window_time_grid`` / ``window_start``,
        ``transition_log_probs``, and ``trajectory_mask``.

    Raises:
        ValueError: If ``time_grid`` or ``config`` dimensions are invalid or drift inverts state.
    """
    cfg = FlowSDERolloutConfig() if config is None else config
    time_arr = jnp.asarray(time_grid, dtype=x_init.dtype)
    if time_arr.ndim != 1 or time_arr.shape[0] < 2:
        raise ValueError(f"time_grid must be 1D with length >= 2, got shape {time_arr.shape}")
    num_steps = time_arr.shape[0] - 1
    step_flags, resolved_window = _resolve_mask_and_window(cfg, time_grid, num_steps)

    batch_size = x_init.shape[0]
    t_currs = time_arr[:-1]
    dts = time_arr[1:] - time_arr[:-1]
    sigmas_1d = jnp.maximum(1.0 - t_currs, 0.0)
    denom_1d = jnp.where(sigmas_1d >= 1.0, jnp.maximum(dts, 0.0), 1.0 - sigmas_1d)
    g2_1d = (cfg.noise_level**2) * safe_divide(sigmas_1d, denom_1d)
    x_coefs_1d = 1.0 - safe_divide(g2_1d, 2.0 * sigmas_1d) * dts
    invalid_schedule = jnp.any(dts <= 0.0) | jnp.any(step_flags & (x_coefs_1d <= 0.0))
    x_checked = error_if(
        x_init,
        invalid_schedule,
        "Flow-GRPO time_grid must be strictly increasing with positive SDE state coefficients.",
    )

    base_key = rngs.sample()
    graphdef, params, bn_rng_state, other_state = nnx.split(
        model,
        nnx.Param,
        (nnx.BatchStat, nnx.RngState),
        ...,
    )
    should_update = has_active_mutable_state(model, bn_rng_state, other_state)

    def scan_step(
        carry: tuple[nnx.State, nnx.State, jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[nnx.State, nnx.State, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        curr_bn_rng, curr_other, x_curr, key = carry
        t_k, dt_k, is_sde = inputs
        step_model = nnx.merge(graphdef, params, curr_bn_rng, curr_other)
        key, step_key = jax.random.split(key)
        t_vec = jnp.full((batch_size,), t_k, dtype=x_curr.dtype)
        v_k = evaluate_flow_velocity(
            step_model,
            x_curr,
            t_vec,
            cfg.conditioning,
            cfg.velocity_fn,
        )

        dt_bcast = expand_dims_to_match(
            jnp.full((batch_size,), dt_k, dtype=x_curr.dtype), x_curr.ndim
        )
        x_ode = x_curr + dt_bcast * v_k
        mean, std = flow_sde_step_mean_std(
            x_curr,
            v_k,
            t_vec,
            dt_k,
            noise_level=cfg.noise_level,
        )
        noise = jax.random.normal(step_key, x_curr.shape, dtype=x_curr.dtype)
        x_sde = mean + std * noise
        x_next = jnp.where(is_sde, x_sde, x_ode)
        lp = jnp.where(
            is_sde,
            gaussian_transition_log_prob(x_next, mean, std),
            jnp.zeros((batch_size,), dtype=x_curr.dtype),
        )
        _, _, next_bn_rng, next_other = nnx.split(
            step_model,
            nnx.Param,
            (nnx.BatchStat, nnx.RngState),
            ...,
        )
        return (next_bn_rng, next_other, x_next, key), (x_next, lp)

    (final_bn_rng, final_other, x_final, _), (next_states, step_lps) = jax.lax.scan(
        scan_step,
        (bn_rng_state, other_state, x_checked, base_key),
        (t_currs, dts, step_flags),
    )
    if should_update:
        nnx.update(model, final_bn_rng, final_other)

    traj_states = jnp.concatenate(
        [x_checked[:, None, ...], jnp.swapaxes(next_states, 0, 1)],
        axis=1,
    )
    time_grid_batched = jnp.broadcast_to(time_arr[None, :], (batch_size, num_steps + 1))
    metadata: dict[str, jax.Array] = {
        "trajectory_states": traj_states,
        "time_grid": time_grid_batched,
    }
    if resolved_window is not None:
        win_start, win_len = resolved_window
        metadata["window_states"] = jax.lax.dynamic_slice_in_dim(
            traj_states,
            win_start,
            win_len + 1,
            axis=1,
        )
        metadata["window_time_grid"] = jax.lax.dynamic_slice_in_dim(
            time_grid_batched,
            win_start,
            win_len + 1,
            axis=1,
        )
        metadata["window_start"] = jnp.full((batch_size,), win_start, dtype=jnp.int32)

    trans_lps = jnp.swapaxes(step_lps, 0, 1)
    traj_mask = jnp.broadcast_to(
        step_flags.astype(x_init.dtype)[None, :],
        (batch_size, num_steps),
    )
    step_indices = jnp.broadcast_to(
        jnp.arange(num_steps, dtype=jnp.int32)[None, :],
        (batch_size, num_steps),
    )
    gen_batch = GeneratedBatch(
        outputs=x_final,
        conditioning=cfg.conditioning,
        generation_metadata=metadata,
    )
    return IterativeGenerationBatch(
        generation=gen_batch,
        step_indices=step_indices,
        transition_log_probs=trans_lps,
        trajectory_mask=traj_mask,
    )
