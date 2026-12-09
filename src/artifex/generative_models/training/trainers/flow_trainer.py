"""Flow matching trainer with explicit linear-path runtime semantics.

Provides specialized training utilities for flow matching models including:
- Linear Conditional Flow Matching over Gaussian noise/data interpolation
- Time sampling strategies (uniform, logit-normal, u-shaped)
- Thresholded minibatch entropic optimal transport coupling with masked-sample isolation

References:
    - Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023).
      Flow Matching for Generative Modeling. ICLR (arXiv:2210.02747).
    - Tong, A., Fatras, K., Malkin, N., Huguet, G., Zhang, Y., Rector-Brooks, J.,
      Wolf, G., & Bengio, Y. (2024). Improving and generalizing flow-based generative
      models with minibatch optimal transport. TMLR (arXiv:2302.00482).
    - Pooladian, A.-A., Ben-Hamu, H., Domingo-Enrich, C., Amos, B., Lipman, Y., &
      Chen, R. T. Q. (2023). Multisample Flow Matching: Straightening Flows with
      Minibatch Couplings. ICML (arXiv:2304.14772).
    - Cuturi, M. (2013). Sinkhorn Distances: Lightspeed Computation of Optimal
      Transport. NeurIPS, 26, 2292-2300.
    - Liu, X., Gong, C., & Liu, Q. (2023). Flow Straight and Fast: Learning to Generate
      and Transfer Data with Rectified Flow. ICLR (arXiv:2209.03003).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.math import safe_divide

from artifex.generative_models.training.utils import (
    expand_dims_to_match,
    extract_batch_data,
    extract_model_prediction,
    FLOW_PREDICTION_KEYS,
    reduce_masked_per_sample_loss,
    reshape_for_broadcast,
    sample_logit_normal,
    sample_u_shaped,
)


def _active_sample_mask(loss_mask: jax.Array | None, target_shape: tuple[int, ...]) -> jax.Array:
    """Return a boolean ``(batch_size,)`` mask identifying samples with positive mask weight."""
    batch_size = target_shape[0]
    if loss_mask is None:
        return jnp.ones((batch_size,), dtype=jnp.bool_)
    expanded = expand_dims_to_match(jnp.asarray(loss_mask), len(target_shape))
    broadcast_mask = jnp.broadcast_to(expanded > 0, target_shape)
    feature_axes = tuple(range(1, len(target_shape)))
    return jnp.any(broadcast_mask, axis=feature_axes) if feature_axes else broadcast_mask


def _sinkhorn_ot_coupling(
    cost: jax.Array,
    active_mask: jax.Array,
    *,
    rel_epsilon: float,
    max_iter: int,
    threshold: float,
) -> jax.Array:
    """Solve mean-cost-normalized log-domain entropic OT coupling over active minibatch rows.

    Note: ``calibrax.metrics.functional.sinkhorn_plan`` (``calibrax >= 0.1.30``) is the
    canonical public entropic OT coupling primitive across the stack; this private helper
    bridges ``FlowTrainer`` until the ``calibrax`` dependency floor advances past ``0.1.29``.
    """
    dtype = cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    pos_inf = jnp.asarray(jnp.inf, dtype=dtype)

    pair_active = active_mask[:, None] & active_mask[None, :]
    n_active = jnp.sum(active_mask.astype(dtype))
    valid = n_active > zero

    safe_count = jnp.maximum(n_active * n_active, jnp.ones((), dtype=dtype))
    mean_cost = jnp.where(
        valid,
        jnp.sum(jnp.where(pair_active, cost, zero)) / safe_count,
        jnp.ones((), dtype=dtype),
    )
    eps = jnp.asarray(rel_epsilon, dtype=dtype) * jnp.maximum(
        mean_cost,
        jnp.asarray(1e-6, dtype=dtype),
    )

    inv_active = safe_divide(jnp.ones((), dtype=dtype), n_active)
    target_marginal = jnp.where(active_mask & valid, inv_active, zero)
    log_marginal = jnp.where(
        active_mask & valid,
        -jnp.log(jnp.maximum(n_active, jnp.ones((), dtype=dtype))),
        zero,
    )

    masked_cost = jnp.where(active_mask[None, :], cost, pos_inf)
    row_min = jnp.where(valid, jnp.min(masked_cost, axis=1, keepdims=True), zero)
    shifted_cost = cost - row_min

    def plan_from_potentials(f: jax.Array, g: jax.Array) -> jax.Array:
        log_p = jnp.where(
            pair_active & valid,
            log_marginal[:, None]
            + log_marginal[None, :]
            + (f[:, None] + g[None, :] - shifted_cost) / eps,
            zero,
        )
        return jnp.where(pair_active & valid, jnp.exp(log_p), zero)

    def dual_step(g_prev: jax.Array) -> tuple[jax.Array, jax.Array]:
        terms_f = jnp.where(
            active_mask[None, :],
            log_marginal[None, :] + (g_prev[None, :] - shifted_cost) / eps,
            neg_inf,
        )
        raw_f = -eps * jax.nn.logsumexp(jnp.where(valid, terms_f, zero), axis=1)
        f_next = jnp.where(active_mask & valid, raw_f, zero)

        terms_g = jnp.where(
            active_mask[:, None],
            log_marginal[:, None] + (f_next[:, None] - shifted_cost) / eps,
            neg_inf,
        )
        raw_g = -eps * jax.nn.logsumexp(jnp.where(valid, terms_g, zero), axis=0)
        g_next = jnp.where(active_mask & valid, raw_g, zero)
        return f_next, g_next

    def row_error(f: jax.Array, g: jax.Array) -> jax.Array:
        row_sums = jnp.sum(plan_from_potentials(f, g), axis=1)
        return jnp.where(valid, jnp.sum(jnp.abs(row_sums - target_marginal)), zero)

    def keep_going(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        f_curr, g_curr, step = state
        return (step < max_iter) & (row_error(f_curr, g_curr) > threshold)

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        _, g_curr, step = state
        f_next, g_next = dual_step(g_curr)
        return f_next, g_next, step + jnp.int32(1)

    f_init, g_init = dual_step(jnp.zeros((cost.shape[1],), dtype=dtype))
    f_final, g_final, _ = jax.lax.while_loop(keep_going, body, (f_init, g_init, jnp.int32(1)))
    return plan_from_potentials(f_final, g_final)


@dataclass(slots=True)
class FlowTrainingConfig:
    """Configuration for flow matching training.

    Attributes:
        time_sampling: How to sample time values during training.
            - "uniform": Uniform sampling in [0, 1]
            - "logit_normal": Logit-normal (favors middle times)
            - "u_shaped": U-shaped (favors interpolation endpoints)
        logit_normal_loc: Location parameter for logit-normal sampling.
        logit_normal_scale: Scale parameter for logit-normal sampling.
        prediction_type: Regression target along the linear path ('velocity', 'x_start', 'noise').
        coupling: Minibatch pairing strategy ('independent' or 'sinkhorn').
        sinkhorn_epsilon: Relative entropic regularization scale multiplied by the mean
            active pairwise squared cost during minibatch OT coupling.
        sinkhorn_iters: Maximum number of log-domain Sinkhorn dual iterations.
        sinkhorn_threshold: L1 row-marginal error stopping threshold for Sinkhorn coupling.
    """

    time_sampling: Literal["uniform", "logit_normal", "u_shaped"] = "uniform"
    logit_normal_loc: float = 0.0
    logit_normal_scale: float = 1.0
    prediction_type: Literal["velocity", "x_start", "noise"] = "velocity"
    coupling: Literal["independent", "sinkhorn"] = "independent"
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iters: int = 500
    sinkhorn_threshold: float = 1e-4

    def __post_init__(self) -> None:
        """Validate Sinkhorn coupling hyperparameters."""
        if self.sinkhorn_epsilon <= 0.0:
            raise ValueError(f"sinkhorn_epsilon must be positive, got {self.sinkhorn_epsilon}")
        if self.sinkhorn_iters <= 0:
            raise ValueError(f"sinkhorn_iters must be positive, got {self.sinkhorn_iters}")
        if self.sinkhorn_threshold < 0.0:
            raise ValueError(
                f"sinkhorn_threshold must be non-negative, got {self.sinkhorn_threshold}"
            )


class FlowTrainer:
    """Flow matching trainer with modern training techniques.

    This trainer provides a JIT-compatible interface for training flow matching
    models. The train_step method takes model and optimizer as explicit arguments,
    allowing it to be wrapped with nnx.jit for performance.

    Features:
        - Explicit linear CFM objective
        - Non-uniform time sampling (logit-normal, u-shaped)
        - Thresholded minibatch entropic OT coupling isolated from zero-masked samples
        - Step-aware objective closure support for shared training infrastructure
    """

    __slots__ = ("config",)

    def __init__(
        self,
        config: FlowTrainingConfig | None = None,
    ) -> None:
        """Initialize flow matching trainer.

        Args:
            config: Flow training configuration.
        """
        self.config = config or FlowTrainingConfig()

    def sample_time(
        self,
        batch_size: int,
        key: jax.Array,
    ) -> jax.Array:
        """Sample time values according to configured strategy.

        Args:
            batch_size: Number of time values to sample.
            key: PRNG key for random sampling.

        Returns:
            Time values array of shape (batch_size, 1) in [0, 1].
        """
        if self.config.time_sampling == "uniform":
            return jax.random.uniform(key, (batch_size, 1))

        if self.config.time_sampling == "logit_normal":
            return sample_logit_normal(
                key,
                (batch_size, 1),
                loc=self.config.logit_normal_loc,
                scale=self.config.logit_normal_scale,
            )

        if self.config.time_sampling == "u_shaped":
            return sample_u_shaped(key, (batch_size, 1))

        return jax.random.uniform(key, (batch_size, 1))

    def compute_conditional_vector_field(
        self,
        x0: jax.Array,
        x1: jax.Array,
        t: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute interpolated point and target vector field.

        For linear interpolation path:
            x_t = (1 - t) * x0 + t * x1
            u_t = x1 - x0 (constant velocity)

        Args:
            x0: Source samples (noise), shape (batch, ...).
            x1: Target samples (data), shape (batch, ...).
            t: Time values, shape (batch, 1).

        Returns:
            Tuple of (x_t, u_t) where:
                - x_t: Interpolated points, shape (batch, ...)
                - u_t: Target velocity field, shape (batch, ...)
        """
        batch_size = t.shape[0]
        t_expanded = reshape_for_broadcast(t, batch_size, x0.ndim)
        x_t = (1 - t_expanded) * x0 + t_expanded * x1
        u_t = x1 - x0
        return x_t, u_t

    def couple_source_noise(
        self,
        x0: jax.Array,
        x1: jax.Array,
        key: jax.Array,
        *,
        loss_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Couple i.i.d. Gaussian source draws ``x0`` to active targets ``x1`` via Sinkhorn OT.

        When ``self.config.coupling == 'independent'``, returns ``x0`` unchanged. When
        ``self.config.coupling == 'sinkhorn'``, solves the mean-cost-normalized entropic
        optimal transport plan over active samples (rows/columns with positive ``loss_mask``)
        and samples categorical source indices per active target row while leaving masked
        rows on identity indices (Tong et al., 2024; Pooladian et al., 2023).

        Args:
            x0: Source Gaussian draws of shape ``(batch, ...)``.
            x1: Target data batch of shape ``(batch, ...)``.
            key: PRNG key for categorical coupling resampling.
            loss_mask: Optional per-sample or per-element loss mask broadcastable to ``x1``.

        Returns:
            Coupled source array of shape ``x0.shape``.
        """
        if self.config.coupling != "sinkhorn":
            return x0

        batch_size = x1.shape[0]
        feat_dim = max(int(np.prod(x1.shape[1:])), 1)
        active_mask = _active_sample_mask(loss_mask, x1.shape)

        x0_flat = jnp.where(
            active_mask[:, None],
            x0.reshape(batch_size, feat_dim),
            jnp.zeros((batch_size, feat_dim), dtype=x0.dtype),
        )
        x1_flat = jnp.where(
            active_mask[:, None],
            x1.reshape(batch_size, feat_dim),
            jnp.zeros((batch_size, feat_dim), dtype=x1.dtype),
        )
        diff = x0_flat[:, None, :] - x1_flat[None, :, :]
        cost = jnp.sum(jnp.square(diff), axis=-1) / float(feat_dim)

        plan = _sinkhorn_ot_coupling(
            cost,
            active_mask,
            rel_epsilon=self.config.sinkhorn_epsilon,
            max_iter=self.config.sinkhorn_iters,
            threshold=self.config.sinkhorn_threshold,
        )
        n_active = jnp.maximum(jnp.sum(active_mask.astype(cost.dtype)), 1.0)
        col_probs = n_active * plan.T
        logits = jnp.where(
            col_probs > 0.0,
            jnp.log(jnp.where(col_probs > 0.0, col_probs, 1.0)),
            -1e30,
        )
        sampled_indices = jax.random.categorical(key, logits, axis=-1)
        identity_indices = jnp.arange(batch_size, dtype=sampled_indices.dtype)
        coupled_indices = jnp.where(active_mask, sampled_indices, identity_indices)
        return x0[coupled_indices]

    def _select_target(self, x0: jax.Array, x1: jax.Array, u_t: jax.Array) -> jax.Array:
        if self.config.prediction_type == "velocity":
            return u_t
        if self.config.prediction_type == "x_start":
            return x1
        if self.config.prediction_type == "noise":
            return x0
        raise ValueError(f"Unsupported prediction_type: '{self.config.prediction_type}'")

    def compute_loss(
        self,
        model: nnx.Module,
        batch: dict[str, Any],
        key: jax.Array,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute flow matching loss with optional conditioning, mask, and Sinkhorn coupling.

        Args:
            model: Flow model to evaluate.
            batch: Batch dictionary with 'x', 'image', or 'data' key, plus optional
                'conditioning' and 'loss_mask' keys.
            key: PRNG key for sampling noise, time, and optional OT coupling.

        Returns:
            Tuple of (total_loss, metrics_dict).

        Raises:
            ValueError: If ``model.config.prediction_type`` disagrees with
                ``self.config.prediction_type``.
        """
        model_config = getattr(model, "config", None)
        model_pred_type = getattr(model_config, "prediction_type", None)
        if model_pred_type is not None and model_pred_type != self.config.prediction_type:
            raise ValueError(
                f"FlowTrainer prediction_type='{self.config.prediction_type}' disagrees with "
                f"model.config.prediction_type='{model_pred_type}'"
            )

        x1 = extract_batch_data(batch, keys=("x", "image", "data"))
        conditioning = batch.get("conditioning")
        loss_mask = batch.get("loss_mask")
        batch_size = x1.shape[0]
        active_samples = _active_sample_mask(loss_mask, x1.shape)
        active_bcast = reshape_for_broadcast(active_samples, batch_size, x1.ndim)
        x1_safe = jnp.where(active_bcast, x1, jnp.zeros_like(x1))

        time_key, noise_key, ot_key = jax.random.split(key, 3)
        t = self.sample_time(batch_size, time_key)
        custom_x0 = batch.get("x0", batch.get("noise"))
        if custom_x0 is not None:
            x0_raw = jnp.asarray(custom_x0, dtype=x1_safe.dtype)
            if x0_raw.shape != x1_safe.shape:
                msg = f"batch noise/x0 shape {x0_raw.shape} must match data shape {x1_safe.shape}"
                raise ValueError(msg)
        else:
            x0_raw = jax.random.normal(noise_key, x1_safe.shape, dtype=x1_safe.dtype)
        x0 = self.couple_source_noise(x0_raw, x1_safe, ot_key, loss_mask=loss_mask)

        x_t, u_t = self.compute_conditional_vector_field(x0, x1_safe, t)
        target = self._select_target(x0, x1_safe, u_t)

        t_vec = t.squeeze(-1)
        raw_out = (
            model(x_t, t_vec, conditioning=conditioning)
            if conditioning is not None
            else model(x_t, t_vec)
        )
        pred = extract_model_prediction(
            raw_out,
            keys=FLOW_PREDICTION_KEYS,
        )

        sq_err = jnp.square(pred - target)
        loss = reduce_masked_per_sample_loss(sq_err, loss_mask)
        return loss, {"loss": loss}

    def train_step(
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        batch: dict[str, Any],
        key: jax.Array,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Execute a single training step.

        Args:
            model: Flow model to train.
            optimizer: NNX optimizer for parameter updates.
            batch: Batch dictionary with "image" or "data" key.
            key: PRNG key for sampling.

        Returns:
            Tuple of (loss, metrics_dict).
        """

        def loss_fn(m: nnx.Module) -> tuple[jax.Array, dict[str, Any]]:
            return self.compute_loss(m, batch, key)

        (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        optimizer.update(model, grads)

        return loss, metrics

    def create_loss_fn(
        self,
    ) -> Callable[
        [nnx.Module, dict[str, Any], jax.Array, jax.Array],
        tuple[jax.Array, dict[str, Any]],
    ]:
        """Create a step-aware objective closure for shared training infrastructure.

        Returns:
            Function with signature: (model, batch, rng, step) -> (loss, metrics)
        """

        def loss_fn(
            model: nnx.Module,
            batch: dict[str, Any],
            rng: jax.Array,
            _step: jax.Array,
        ) -> tuple[jax.Array, dict[str, Any]]:
            del _step
            return self.compute_loss(model, batch, rng)

        return loss_fn
