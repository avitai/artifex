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
from calibrax.metrics.functional import sinkhorn_plan
from flax import nnx
from substrax.control_flow.errors import error_if
from substrax.math import safe_divide

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.losses.reduction import reduce_masked_per_sample_loss
from artifex.generative_models.core.model_outputs import (
    extract_model_prediction,
    FLOW_PREDICTION_KEYS,
)
from artifex.generative_models.training.utils import (
    extract_batch_data,
    require_matching_prediction_type,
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


def _sinkhorn_ot_coupling_with_status(
    cost: jax.Array,
    active_mask: jax.Array,
    *,
    rel_epsilon: float,
    max_iter: int,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Solve mean-cost-normalized entropic OT coupling and return convergence diagnostics.

    Delegates the log-domain Sinkhorn-Knopp solve to
    :func:`calibrax.metrics.functional.sinkhorn_plan` on ``stop_gradient(cost)`` so
    discrete minibatch pairing stays pure JAX (zero host callbacks, compatible with
    ``shard_map``, multi-device SPMD, and ``jax.export``) and never leaks solver
    tangents into upstream encoders. Unconverged active solves return a zero plan with
    ``converged = False`` so callers can fall back to unbiased independent pairing or
    explicitly opt into runtime failure.
    """
    cost_sg = jax.lax.stop_gradient(cost)
    dtype = cost_sg.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    pair_active = active_mask[:, None] & active_mask[None, :]
    n_active = jnp.sum(active_mask.astype(dtype))
    valid = n_active > zero

    safe_count = jnp.maximum(n_active * n_active, one)
    mean_cost = jnp.where(
        valid,
        jnp.sum(jnp.where(pair_active, cost_sg, zero)) / safe_count,
        one,
    )
    eps = jnp.asarray(rel_epsilon, dtype=dtype) * jnp.maximum(
        mean_cost,
        jnp.asarray(1e-6, dtype=dtype),
    )

    inv_active = safe_divide(one, n_active)
    target_marginal = jnp.where(active_mask & valid, inv_active, zero)
    result = sinkhorn_plan(
        cost_sg,
        a=target_marginal,
        b=target_marginal,
        regularization=eps,
        max_iter=max_iter,
        threshold=threshold,
    )
    converged = jnp.where(valid, result.converged, jnp.asarray(True))
    marginal_error = jnp.where(valid, result.marginal_error, zero)
    plan = jnp.where(valid & result.converged, result.plan, zero)
    return plan, converged, marginal_error


def _sinkhorn_ot_coupling(
    cost: jax.Array,
    active_mask: jax.Array,
    *,
    rel_epsilon: float,
    max_iter: int,
    threshold: float,
) -> jax.Array:
    """Solve mean-cost-normalized entropic OT coupling over active minibatch rows."""
    plan, _, _ = _sinkhorn_ot_coupling_with_status(
        cost,
        active_mask,
        rel_epsilon=rel_epsilon,
        max_iter=max_iter,
        threshold=threshold,
    )
    return plan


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
        sinkhorn_on_nonconvergence: Behavior when Sinkhorn does not reach
            ``sinkhorn_threshold`` within ``sinkhorn_iters``:
            - ``"fallback"`` (default): pure-JAX fallback to unbiased independent
              pairing with ``ot_converged=False`` in metrics (compatible with
              ``shard_map``, multi-device SPMD, ``jax.export``, and TPU).
            - ``"error"``: raise at runtime via :func:`substrax.control_flow.errors.error_if`.
    """

    time_sampling: Literal["uniform", "logit_normal", "u_shaped"] = "uniform"
    logit_normal_loc: float = 0.0
    logit_normal_scale: float = 1.0
    prediction_type: Literal["velocity", "x_start", "noise"] = "velocity"
    coupling: Literal["independent", "sinkhorn"] = "independent"
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iters: int = 500
    sinkhorn_threshold: float = 1e-4
    sinkhorn_on_nonconvergence: Literal["fallback", "error"] = "fallback"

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
        if self.sinkhorn_on_nonconvergence not in ("fallback", "error"):
            raise ValueError(
                "sinkhorn_on_nonconvergence must be 'fallback' or 'error', "
                f"got {self.sinkhorn_on_nonconvergence!r}"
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
        t_expanded = expand_dims_to_match(t.squeeze(-1), x0.ndim)
        x_t = (1 - t_expanded) * x0 + t_expanded * x1
        u_t = x1 - x0
        return x_t, u_t

    def _couple_source_noise_with_status(
        self,
        x0: jax.Array,
        x1: jax.Array,
        key: jax.Array,
        *,
        loss_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if self.config.coupling != "sinkhorn":
            return x0, jnp.asarray(True), jnp.zeros((), dtype=x0.dtype)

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

        plan, converged, marginal_error = _sinkhorn_ot_coupling_with_status(
            cost,
            active_mask,
            rel_epsilon=self.config.sinkhorn_epsilon,
            max_iter=self.config.sinkhorn_iters,
            threshold=self.config.sinkhorn_threshold,
        )
        if self.config.sinkhorn_on_nonconvergence == "error":
            plan = error_if(
                plan,
                ~converged,
                "Sinkhorn OT coupling did not converge within sinkhorn_iters; "
                "increase sinkhorn_iters or sinkhorn_epsilon.",
            )
        n_active = jnp.maximum(
            jnp.sum(active_mask.astype(cost.dtype)),
            jnp.ones((), dtype=cost.dtype),
        )
        col_probs = n_active * plan.T
        one = jnp.ones((), dtype=col_probs.dtype)
        zero = jnp.zeros((), dtype=col_probs.dtype)
        floor = jnp.asarray(jnp.finfo(col_probs.dtype).min, dtype=col_probs.dtype)
        logits = jnp.where(
            col_probs > zero,
            jnp.log(jnp.where(col_probs > zero, col_probs, one)),
            floor,
        )
        sampled_indices = jax.random.categorical(key, logits, axis=-1)
        identity_indices = jnp.arange(batch_size, dtype=sampled_indices.dtype)
        coupled_indices = jnp.where(active_mask & converged, sampled_indices, identity_indices)
        return x0[coupled_indices], converged, marginal_error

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
        rows on identity indices (Tong et al., 2024; Pooladian et al., 2023). If Sinkhorn
        does not converge, ``sinkhorn_on_nonconvergence='fallback'`` (the default) falls
        back purely on-device to unbiased independent pairing (``x0``), while
        ``'error'`` raises via :func:`substrax.control_flow.errors.error_if`.

        Args:
            x0: Source Gaussian draws of shape ``(batch, ...)``.
            x1: Target data batch of shape ``(batch, ...)``.
            key: PRNG key for categorical coupling resampling.
            loss_mask: Optional per-sample or per-element loss mask broadcastable to ``x1``.

        Returns:
            Coupled source array of shape ``x0.shape``.
        """
        coupled, _, _ = self._couple_source_noise_with_status(x0, x1, key, loss_mask=loss_mask)
        return coupled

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

        A model whose ``config.prediction_type`` differs from the trainer's is refused with a
        ``ValueError``.

        Args:
            model: Flow model to evaluate.
            batch: Batch dictionary with 'x', 'image', or 'data' key, plus optional
                'conditioning' and 'loss_mask' keys.
            key: PRNG key for sampling noise, time, and optional OT coupling.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        require_matching_prediction_type(model, self.config.prediction_type)

        x1 = extract_batch_data(batch, keys=("x", "image", "data"))
        conditioning = batch.get("conditioning")
        loss_mask = batch.get("loss_mask")
        batch_size = x1.shape[0]
        active_samples = _active_sample_mask(loss_mask, x1.shape)
        active_bcast = expand_dims_to_match(active_samples, x1.ndim)
        x1_safe = jnp.where(active_bcast, x1, jnp.zeros_like(x1))

        time_key, noise_key, ot_key = jax.random.split(key, 3)
        t = self.sample_time(batch_size, time_key)
        x0_raw = jax.random.normal(noise_key, x1_safe.shape, dtype=x1_safe.dtype)
        x0, ot_converged, ot_marginal_error = self._couple_source_noise_with_status(
            x0_raw, x1_safe, ot_key, loss_mask=loss_mask
        )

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
        metrics: dict[str, Any] = {"loss": loss}
        if self.config.coupling == "sinkhorn":
            metrics["ot_converged"] = ot_converged
            metrics["ot_marginal_error"] = ot_marginal_error
        return loss, metrics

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
