"""Concrete adapters for the typed RL contract layer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.control_flow.errors import error_if

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.training.rl.flow_rollout import (
    evaluate_flow_velocity,
    flow_sde_step_mean_std,
    gaussian_transition_kl,
    gaussian_transition_log_prob,
    has_active_mutable_state,
)
from artifex.generative_models.training.rl.types import (
    GeneratedSequenceBatch,
    IterativeGenerationBatch,
    prepare_autoregressive_token_mask,
    SequenceRolloutBatch,
)


SequenceBatchLike = GeneratedSequenceBatch | SequenceRolloutBatch


def extract_logits_from_output(model_output: Any) -> jax.Array:
    """Extract logits from common sequence-model output shapes."""
    if isinstance(model_output, jax.Array):
        return model_output

    if isinstance(model_output, tuple | list) and model_output:
        return extract_logits_from_output(model_output[0])

    if isinstance(model_output, Mapping):
        logits = model_output.get("logits")
        if logits is not None:
            return logits

    logits_attr = getattr(model_output, "logits", None)
    if logits_attr is not None:
        return logits_attr

    msg = "sequence model output must be a logits array or expose a 'logits' field"
    raise TypeError(msg)


def extract_values_from_output(model_output: Any) -> jax.Array:
    """Extract value predictions from common actor-critic output shapes."""
    if isinstance(model_output, nnx.Variable):
        return model_output[...]

    if isinstance(model_output, tuple | list) and len(model_output) >= 2:
        values = model_output[1]
        return values if isinstance(values, jax.Array) else extract_values_from_output(values)

    if isinstance(model_output, Mapping):
        values = model_output.get("values", model_output.get("value"))
        if values is not None:
            return values

    values_attr = getattr(model_output, "values", None)
    if values_attr is not None:
        return values_attr

    value_attr = getattr(model_output, "value", None)
    if value_attr is not None:
        return value_attr

    msg = "actor-critic output must expose a 'values' or 'value' field"
    raise TypeError(msg)


class SequencePolicyAdapter:
    """Sequence log-prob scorer for autoregressive generative models."""

    def __init__(
        self,
        model: nnx.Module,
        *,
        model_kwargs_factory: Callable[[SequenceBatchLike], dict[str, Any]] | None = None,
        logits_extractor: Callable[[Any], jax.Array] | None = None,
    ) -> None:
        """Initialize the sequence log-prob scorer."""
        self.model = model
        self.model_kwargs_factory = model_kwargs_factory
        self.logits_extractor = logits_extractor or extract_logits_from_output

    def bind(self, model: nnx.Module) -> SequencePolicyAdapter:
        """Return an equivalent adapter bound to a different model instance."""
        return SequencePolicyAdapter(
            model,
            model_kwargs_factory=self.model_kwargs_factory,
            logits_extractor=self.logits_extractor,
        )

    def _run_model(self, batch: SequenceBatchLike) -> jax.Array:
        """Execute the wrapped model and return batch-aligned logits."""
        sequence_batch = batch.sequence_batch if isinstance(batch, SequenceRolloutBatch) else batch
        if sequence_batch.sequences.ndim != 2:
            msg = "SequencePolicyAdapter expects 2D token sequences with shape (batch, seq_len)"
            raise ValueError(msg)

        model_kwargs = (
            self.model_kwargs_factory(batch) if self.model_kwargs_factory is not None else {}
        )
        model_output = self.model(sequence_batch.sequences, **model_kwargs)
        logits = self.logits_extractor(model_output)

        if logits.shape[:2] != sequence_batch.sequences.shape:
            msg = (
                "sequence model logits must align with input sequences on batch/length: "
                f"{logits.shape[:2]} != {sequence_batch.sequences.shape}"
            )
            raise ValueError(msg)
        return logits

    def log_prob_distributions(self, batch: SequenceRolloutBatch) -> jax.Array:
        """Return per-token next-token log-prob distributions."""
        logits = self._run_model(batch)
        return nnx.log_softmax(logits[:, :-1, :], axis=-1)

    def action_log_probs(self, batch: SequenceRolloutBatch) -> jax.Array:
        """Return log-probabilities for the sampled autoregressive actions."""
        log_probs = self.log_prob_distributions(batch)
        return jnp.take_along_axis(
            log_probs,
            batch.sequences[:, 1:, None],
            axis=-1,
        ).squeeze(-1)

    def sequence_log_probs(self, batch: GeneratedSequenceBatch) -> jax.Array:
        """Return one average autoregressive log-prob score per sequence."""
        logits = self._run_model(batch)
        log_probs = nnx.log_softmax(logits[:, :-1, :], axis=-1)
        target_tokens = batch.sequences[:, 1:]
        per_token_log_probs = jnp.take_along_axis(
            log_probs,
            target_tokens[:, :, None],
            axis=-1,
        ).squeeze(-1)

        token_mask = prepare_autoregressive_token_mask(batch.sequences, batch.response_mask)
        masked_log_probs = per_token_log_probs * token_mask
        normalizer = jnp.maximum(jnp.sum(token_mask, axis=-1), 1.0)
        return jnp.sum(masked_log_probs, axis=-1) / normalizer


class SequenceValueHeadAdapter:
    """Sequence value-head adapter for autoregressive actor-critic models."""

    def __init__(
        self,
        model: nnx.Module,
        *,
        model_kwargs_factory: Callable[[SequenceRolloutBatch], dict[str, Any]] | None = None,
        value_extractor: Callable[[Any], jax.Array] | None = None,
    ) -> None:
        """Initialize the sequence value-head adapter."""
        self.model = model
        self.model_kwargs_factory = model_kwargs_factory
        self.value_extractor = value_extractor or extract_values_from_output

    def bind(self, model: nnx.Module) -> SequenceValueHeadAdapter:
        """Return an equivalent adapter bound to a different model instance."""
        return SequenceValueHeadAdapter(
            model,
            model_kwargs_factory=self.model_kwargs_factory,
            value_extractor=self.value_extractor,
        )

    def action_values(self, batch: SequenceRolloutBatch) -> jax.Array:
        """Return value estimates aligned with autoregressive next-token actions."""
        model_kwargs = (
            self.model_kwargs_factory(batch) if self.model_kwargs_factory is not None else {}
        )
        model_output = self.model(batch.sequences, **model_kwargs)
        values = self.value_extractor(model_output)

        if values.ndim == 3 and values.shape[-1] == 1:
            values = values.squeeze(-1)

        if values.shape == batch.sequences.shape:
            return values[:, :-1]

        if values.shape == batch.action_shape:
            return values

        msg = (
            "sequence value predictions must align with sequences or action tokens: "
            f"{values.shape} != {batch.sequences.shape} and {values.shape} != {batch.action_shape}"
        )
        raise ValueError(msg)


class FlowGRPOPolicyAdapter:
    """IterativePolicyAdapter scoring Flow-GRPO Gaussian SDE transitions (Liu et al., 2025)."""

    def __init__(
        self,
        model: nnx.Module,
        *,
        noise_level: float = 0.7,
        window_bounds: tuple[int, int] | None = None,
        velocity_fn: Callable[..., jax.Array] | None = None,
    ) -> None:
        """Initialize the Flow-GRPO policy adapter.

        Args:
            model: Wrapped flow matching model.
            noise_level: SDE diffusion scale matching rollout generation.
            window_bounds: Optional static ``(window_start, window_length)`` slicing
                ``trajectory_states`` when the rollout used a traced ``sde_step_mask``; must
                agree with any rollout window metadata and ``batch.trajectory_mask``.
            velocity_fn: Optional custom ``(model, x, t, conditioning) -> v`` callable.

        Raises:
            ValueError: If ``noise_level`` or ``window_bounds`` is negative.
        """
        if noise_level < 0.0:
            raise ValueError(f"noise_level must be non-negative, got {noise_level}")
        if window_bounds is not None and (window_bounds[0] < 0 or window_bounds[1] < 0):
            raise ValueError(
                f"window_bounds=(start, length) must be non-negative, got {window_bounds}"
            )
        self.model = model
        self.noise_level = float(noise_level)
        self.window_bounds = window_bounds
        self.velocity_fn = velocity_fn

    def bind(self, model: nnx.Module) -> FlowGRPOPolicyAdapter:
        """Return an equivalent adapter bound to ``model`` without mutating ``self``."""
        return FlowGRPOPolicyAdapter(
            model,
            noise_level=self.noise_level,
            window_bounds=self.window_bounds,
            velocity_fn=self.velocity_fn,
        )

    def _extract_trajectory_metadata(
        self,
        batch: IterativeGenerationBatch,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        metadata = batch.generation.generation_metadata or {}
        if "trajectory_states" not in metadata or "time_grid" not in metadata:
            raise ValueError(
                "FlowGRPOPolicyAdapter requires 'trajectory_states' and 'time_grid' "
                "in batch.generation.generation_metadata"
            )
        traj_states = metadata["trajectory_states"]
        time_grid = metadata["time_grid"]
        mask = (
            jnp.ones((batch.batch_size, batch.num_steps), dtype=traj_states.dtype)
            if batch.trajectory_mask is None
            else batch.trajectory_mask.astype(traj_states.dtype)
        )
        return traj_states, time_grid, mask

    @staticmethod
    def _check_window_against_metadata(
        metadata: dict[str, Any],
        window_bounds: tuple[int, int],
    ) -> None:
        """Reject ``window_bounds`` disagreeing with recorded rollout window metadata."""
        win_start, win_len = window_bounds
        if "window_states" in metadata:
            meta_len = int(metadata["window_states"].shape[1]) - 1
            if meta_len != win_len:
                raise ValueError(
                    f"FlowGRPOPolicyAdapter window_bounds={window_bounds} length disagrees with "
                    f"rollout window length {meta_len}"
                )
        if "window_start" in metadata:
            try:
                meta_start = int(np.asarray(metadata["window_start"])[0])
            except jax.errors.TracerArrayConversionError:
                return
            if meta_start != win_start:
                raise ValueError(
                    f"FlowGRPOPolicyAdapter window_bounds={window_bounds} start disagrees "
                    f"with rollout window_start={meta_start}"
                )

    def _validate_configured_window(
        self,
        batch: IterativeGenerationBatch,
        traj_states: jax.Array,
        window_bounds: tuple[int, int],
    ) -> jax.Array:
        """Verify ``window_bounds`` agrees with rollout metadata and ``batch.trajectory_mask``."""
        win_start, win_len = window_bounds
        num_steps = batch.num_steps
        if win_start + win_len > num_steps:
            raise ValueError(f"window_bounds={window_bounds} exceeds batch.num_steps={num_steps}")
        self._check_window_against_metadata(
            batch.generation.generation_metadata or {},
            window_bounds,
        )

        expected_1d = np.zeros((num_steps,), dtype=bool)
        expected_1d[win_start : win_start + win_len] = True
        if batch.trajectory_mask is not None:
            try:
                actual_host = np.asarray(batch.trajectory_mask) > 0
            except jax.errors.TracerArrayConversionError:
                mismatch = jnp.any((batch.trajectory_mask > 0) != jnp.asarray(expected_1d)[None, :])
                traj_states = error_if(
                    traj_states,
                    mismatch,
                    "FlowGRPOPolicyAdapter window_bounds disagrees with batch.trajectory_mask",
                )
            else:
                if not np.all(actual_host == expected_1d[None, :]):
                    raise ValueError(
                        f"FlowGRPOPolicyAdapter window_bounds={window_bounds} disagrees with "
                        "batch.trajectory_mask"
                    )
        return traj_states

    def _resolve_scan_window(
        self,
        batch: IterativeGenerationBatch,
        traj_states: jax.Array,
        time_grid: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array | int | None]:
        """Return ``(states_to_scan, grid_to_scan, window_start_or_none)``."""
        if self.window_bounds is not None:
            win_start, win_len = self.window_bounds
            checked_states = self._validate_configured_window(
                batch,
                traj_states,
                self.window_bounds,
            )
            return (
                jax.lax.dynamic_slice_in_dim(checked_states, win_start, win_len + 1, axis=1),
                jax.lax.dynamic_slice_in_dim(time_grid, win_start, win_len + 1, axis=1),
                win_start,
            )
        metadata = batch.generation.generation_metadata or {}
        if (
            "window_states" in metadata
            and "window_time_grid" in metadata
            and "window_start" in metadata
        ):
            return (
                metadata["window_states"],
                metadata["window_time_grid"],
                metadata["window_start"][0],
            )
        return traj_states, time_grid, None

    def transition_mean_std(
        self,
        batch: IterativeGenerationBatch,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-step Gaussian transition ``(mean, std)`` via window-sliced scan.

        Slices ``trajectory_states`` and ``time_grid`` to the contiguous stochastic window recorded
        in rollout ``window_states`` metadata when available, scanning only the active window steps
        without ``jax.lax.cond`` so reverse-mode compilation never stores per-step parameter copies
        and ``jax.vmap`` never broadcasts module state.

        Args:
            batch: Iterative generation batch containing ``trajectory_states`` and ``time_grid``.

        Returns:
            Tuple ``(means, stds)`` each of shape ``(batch, num_steps, *sample_shape)``.
        """
        traj_states, time_grid, mask = self._extract_trajectory_metadata(batch)
        conditioning = batch.generation.conditioning
        full_shape = (batch.batch_size, batch.num_steps, *traj_states.shape[2:])
        zeros_full = jnp.zeros(full_shape, dtype=traj_states.dtype)

        scan_states, scan_grid, win_start = self._resolve_scan_window(
            batch,
            traj_states,
            time_grid,
        )
        scan_steps = scan_states.shape[1] - 1
        if scan_steps == 0:
            return zeros_full, zeros_full

        x_currs = jnp.swapaxes(scan_states[:, :-1, ...], 0, 1)
        t_currs = jnp.swapaxes(scan_grid[:, :-1], 0, 1)
        dts = jnp.swapaxes(scan_grid[:, 1:] - scan_grid[:, :-1], 0, 1)

        graphdef, params, bn_rng_state, other_state = nnx.split(
            self.model,
            nnx.Param,
            (nnx.BatchStat, nnx.RngState),
            ...,
        )
        should_update = has_active_mutable_state(self.model, bn_rng_state, other_state)

        def mean_std_step(
            curr_carry: tuple[nnx.State, nnx.State],
            step_inputs: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[tuple[nnx.State, nnx.State], tuple[jax.Array, jax.Array]]:
            curr_bn_rng, curr_other = curr_carry
            x_k, t_k, dt_k = step_inputs
            mdl = nnx.merge(graphdef, params, curr_bn_rng, curr_other)
            v_k = evaluate_flow_velocity(
                mdl,
                x_k,
                t_k,
                conditioning,
                self.velocity_fn,
            )
            _, _, next_bn_rng, next_other = nnx.split(
                mdl,
                nnx.Param,
                (nnx.BatchStat, nnx.RngState),
                ...,
            )
            mean_std = flow_sde_step_mean_std(
                x_k,
                v_k,
                t_k,
                dt_k,
                noise_level=self.noise_level,
            )
            return (next_bn_rng, next_other), mean_std

        (final_bn_rng, final_other), (step_means, step_stds) = jax.lax.scan(
            mean_std_step,
            (bn_rng_state, other_state),
            (x_currs, t_currs, dts),
        )
        if should_update:
            nnx.update(self.model, final_bn_rng, final_other)

        win_means = jnp.swapaxes(step_means, 0, 1)
        win_stds = jnp.swapaxes(step_stds, 0, 1)
        if win_start is not None:
            full_means = jax.lax.dynamic_update_slice_in_dim(
                zeros_full, win_means, win_start, axis=1
            )
            full_stds = jax.lax.dynamic_update_slice_in_dim(zeros_full, win_stds, win_start, axis=1)
        else:
            full_means = win_means
            full_stds = win_stds

        active_bcast = expand_dims_to_match(mask > 0.0, traj_states.ndim)
        return (
            jnp.where(active_bcast, full_means, zeros_full),
            jnp.where(active_bcast, full_stds, zeros_full),
        )

    def transition_log_probs_and_mean_std(
        self,
        batch: IterativeGenerationBatch,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute ``(log_probs, means, stds)`` in a single windowed backbone pass."""
        traj_states, _, mask = self._extract_trajectory_metadata(batch)
        means, stds = self.transition_mean_std(batch)
        x_nexts = traj_states[:, 1:, ...]
        batch_size, num_steps = mask.shape
        feat_shape = x_nexts.shape[2:]
        flat_lps = gaussian_transition_log_prob(
            x_nexts.reshape((batch_size * num_steps, *feat_shape)),
            means.reshape((batch_size * num_steps, *feat_shape)),
            stds.reshape((batch_size * num_steps, *feat_shape)),
        ).reshape(batch_size, num_steps)
        log_probs = jnp.where(mask > 0.0, flat_lps, jnp.zeros_like(flat_lps))
        return log_probs, means, stds

    def transition_log_probs(self, batch: IterativeGenerationBatch) -> jax.Array:
        """Recompute transition log-probabilities ``(batch, num_steps)`` on active window steps."""
        log_probs, _, _ = self.transition_log_probs_and_mean_std(batch)
        return log_probs

    def transition_kl(
        self,
        batch: IterativeGenerationBatch,
        reference_adapter: FlowGRPOPolicyAdapter,
    ) -> jax.Array:
        """Compute closed-form Gaussian transition KL ``(batch, num_steps)`` against reference."""
        _, _, mask = self._extract_trajectory_metadata(batch)
        mean_p, std_p = self.transition_mean_std(batch)
        mean_q, _ = reference_adapter.transition_mean_std(batch)
        batch_size, num_steps = mask.shape
        feat_shape = mean_p.shape[2:]
        flat_kl = gaussian_transition_kl(
            mean_p.reshape((batch_size * num_steps, *feat_shape)),
            mean_q.reshape((batch_size * num_steps, *feat_shape)),
            std_p.reshape((batch_size * num_steps, *feat_shape)),
        ).reshape(batch_size, num_steps)
        return jnp.where(mask > 0.0, flat_kl, jnp.zeros_like(flat_kl))
