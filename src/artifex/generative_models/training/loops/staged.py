"""Staged training loop using nnx.fori_loop for maximum performance.

This provides significant speedup by JIT-compiling the ENTIRE epoch
using nnx.fori_loop, eliminating Python loop overhead.

Key optimizations (matching pure JAX performance):
1. Entire epoch wrapped in @nnx.jit
2. nnx.fori_loop replaces Python loops inside JIT
3. jax.device_put pre-stages data on GPU (done by caller)
4. lax.dynamic_slice_in_dim for batching inside JIT
5. JIT function defined at module level to enable proper caching
6. Step passed dynamically inside fori_loop for proper scheduling (KL annealing, etc.)

Requirements:
    - Data must fit in GPU memory (~10% of VRAM recommended)
    - Objective signature: (model, batch, rng, step) -> (loss, metrics)
    - Metrics must be a stable mapping of JAX arrays across steps

Example:
    ```python
    from artifex.generative_models.training.loops import train_epoch_staged
    from artifex.generative_models.training.trainers import VAETrainer

    vae_trainer = VAETrainer(config)
    loss_fn = vae_trainer.create_loss_fn(loss_type="bce")

    # Stage data on GPU
    data = jax.device_put(train_images)

    # Train epoch - entire epoch JIT-compiled with nnx.fori_loop!
    # Step increments automatically inside the loop for proper KL annealing
    step, metrics = train_epoch_staged(model, opt, data, 128, rng, loss_fn)
    ```
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.training.objective import (
    LossFn,
    objective_module,
    objective_value_and_grad,
)


class _CachedEpochRunner(NamedTuple):
    """Cached epoch runner with its associated metrics structure."""

    run_epoch: Callable
    metric_keys: tuple[str, ...]


def _create_epoch_runner(
    loss_fn: LossFn,
    batch_size: int,
    num_batches: int,
    data_key: str,
) -> Callable:
    """Create a JIT-compiled epoch runner without strongly pinning ``loss_fn``.

    This factory function is cached in a ``WeakKeyDictionary`` keyed on
    ``loss_fn``. Capturing ``weakref.ref(loss_fn)`` avoids a value-to-key
    reference cycle so ephemeral loss closures and their compiled executables
    are reclaimed once callers drop them.
    """
    try:
        loss_fn_ref: Callable[[], LossFn | None] = weakref.ref(loss_fn)
    except TypeError:
        loss_fn_ref = lambda: loss_fn  # noqa: E731

    @nnx.jit
    def run_epoch(
        model: nnx.Module,
        objective: nnx.Module | None,
        optimizer: nnx.Optimizer,
        staged_data: jax.Array,
        epoch_rng: jax.Array,
        metric_totals: dict[str, jax.Array],
        base_step: jax.Array,
    ) -> dict[str, jax.Array]:
        """Run entire epoch - JIT-compiled with fori_loop inside."""
        resolved_loss_fn = loss_fn_ref()
        if resolved_loss_fn is None:
            msg = "Cached staged epoch runner invoked after its loss_fn was garbage collected."
            raise RuntimeError(msg)

        def body_fn(
            i: int,
            carry: tuple[nnx.Module, nnx.Module | None, nnx.Optimizer, dict[str, jax.Array]],
        ) -> tuple[nnx.Module, nnx.Module | None, nnx.Optimizer, dict[str, jax.Array]]:
            model, objective, optimizer, metric_totals = carry

            # Compute actual step for this batch (for KL annealing, etc.)
            step = base_step + jnp.asarray(i)

            # RNG for this step
            step_rng = jax.random.fold_in(epoch_rng, i)

            # Dynamic batch slicing inside JIT (no Python loop!)
            batch_data = jax.lax.dynamic_slice_in_dim(staged_data, i * batch_size, batch_size)
            batch = {data_key: batch_data}

            # Compute loss and gradients - step is passed dynamically!
            (_, metrics), grads = objective_value_and_grad(
                model, resolved_loss_fn if objective is None else objective, batch, step_rng, step
            )

            # Update model with gradients
            optimizer.update(model, grads)

            # Accumulate all metrics using tree_map (pytree-compatible)
            new_totals = jax.tree.map(lambda a, b: a + b, metric_totals, metrics)

            return model, objective, optimizer, new_totals

        # Initialize carry state
        init_carry = (model, objective, optimizer, metric_totals)

        # Run fori_loop - entire epoch compiled as single XLA computation!
        return nnx.fori_loop(0, num_batches, body_fn, init_carry)[-1]

    return run_epoch


# Weak-key cache of epoch runners keyed by loss_fn -> {(batch_size, num_batches, data_key): runner}
# (entries evict once callers drop loss_fn).
_epoch_runner_cache: weakref.WeakKeyDictionary[
    LossFn, dict[tuple[int, int, str], _CachedEpochRunner]
] = weakref.WeakKeyDictionary()


def _build_cached_epoch_runner(
    loss_fn: LossFn,
    subkey: tuple[int, int, str],
    model: nnx.Module,
    data: jax.Array,
    rng: jax.Array,
) -> _CachedEpochRunner:
    """Read the metric names from an abstract call and build a compiled epoch runner."""
    batch_size, num_batches, data_key = subkey
    probe_batch = {data_key: data[:batch_size]}
    probe_rng = jax.random.fold_in(rng, num_batches)
    objective = objective_module(loss_fn)

    def metrics_of(model: nnx.Module, objective: nnx.Module | None) -> dict[str, jax.Array]:
        evaluate = loss_fn if objective is None else objective
        return evaluate(model, probe_batch, probe_rng, jnp.array(0))[1]

    metric_keys = tuple(nnx.eval_shape(metrics_of, model, objective))
    run_epoch = _create_epoch_runner(loss_fn, batch_size, num_batches, data_key)
    return _CachedEpochRunner(run_epoch, metric_keys)


def _get_or_create_epoch_runner(
    loss_fn: LossFn,
    batch_size: int,
    num_batches: int,
    data_key: str,
    model: nnx.Module,
    data: jax.Array,
    rng: jax.Array,
) -> _CachedEpochRunner:
    """Get or create a cached epoch runner for the given configuration.

    The objective is traced for its metric names only when an entry is created.
    """
    subkey = (batch_size, num_batches, data_key)
    try:
        per_loss = _epoch_runner_cache.get(loss_fn)
    except TypeError:
        return _build_cached_epoch_runner(loss_fn, subkey, model, data, rng)
    if per_loss is None:
        per_loss = {}
        _epoch_runner_cache[loss_fn] = per_loss
    if subkey not in per_loss:
        per_loss[subkey] = _build_cached_epoch_runner(loss_fn, subkey, model, data, rng)
    return per_loss[subkey]


def train_epoch_staged(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    data: jax.Array,
    batch_size: int,
    rng: jax.Array,
    loss_fn: LossFn,
    base_step: int = 0,
    data_key: str = "image",
) -> tuple[int, dict[str, float]]:
    """Train one epoch with nnx.fori_loop - entire epoch JIT-compiled.

    This function uses nnx.jit + nnx.fori_loop to JIT-compile the ENTIRE epoch,
    eliminating Python loop overhead for maximum performance (100-500x speedup).

    The step counter increments inside the fori_loop, enabling proper KL annealing
    and other step-dependent schedules to work correctly.

    Args:
        model: NNX model to train (mutated in place)
        optimizer: NNX optimizer (mutated in place)
        data: Pre-staged data array, shape (N, ...)
        batch_size: Batch size
        rng: Epoch RNG key
        loss_fn: Step-aware objective. Signature:
            (model, batch, rng, step) -> (loss, metrics). The state of an objective that
            is an ``nnx.Module`` is updated in place.
        base_step: Starting step number (for scheduling)
        data_key: Key to use in batch dict (default: "image")

    Returns:
        (final_step, averaged_metrics)

    Example:
        vae_trainer = VAETrainer(config)
        loss_fn = vae_trainer.create_loss_fn(loss_type="bce")
        step, metrics = train_epoch_staged(model, opt, data, 128, rng, loss_fn)

        diffusion_trainer = DiffusionTrainer(noise_schedule, config)
        loss_fn = diffusion_trainer.create_loss_fn()
        step, metrics = train_epoch_staged(model, opt, data, 64, rng, loss_fn)
    """
    num_samples = data.shape[0]
    num_batches = num_samples // batch_size

    if num_batches == 0:
        return base_step, {}

    # Get cached epoch runner
    cached = _get_or_create_epoch_runner(
        loss_fn, batch_size, num_batches, data_key, model, data, rng
    )

    # Initialize zero accumulators matching the cached metrics structure
    init_metrics = {key: jnp.array(0.0) for key in cached.metric_keys}

    # Execute JIT-compiled epoch with base_step for proper scheduling
    total_metrics = cached.run_epoch(
        model, objective_module(loss_fn), optimizer, data, rng, init_metrics, jnp.array(base_step)
    )

    # Compute average metrics
    final_step = base_step + num_batches
    avg_metrics = {key: float(val) / num_batches for key, val in total_metrics.items()}

    return final_step, avg_metrics
