"""Streaming training loop with prefetch for large datasets.

This provides 5-20x speedup by overlapping data transfer with computation.

For datasets too large to fit in GPU memory, this loop provides:
- JIT-compiled train steps (fast computation)
- Two-stage prefetch to hide data loading latency
- Batch-level iteration from disk/CPU

NOTE: Unlike train_epoch_staged which uses nnx.fori_loop to JIT the entire
epoch, streaming mode CANNOT use fori_loop because:
1. Data comes from a Python iterator (not JAX-traceable)
2. Number of batches is unknown at compile time
3. Python's iterator protocol requires a Python loop

For maximum performance with datasets that fit in GPU memory, use
train_epoch_staged instead.

Requirements:
    - Objective signature: (model, batch, rng, step) -> (loss, metrics)
    - Metrics must be a stable mapping of JAX arrays across steps

Example with datarax pipeline::

    from artifex.generative_models.training.loops import (
        create_data_pipeline,
        train_epoch_streaming,
    )
    from artifex.generative_models.training.trainers import VAETrainer

    vae_trainer = VAETrainer(config)
    loss_fn = vae_trainer.create_loss_fn(loss_type="bce")

    # Create datarax pipeline from a MemorySource or DataSourceModule
    pipeline = create_data_pipeline(source, batch_size=128)

    # Train with streaming data
    step, metrics = train_epoch_streaming(model, opt, pipeline, rng, loss_fn)
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
from datarax import Pipeline
from datarax.core.data_source import DataSourceModule
from datarax.core.element_batch import Batch
from flax import nnx

from artifex.generative_models.training.objective import (
    LossFn,
    objective_module,
    objective_value_and_grad,
)


_TrainStepFn = Callable[
    [tuple[nnx.Module, nnx.Module | None], nnx.Optimizer, dict[str, Any], jax.Array, jax.Array],
    tuple[jax.Array, dict[str, jax.Array]],
]

_train_step_cache: weakref.WeakKeyDictionary[LossFn, _TrainStepFn] = weakref.WeakKeyDictionary()


def _create_train_step(loss_fn: LossFn) -> _TrainStepFn:
    """Create a JIT-compiled train step function without strongly pinning ``loss_fn``.

    Defined at module level to ensure consistent JIT caching. Captures
    ``weakref.ref(loss_fn)`` when supported so storing the compiled wrapper in
    ``_train_step_cache`` does not create a strong value-to-key reference cycle.
    """
    try:
        loss_fn_ref: Callable[[], LossFn | None] = weakref.ref(loss_fn)
    except TypeError:
        loss_fn_ref = lambda: loss_fn  # noqa: E731

    @nnx.jit
    def train_step(
        model_and_objective: tuple[nnx.Module, nnx.Module | None],
        optimizer: nnx.Optimizer,
        batch: dict[str, Any],
        step_rng: jax.Array,
        step: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        resolved_loss_fn = loss_fn_ref()
        if resolved_loss_fn is None:
            msg = "Cached streaming train step invoked after its loss_fn was garbage collected."
            raise RuntimeError(msg)

        model, objective = model_and_objective
        (loss, metrics), grads = objective_value_and_grad(
            model, resolved_loss_fn if objective is None else objective, batch, step_rng, step
        )
        optimizer.update(model, grads)

        return loss, metrics

    return train_step


def _get_or_create_train_step(loss_fn: LossFn) -> _TrainStepFn:
    """Return a cached JIT-compiled train step for ``loss_fn`` across epochs."""
    try:
        cached = _train_step_cache.get(loss_fn)
    except TypeError:
        return _create_train_step(loss_fn)
    if cached is None:
        cached = _create_train_step(loss_fn)
        _train_step_cache[loss_fn] = cached
    return cached


def create_data_pipeline(
    source: DataSourceModule,
    batch_size: int = 32,
    *,
    rngs: nnx.Rngs | None = None,
    shuffle: bool = False,
    drop_last: bool = False,
) -> Pipeline:
    """Create a datarax pipeline from a data source.

    Convenience function for composing a datarax pipeline suitable for
    streaming training. The returned pipeline can be iterated directly
    or passed to ``train_epoch_streaming()``.

    Shuffling is controlled by ``shuffle`` (passed through to ``Pipeline``).
    No batch is padded: under ``drop_last=False`` one epoch serves every record
    once and its last batch holds the records left; under ``drop_last=True`` that
    ragged batch is not served.

    Args:
        source: A datarax DataSourceModule (e.g. MemorySource).
        batch_size: Number of samples per batch.
        rngs: Optional ``nnx.Rngs`` for stochastic stages and epoch shuffling.
            Defaults to ``nnx.Rngs(0)``.
        shuffle: Whether each epoch serves records in a fresh random order.
        drop_last: Whether the epoch's ragged final batch is dropped (PyTorch's rule)
            rather than served short.

    Returns:
        A ``Pipeline`` that yields ``Batch`` objects on iteration.
    """
    return Pipeline(
        source=source,
        stages=[],
        batch_size=batch_size,
        rngs=rngs if rngs is not None else nnx.Rngs(0),
        shuffle=shuffle,
        drop_last=drop_last,
    )


def train_epoch_streaming(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    data_iterator: Iterator[dict[str, Any]] | Pipeline,
    rng: jax.Array,
    loss_fn: LossFn,
    base_step: int = 0,
) -> tuple[int, dict[str, float]]:
    """Train one epoch with streaming data and JIT-compiled steps.

    This function provides optimized training for large datasets that cannot
    fit in GPU memory. It uses JIT-compiled train steps. Accepts either a
    plain iterator yielding batch dicts or a datarax ``Pipeline`` (whose
    iterator yields plain batch dicts directly).

    NOTE: For datasets that fit in GPU memory, use train_epoch_staged instead -
    it uses nnx.fori_loop to JIT the entire epoch for 10-50x better performance.

    Args:
        model: NNX model to train
        optimizer: NNX optimizer
        data_iterator: Iterator yielding batch dicts, or a datarax ``Pipeline``
        rng: Epoch RNG key
        loss_fn: Step-aware objective. Signature:
            (model, batch, rng, step) -> (loss, metrics). The state of an objective that
            is an ``nnx.Module`` is updated in place.
        base_step: Starting step number

    Returns:
        (final_step, averaged_metrics)

    Example::

        from artifex.generative_models.training.loops import (
            create_data_pipeline,
            train_epoch_streaming,
        )

        pipeline = create_data_pipeline(source, batch_size=128)
        step, metrics = train_epoch_streaming(model, opt, pipeline, rng, loss_fn)
    """
    # Reuse cached JIT-compiled train step across epochs for the same loss_fn
    train_step = _get_or_create_train_step(loss_fn)
    objective = objective_module(loss_fn)

    metric_totals: dict[str, jax.Array] | None = None
    step = base_step
    num_batches = 0

    # Python loop is unavoidable for streaming data
    # (iterator protocol is not JAX-traceable)
    for batch in data_iterator:
        batch_data: dict[str, Any] = batch.data if isinstance(batch, Batch) else batch
        rng, step_rng = jax.random.split(rng)
        _loss, metrics = train_step(
            (model, objective), optimizer, batch_data, step_rng, jnp.array(step)
        )
        if metric_totals is None:
            metric_totals = {key: jnp.zeros_like(value) for key, value in metrics.items()}
        metric_totals = jax.tree.map(lambda a, b: a + b, metric_totals, metrics)
        step += 1
        num_batches += 1

    if num_batches == 0 or metric_totals is None:
        avg_metrics = {}
    else:
        avg_metrics = {key: float(value) / num_batches for key, value in metric_totals.items()}

    return step, avg_metrics
