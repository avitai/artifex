# Trainer API Reference

API reference for the low-level generic `Trainer`.

## Overview

`Trainer` is the shared low-level executor for NNX models when you already have
an explicit task or family objective.

It does not invent an objective from the model. Callers must provide a
step-aware objective with the signature:

```python
loss_fn(model, batch, rng, step) -> (loss, metrics)
```

That keeps the train-step boundary explicit and compatible with family-specific
trainer closures, callbacks, logging, and checkpointing.

## Constructor

```python
Trainer(
    model: nnx.Module,
    training_config: TrainingConfig,
    optimizer: optax.GradientTransformation | None = None,
    train_data_loader: Callable | None = None,
    workdir: str | None = None,
    rng: jax.Array | None = None,
    *,
    loss_fn: Callable,
    metrics_logger: MetricsLogger | None = None,
    logger: Logger | None = None,
    log_callback: Callable | None = None,
    callbacks: CallbackList | None = None,
    extensions: dict[str, Extension] | None = None,
)
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `nnx.Module` | NNX model to train. |
| `training_config` | `TrainingConfig` | Typed training configuration. |
| `optimizer` | `optax.GradientTransformation \| None` | Optional explicit optimizer. If omitted, one is built from `training_config`. |
| `train_data_loader` | `Callable \| None` | Optional batch loader for `train_epoch()`. |
| `workdir` | `str \| None` | Output/work directory; when `training_config.checkpoint_dir` is unset, checkpoints go to its `checkpoints` subdirectory. |
| `rng` | `jax.Array \| None` | Initial RNG key. Defaults to `jax.random.PRNGKey(0)`. |
| `loss_fn` | `Callable` | Required explicit objective: `loss_fn(model, batch, rng, step) -> (loss, metrics)`. |
| `metrics_logger` | `MetricsLogger \| None` | Optional structured metrics logger. |
| `logger` | `Logger \| None` | Optional general logger. |
| `log_callback` | `Callable \| None` | Optional callback for train/validation metric emission. |
| `callbacks` | `CallbackList \| None` | Optional training lifecycle callbacks. |
| `extensions` | `dict[str, Extension] \| None` | Extensions that only hold state, saved in checkpoints. A loss or model extension belongs in `model.extensions`, a callback in `callbacks`. |

### Example

```python
from artifex.generative_models.training import Trainer

trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
    workdir="./experiments/run-01",
)
```

## Methods

### train_step

Run one gradient-update step. The step is compiled once for each batch shape.

```python
def train_step(batch: dict[str, Any]) -> dict[str, Any]
```

Returns a metrics dictionary containing at least:

- `loss`
- `step`

The method:

- splits RNG state
- evaluates the explicit objective, which adds the losses of the extensions in `model.extensions`
- computes gradients for the model's `nnx.Param` variables
- updates parameters through the configured optimizer
- emits callback and logging hooks

### validate_step

Run one validation step without optimizer updates.

```python
def validate_step(batch: dict[str, Any]) -> dict[str, Any]
```

Returns validation metrics including `loss` and `step`.

### train_epoch

Train for one epoch through `train_data_loader`.

```python
def train_epoch(steps: int | None = None) -> dict[str, Any]
```

Returns epoch-averaged metrics. The epoch runs until the loader's iterator is exhausted, or
for `steps` batches when given.

Notes:

- requires `train_data_loader`
- uses `training_config.save_frequency` for checkpoint cadence during this path

### train

Run the full in-memory training loop backed by a `datarax.MemorySource`.

```python
def train(
    train_data: dict[str, Any],
    num_epochs: int,
    batch_size: int,
    val_data: dict[str, Any] | None = None,
    val_interval: int = 100,
) -> dict[str, Any]
```

This path:

- shuffles training data each epoch
- logs via `metrics_logger` and `logger` when configured
- validates every `val_interval` steps when validation data is given, and sends those metrics to
  `metrics_logger`
- validates again at the end of each epoch, and passes the metrics to the callbacks with a `val_`
  prefix
- drops the last batch of an epoch when it is smaller than `batch_size`
- saves built-in trainer checkpoints every `training_config.save_frequency` steps

### evaluate

Evaluate on in-memory data using the current explicit objective.

```python
def evaluate(data: dict[str, Any], batch_size: int) -> dict[str, Any]
```

Returns averaged evaluation metrics.

### save_checkpoint

Save the trainer state under a step in `checkpoint_dir`.

```python
def save_checkpoint(step: int | None = None) -> Path
```

The step defaults to the trainer's current step. The checkpoint goes through
substrax's Orbax store as named items beside a metadata record that names
artifex as the producer:

- `model`: the model state
- `optimizer`: the optimizer state
- `rng`: the RNG key
- `extensions` (when any trainer extension or objective holds leaves): the state
  of stateful `Trainer(extensions=...)` entries and of the objective

Returns the directory of the saved checkpoint. If you want best-model
checkpointing during training, use
[`ModelCheckpoint`](../../training/checkpoint.md) via callbacks.

Where and how often the trainer checkpoints is the configuration's:
`training_config.checkpoint_dir` is resolved by substrax's `resolve_checkpoint_dir`
(the configured directory, else `workdir/checkpoints`; with neither the trainer
checkpoints nowhere, and the store creates the directory on the first save), `save_frequency` is
the cadence of both `train()` and `train_epoch()`, and `max_checkpoints` is how
many steps the store keeps.

### load_checkpoint

Restore a checkpoint previously written by `save_checkpoint`.

```python
def load_checkpoint(step: int | None = None) -> None
```

The step defaults to the latest one in `checkpoint_dir`. Restores the model,
optimizer, RNG and extension state, and sets the trainer step. A step the
directory holds no checkpoint at raises the store's `CheckpointNotFoundError`,
and an empty directory a `FileNotFoundError`; the former is a `FileNotFoundError`
too.

### checkpoint_state

Return the checkpoint items, for storing trainer state beside application state.

```python
def checkpoint_state() -> dict[str, Any]
```

The items are `model`, `optimizer`, `rng`, and — when any trainer extension or
objective holds leaves — `extensions`, as `save_checkpoint` writes them. The
extensions in `model.extensions` are part of `model`. `extensions` holds the
state of stateful `Trainer(extensions=...)` entries and, in its entry
`objective`, the state that only the objective holds. The outer dictionary is
new on every call, but the `model` and `extensions` entries are live `nnx.State`
views whose Variables belong to the trainer: assigning to a leaf changes the
trainer. Copy the leaves first when you need a detached snapshot:

```python
snapshot = jax.tree.map(jnp.array, trainer.checkpoint_state())
```

### apply_checkpoint_state

Apply restored checkpoint items to the live trainer.

```python
def apply_checkpoint_state(payload: dict[str, Any], *, step: int) -> None
```

This is the state-application half of `load_checkpoint`. Use it to restore
trainer state saved beside application state, such as a data iterator's state
under the `data_iterator` item, and to check the checkpoint's record before any
live state changes:

```python
with OrbaxCheckpointStore(directory) as store:
    store.save(step, {**trainer.checkpoint_state(), "data_iterator": cursor})
    ...
    checkpoint = store.restore(
        step, templates={**trainer.checkpoint_state(), "data_iterator": cursor}
    )
    validate(checkpoint.metadata)  # application-owned; raise before mutating anything
    trainer.apply_checkpoint_state(checkpoint.items, step=checkpoint.step)
```

The payload must come from a restore against `checkpoint_state()` as the
templates; extra application-owned items are left alone. Required top-level and
extension keys are checked before mutating live state, though structural tree
mismatches during `nnx.update` are not transactional.

## Design Notes

- `Trainer` is intentionally low-level.
- It is appropriate when you already own the objective boundary.
- Family-specific trainers such as VAE, diffusion, flow, energy, or
  autoregressive trainers should build explicit objective closures and hand
  those to the shared training infrastructure when that boundary is useful.

For higher-level guidance, see:

- [Training Guide](../../user-guide/training/training-guide.md)
- [Training Overview](../../user-guide/training/overview.md)
- [Checkpointing Callbacks](../../training/checkpoint.md)
