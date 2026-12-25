# Checkpointing Callbacks

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.callbacks.checkpoint`

**Source:** `src/artifex/generative_models/training/callbacks/checkpoint.py`

## Overview

Model checkpointing callback that saves the model through substrax's
Orbax-backed store on the configured epoch cadence. Each checkpoint is written
at the trainer's global step, with the monitored metric in the record's
`metrics` and the epoch in its `epoch`. Retention and best-checkpoint selection
are the store's, over the monitored metric.

## CheckpointConfig

| Field | Default | Meaning |
| --- | --- | --- |
| `dirpath` | required | directory of the checkpoints |
| `monitor` | `"val_loss"` | name of the metric that decides |
| `mode` | `"min"` | `"min"` when lower is better, `"max"` when higher is better |
| `save_top_k` | `3` | how many checkpoints to keep, `-1` for all and `0` for none |
| `every_n_epochs` | `1` | look at the metric every n epochs |

The configuration is frozen and takes keyword arguments only.

## ModelCheckpoint

`ModelCheckpoint(config)` is a `BaseCallback`. The trainer it runs in must have an integer global
`step`, as the `SteppedTrainer` protocol says. Any other trainer raises a `TypeError`.

| Property | Type | Meaning |
| --- | --- | --- |
| `best_score` | `float \| None` | best value of the metric so far |
| `best_checkpoint_step` | `int \| None` | global step of the best checkpoint that is kept |
| `saved_checkpoint_steps` | `list[int]` | steps of the checkpoints that are kept |

## Usage

```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    CheckpointConfig,
    EarlyStoppingCallback,
    EarlyStoppingConfig,
    ModelCheckpoint,
)

checkpoint_dir = Path(tempfile.mkdtemp())
data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch."""
    return jnp.mean((model(batch["data"]) - batch["data"]) ** 2), {}


checkpoint = ModelCheckpoint(
    CheckpointConfig(dirpath=checkpoint_dir, monitor="val_loss", mode="min", save_top_k=2)
)
early_stopping = EarlyStoppingCallback(EarlyStoppingConfig(monitor="val_loss", patience=3))
trainer = Trainer(
    model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
    training_config=TrainingConfig(
        name="checkpointed",
        batch_size=32,
        num_epochs=4,
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
    ),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=CallbackList([checkpoint, early_stopping]),
)
trainer.train(train_data=data, num_epochs=4, batch_size=32, val_data=data)
print("kept", checkpoint.saved_checkpoint_steps, "best", checkpoint.best_checkpoint_step)
```

The metrics of `val_data` have the prefix `val_`. To monitor one that should grow, such as an
accuracy the loss function returns, set `monitor="val_accuracy"` and `mode="max"`.

## How It Works

1. **Metric Monitoring**: Tracks the specified metric (`monitor`) at the end of each epoch
2. **Orbax Save**: Saves the model state as the `model` item through substrax's
   `OrbaxCheckpointStore`, at the trainer's global step, with the metric in the
   record's `metrics` and the epoch in its `epoch`
3. **Retention Policy**: the store keeps the newest `save_top_k` checkpoints, which are
   the `save_top_k` best because a checkpoint is written only on improvement
4. **Best Tracking**: `best_checkpoint_step` is the store's `best_step` over the monitored metric

---

## Integration with Orbax

ModelCheckpoint writes through substrax's `OrbaxCheckpointStore`:

```python
from substrax.checkpoint import OrbaxCheckpointStore

model = nnx.Linear(8, 8, rngs=nnx.Rngs(1))
with OrbaxCheckpointStore(checkpoint_dir) as store:
    best = store.best_step("val_loss", mode="min")
    checkpoint = store.restore(best, templates={"model": nnx.state(model)})
nnx.update(model, checkpoint.items["model"])
print(checkpoint.metadata.metrics["val_loss"], checkpoint.metadata.epoch)
```

See [Checkpointing Guide](../user-guide/advanced/checkpointing.md) for the store's
full surface, including trainer checkpoints that carry optimizer state.
