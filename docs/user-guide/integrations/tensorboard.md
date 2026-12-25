# TensorBoard Integration

`TensorBoardLoggerCallback` writes a run's metrics to TensorBoard event files, and `JAXProfiler`
writes a trace of a few training steps that TensorBoard can open. Both are callbacks of the shared
`Trainer`. TensorBoard comes with the `logging` extra:

```bash
pip install "avitai-artifex[logging]"
```

## Record A Run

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
    JAXProfiler,
    ProfilingConfig,
)
from artifex.generative_models.training.callbacks.tensorboard import (
    TensorBoardLoggerCallback,
    TensorBoardLoggerConfig,
)

log_dir = Path(tempfile.mkdtemp())
data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch."""
    return jnp.mean((model(batch["data"]) - batch["data"]) ** 2), {}


callbacks = CallbackList(
    [
        TensorBoardLoggerCallback(
            TensorBoardLoggerConfig(log_dir=str(log_dir / "metrics"), log_every_n_steps=2)
        ),
        JAXProfiler(
            ProfilingConfig(log_dir=str(log_dir / "profile"), start_step=10, end_step=12)
        ),
    ]
)
trainer = Trainer(
    model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
    training_config=TrainingConfig(
        name="tensorboard",
        batch_size=32,
        num_epochs=2,
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
    ),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=callbacks,
)
trainer.train(train_data=data, num_epochs=2, batch_size=32, val_data=data)
```

Run `tensorboard --logdir` on the metrics directory. The trace needs TensorBoard's profiler plugin,
which is the separate package `xprof`.

## What Gets Logged

| Tag | Step |
| --- | --- |
| `loss` and the metrics of the loss function | every `log_every_n_steps` global steps |
| `epoch/loss`, the averages over an epoch's steps | the global step the epoch ended on |
| `epoch/val_loss`, the metrics of `val_data` | the global step the epoch ended on |
| `epoch` | the global step the epoch ended on |

The event files can be read back with TensorBoard's own reader:

```python
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

events = EventAccumulator(str(log_dir / "metrics"))
events.Reload()
for tag in ("loss", "epoch/val_loss"):
    print(tag, [(event.step, round(event.value, 3)) for event in events.Scalars(tag)])
```

## Settings

| Setting | Meaning |
| --- | --- |
| `log_dir` | directory of the event files |
| `log_every_n_steps` | record the metrics of every N-th training step |
| `log_on_epoch_end` | record the metrics of each epoch |
| `prefix` | text in front of each metric name |
| `flush_secs` | the longest time, in seconds, a value waits before it is written to disk |
| `max_queue` | the number of values that may wait before they are written to disk |

The callback records scalars. For images, histograms or text, write a `BaseCallback` that uses
TensorBoard's writer and add it to the `CallbackList`.

## Related Documentation

- [Training Logging](../training/logging.md)
- [Profiling](../training/profiling.md)
