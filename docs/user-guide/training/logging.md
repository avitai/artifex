# Training Logging

Callbacks record a training run. Put them in a `CallbackList` and pass it to the `Trainer`, whose
training loop calls them. The examples on this page share one small model:

```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer

run_dir = Path(tempfile.mkdtemp())
data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}
training_config = TrainingConfig(
    name="callbacks",
    batch_size=32,
    num_epochs=2,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
)


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch, and a second metric to record."""
    error = model(batch["data"]) - batch["data"]
    return jnp.mean(error**2), {"mean_absolute_error": jnp.mean(jnp.abs(error))}


def train_with(callbacks):
    """Train a small model for two epochs of eight steps with the given callbacks."""
    trainer = Trainer(
        model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
        training_config=training_config,
        rng=jax.random.key(0),
        loss_fn=loss_fn,
        callbacks=callbacks,
    )
    trainer.train(train_data=data, num_epochs=2, batch_size=32, val_data=data)
```

## Any Logger

`LoggerCallback` records metrics in any logger that has `log_scalars` and `close`, which every
logger in `artifex.generative_models.utils.logging` has:

```python
from artifex.generative_models.training.callbacks import (
    CallbackList,
    LoggerCallback,
    LoggerCallbackConfig,
)
from artifex.generative_models.utils.logging import ConsoleLogger

console = LoggerCallback(ConsoleLogger(name="training"), LoggerCallbackConfig(log_every_n_steps=4))
train_with(CallbackList([console]))
```

## What Is Recorded

| When | Names | Step |
| --- | --- | --- |
| every `log_every_n_steps` training steps | `loss` and the metrics of the loss function | the global step |
| the end of an epoch | `epoch/loss`, `epoch/val_loss` and so on, and `epoch` | the global step the epoch ended on |

The global step counts every update of the run. All rows share this axis, so a chart can show batch
and epoch metrics together, and the epoch is a value next to them.

- `prefix` goes in front of each metric name: `prefix="vae/"` records `vae/loss` and `epoch/vae/loss`.
- Metrics must be scalars. A metric with more values raises a `ValueError` that names it.
- Metrics are read from the device in one transfer, and only for the steps that are recorded.

## TensorBoard

TensorBoard and Weights & Biases are in the `logging` extra:

```bash
pip install "avitai-artifex[logging]"
```

The TensorBoard callback has a module of its own, because it can only be imported with the extra:

```python
from artifex.generative_models.training.callbacks.tensorboard import (
    TensorBoardLoggerCallback,
    TensorBoardLoggerConfig,
)

tensorboard = TensorBoardLoggerCallback(
    TensorBoardLoggerConfig(
        log_dir=str(run_dir / "tensorboard"),
        log_every_n_steps=4,
        flush_secs=60,
        max_queue=20,
    )
)
train_with(CallbackList([tensorboard]))
```

Run `tensorboard --logdir` on that directory to see the charts.
[TensorBoard integration](../integrations/tensorboard.md) adds a trace of the training step.

## Weights & Biases

```python
from artifex.generative_models.training.callbacks import WandbLoggerCallback, WandbLoggerConfig

wandb_run = WandbLoggerCallback(
    WandbLoggerConfig(
        project="artifex",
        name="experiment-01",
        tags=("baseline",),
        config={"learning_rate": 1e-2, "batch_size": 32},
        log_every_n_steps=4,
        mode="offline",
        log_dir=str(run_dir),
    )
)
train_with(CallbackList([wandb_run]))
```

`mode="offline"` keeps the run on disk and needs no account. Leave it out to send the run to
Weights & Biases. [W&B integration](../integrations/wandb.md) has more on the run's settings.

## Progress Bar

```python
from artifex.generative_models.training.callbacks import ProgressBarCallback, ProgressBarConfig

progress = ProgressBarCallback(ProgressBarConfig(show_eta=True, show_metrics=True, leave=False))
train_with(CallbackList([progress]))
```

| Setting | Meaning |
| --- | --- |
| `show_eta` | show the estimated time left |
| `show_metrics` | show the latest metrics, up to three |
| `leave` | keep an epoch's bar on the screen when the epoch ends |
| `disable` | show nothing |

The bar reads the metrics when it is drawn, from its own thread, and not at every step.

## Several At Once

```python
console = LoggerCallback(ConsoleLogger(name="combined"), LoggerCallbackConfig(log_every_n_steps=8))
train_with(CallbackList([console, ProgressBarCallback()]))
```

## Related Documentation

- [Logging callbacks reference](../../training/logging.md)
- [Profiling](profiling.md)
- [Training Guide](training-guide.md)
