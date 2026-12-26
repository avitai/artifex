# Logging Callbacks

**Status:** `Supported runtime training surface`

**Modules:** `artifex.generative_models.training.callbacks.logging`,
`artifex.generative_models.training.callbacks.tensorboard`,
`artifex.generative_models.training.callbacks.progress`

**Sources:** `src/artifex/generative_models/training/callbacks/logging.py`,
`src/artifex/generative_models/training/callbacks/tensorboard.py`,
`src/artifex/generative_models/training/callbacks/progress.py`

| Callback | Configuration | Records to | Needs |
| --- | --- | --- | --- |
| `LoggerCallback` | `LoggerCallbackConfig` | any logger with `log_scalars` and `close` | nothing more |
| `WandbLoggerCallback` | `WandbLoggerConfig` | Weights & Biases | the `logging` extra |
| `TensorBoardLoggerCallback` | `TensorBoardLoggerConfig` | TensorBoard event files | the `logging` extra |
| `ProgressBarCallback` | `ProgressBarConfig` | the terminal | nothing more |

All but the TensorBoard callback are exported by `artifex.generative_models.training.callbacks`.
TensorBoard is imported from its own module, which raises an `ImportError` naming the extra when
TensorBoard is not installed.

## What a logging callback records

- Every `log_every_n_steps` steps it records the metrics of the step, at the global step.
- At the end of an epoch it records the metrics of the epoch as `epoch/<name>`, with the epoch's
  number as `epoch`, at the global step the epoch ended on. The trainer must have an integer
  `step`, as the `SteppedTrainer` protocol says, and any other trainer raises a `TypeError`.
- Metrics move from the device in one transfer, and only for a step that is recorded.
- Text and missing values are left out. A metric with more than one value raises a `ValueError`.
- The logger is closed when training ends.

## API Reference

::: artifex.generative_models.training.callbacks.logging.LoggerCallbackConfig
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.logging.LoggerCallback
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.logging.WandbLoggerConfig
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.logging.WandbLoggerCallback
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.tensorboard.TensorBoardLoggerConfig
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.tensorboard.TensorBoardLoggerCallback
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.progress.ProgressBarConfig
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.progress.ProgressBarCallback
    options:
      show_root_heading: true
      members_order: source

The bar has a total when the trainer has `steps_per_epoch`, which the shared `Trainer` sets.

## Example

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    LoggerCallback,
    LoggerCallbackConfig,
    ProgressBarCallback,
    ProgressBarConfig,
)
from artifex.generative_models.utils.logging import ConsoleLogger

data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch."""
    return jnp.mean((model(batch["data"]) - batch["data"]) ** 2), {}


trainer = Trainer(
    model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
    training_config=TrainingConfig(
        name="logged",
        batch_size=32,
        num_epochs=2,
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
    ),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=CallbackList(
        [
            LoggerCallback(
                ConsoleLogger(name="training"), LoggerCallbackConfig(log_every_n_steps=4)
            ),
            ProgressBarCallback(ProgressBarConfig(leave=False)),
        ]
    ),
)
trainer.train(train_data=data, num_epochs=2, batch_size=32, val_data=data)
```

The [logging guide](../user-guide/training/logging.md) has an example of each callback.

## Related Documentation

- [Training Systems](index.md)
- [Profiling Callbacks](profiling.md)
- [TensorBoard integration](../user-guide/integrations/tensorboard.md)
- [Weights & Biases integration](../user-guide/integrations/wandb.md)
