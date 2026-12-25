# Weights & Biases Integration

`WandbLoggerCallback` records a training run in Weights & Biases, and `WandbLogger` records values
outside a training loop. Both come with the `logging` extra:

```bash
pip install "avitai-artifex[logging]"
```

## Record A Run

```python
import tempfile

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    WandbLoggerCallback,
    WandbLoggerConfig,
)

log_dir = tempfile.mkdtemp()
data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch."""
    return jnp.mean((model(batch["data"]) - batch["data"]) ** 2), {}


callbacks = CallbackList(
    [
        WandbLoggerCallback(
            WandbLoggerConfig(
                project="my-project",
                name="experiment-1",
                tags=("vae", "baseline"),
                config={"learning_rate": 1e-2, "batch_size": 32},
                log_every_n_steps=2,
                mode="offline",
                log_dir=log_dir,
            )
        )
    ]
)
trainer = Trainer(
    model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
    training_config=TrainingConfig(
        name="wandb",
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

The run starts when the callback is built and ends with the training. `mode="offline"` keeps it on
disk, and `wandb sync` uploads it later. Leave `mode` out to send it while training.

Batch metrics and epoch metrics (`epoch/loss`, `epoch/val_loss`) are recorded at the global training
step, and the number of the epoch is the value `epoch`. To draw a chart over epochs, choose `epoch`
as its x-axis.

## Settings

| Setting | Meaning |
| --- | --- |
| `project`, `entity`, `name`, `tags`, `notes` | where the run appears and how it is labelled |
| `config` | hyperparameters recorded on the run |
| `mode` | `"online"`, `"offline"` or `"disabled"` |
| `resume` | W&B's policy for continuing a run |
| `log_dir` | directory of W&B's local files |
| `log_every_n_steps`, `log_on_epoch_end`, `prefix` | as in [Training Logging](../training/logging.md) |

## Outside A Training Loop

```python
from artifex.generative_models.utils.logging import WandbLogger

logger = WandbLogger(
    name="evaluation", project="my-project", mode="offline", log_dir=log_dir
)
logger.log_scalars({"test/loss": 0.12, "test/accuracy": 0.95}, step=16)
logger.close()
```

Sweeps, artifacts and the model registry are W&B features that artifex does not wrap. Use the
`wandb` package for them.
