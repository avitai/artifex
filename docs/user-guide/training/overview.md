# Training Overview

The `Trainer` runs the steps of a training run: it shuffles the data, updates the model, validates, logs and saves checkpoints. This page says what each part does and where to read more. The [Training Guide](training-guide.md) shows how to change them.

## The Parts of a Run

```mermaid
graph LR
    CONFIG[TrainingConfig] --> TRAINER[Trainer]
    MODEL[Model] --> TRAINER
    LOSS[Loss function] --> TRAINER
    DATA[Data] --> TRAINER
    TRAINER --> CALLBACKS[Callbacks]
    TRAINER --> LOGS[Loggers]
    TRAINER --> CHECKPOINTS[Checkpoints]
```

| Part | What it does | Read more |
| --- | --- | --- |
| Model | Any `nnx.Module`, for example from `create_model` | [Model Factories](../../factory/index.md) |
| `TrainingConfig` | Batch size, epochs, optimizer, scheduler and checkpoints | [Configuration](configuration.md) |
| Loss function | `loss_fn(model, batch, rng, step)`, returns the loss and a dictionary of metrics | [Loss Functions](training-guide.md#loss-functions) |
| Family trainer | Supplies the loss of one model family, for example `VAETrainer` | [Training Systems](../../training/index.md#family-trainers) |
| `Trainer` | Compiles the training step and runs the loop | [Trainer API](../../api/training/trainer.md) |
| Callbacks | Run code around the steps and epochs, for example early stopping | [Callbacks](training-guide.md#callbacks) |
| Extensions | Add terms to the loss of a family trainer | [Extensions](../../guides/extensions.md) |

## A Complete Run

This trains a small VAE on synthetic images, validates after every epoch and saves checkpoints:

```python
import tempfile
from pathlib import Path

import jax
from flax import nnx

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    VAEConfig,
)
from artifex.generative_models.factory import create_model
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig

images = jax.random.uniform(jax.random.key(0), (640, 16, 16, 1))
train_data = {"image": images[:512]}
val_data = {"image": images[512:]}

model_config = VAEConfig(
    name="small_vae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(16, 16, 1),
        latent_dim=8,
        hidden_dims=(64,),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        latent_dim=8,
        output_shape=(16, 16, 1),
        hidden_dims=(64,),
        activation="relu",
    ),
)
run_dir = Path(tempfile.mkdtemp())
training_config = TrainingConfig(
    name="small_vae_training",
    batch_size=64,
    num_epochs=3,
    optimizer=OptimizerConfig(
        name="adamw", optimizer_type="adamw", learning_rate=1e-3, weight_decay=0.01
    ),
    scheduler=SchedulerConfig(
        name="warmup_cosine", scheduler_type="cosine", warmup_steps=8, min_lr_ratio=0.1
    ),
    checkpoint_dir=run_dir / "checkpoints",
    save_frequency=8,
)

model = create_model(config=model_config, rngs=nnx.Rngs(0))
loss_fn = VAETrainer(VAETrainingConfig()).create_loss_fn(loss_type="mse")
trainer = Trainer(model=model, training_config=training_config, rng=jax.random.key(0), loss_fn=loss_fn)

metrics = trainer.train(
    train_data=train_data,
    num_epochs=training_config.num_epochs,
    batch_size=training_config.batch_size,
    val_data=val_data,
)
print(f"step {trainer.step}: validation loss {metrics['loss']:.1f}")

samples = model.generate(n_samples=4, rngs=nnx.Rngs(1))
```

## What Happens in a Run

1. `train` shuffles the data for every epoch and cuts it into full batches. A last batch that is not full is left out.
2. Each step computes the loss and its gradients, and the optimizer updates the model's `nnx.Param` variables. The step is compiled on the first batch and reused for every batch of the same shape.
3. Every `val_interval` steps, and at the end of each epoch, `train` evaluates the model on `val_data`.
4. Every `save_frequency` steps it saves a checkpoint and deletes the oldest one above `max_checkpoints`.
5. After the last epoch it returns the metrics on `val_data`, or those of the last step when there is no validation data.

Other ways to run the same step:

| Method | Use it when |
| --- | --- |
| `train_epoch(steps)` | The data comes from a `train_data_loader` and does not fit in memory |
| `train_step(batch)` | You write the loop and want one update |
| `evaluate(data, batch_size)` | You want the metrics on a data set, averaged over its records |

## Optimizers and Schedules

`OptimizerConfig.optimizer_type` takes `adam`, `adamw`, `sgd`, `rmsprop`, `adagrad`, `lamb`, `radam` or `nadam`. `gradient_clip_norm` and `gradient_clip_value` limit the gradients and are off by default.

`SchedulerConfig` changes the learning rate during the run. [Training Factories](../../training/factory.md#scheduler-factory) lists its types and their settings. The `Trainer` supplies the length of the run where a schedule needs it.

For anything else, pass an optax optimizer to the `Trainer`. See [A Schedule of Your Own](training-guide.md#a-schedule-of-your-own).

## Logging

The `Trainer` keeps the metrics of every training step in `trainer.train_metrics`. They are the metrics that the loss function returns, plus `loss`.

Pass a `logger` for the progress messages and a `metrics_logger` for the numbers. A new run needs a checkpoint directory of its own, because the `Trainer` does not overwrite a saved step:

```python
import dataclasses

from artifex.generative_models.utils.logging import FileLogger, MetricsLogger

logger = FileLogger(name="small_vae", log_dir=run_dir / "logs")
metrics_logger = MetricsLogger(logger=logger)
trainer = Trainer(
    model=model,
    training_config=dataclasses.replace(
        training_config, checkpoint_dir=run_dir / "logged_checkpoints"
    ),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    logger=logger,
    metrics_logger=metrics_logger,
)
metrics = trainer.train(
    train_data=train_data,
    num_epochs=training_config.num_epochs,
    batch_size=training_config.batch_size,
    val_data=val_data,
)
```

[Logging](logging.md) covers the progress bar, TensorBoard and Weights & Biases callbacks.

## Sample Quality

The `Trainer` does not generate samples. Compute metrics such as the Fréchet distance yourself, after training or between two calls to `train`. They compare features of real and generated images. This example takes the features from the VAE's encoder to stay small. Published numbers use a fixed network trained on other data, such as Inception:

```python
from artifex.benchmarks.metrics.image import create_fid_metric
from artifex.benchmarks.metrics.precision_recall import create_precision_recall_metric


def encoder_features(images):
    """The latent means of the trained VAE."""
    mean, _ = model.encode(images)
    return mean


quality = MetricsLogger(
    logger=logger,
    metrics={
        "fid": create_fid_metric(nnx.Rngs(0), feature_extractor=encoder_features),
        "precision_recall": create_precision_recall_metric(
            nnx.Rngs(0), feature_extractor=encoder_features
        ),
    },
)
generated = model.generate(n_samples=128, rngs=nnx.Rngs(2))
scores = quality.compute_metrics(val_data["image"], generated, step=trainer.step)
print(scores)
```

[Benchmarks](../../benchmarks/index.md) lists the metrics.

## Checkpoints

A checkpoint holds the model, the optimizer state, the random key, and the state of the extensions and the loss. `load_checkpoint` continues the run from the newest one, or from the step you name. The new trainer needs the schedule length of the first run, because `train` would measure only the epochs that are left:

```python
scheduler = dataclasses.replace(
    training_config.scheduler, cycle_length=trainer.schedule_horizon
)
resumed = Trainer(
    model=create_model(config=model_config, rngs=nnx.Rngs(0)),
    training_config=dataclasses.replace(training_config, scheduler=scheduler),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
)
resumed.load_checkpoint()
print("resumed at step", resumed.step)
```

[Checkpointing](../advanced/checkpointing.md) has the details.

## Next Steps

- [Training Guide](training-guide.md) changes the data, the loss, the schedule and the loop.
- [Configuration](configuration.md) describes the configuration classes.
- [Advanced Features](advanced-features.md) covers gradient accumulation and 16-bit training.
- [Distributed Training](../advanced/distributed.md) uses several devices.
