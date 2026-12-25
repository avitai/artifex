# Training Guide

This guide trains a small VAE with the `Trainer`, then shows how to change each part: the data, the loss, the learning rate, the callbacks and the loop itself. The blocks run in order as one program. The data is synthetic, so nothing has to be downloaded.

## Quick Start

Training needs a model, a `TrainingConfig` and a loss function. The generic `Trainer` has no loss of its own. `VAETrainer` supplies the one for VAEs:

```python
import jax
import jax.numpy as jnp
import numpy as np
import optax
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


def blob_images(n_images, seed):
    """Images of one bright spot at a random place, with values in [0, 1]."""
    rows, columns = np.random.default_rng(seed).uniform(4, 12, size=(2, n_images, 1, 1))
    grid = np.arange(16)
    distance = (grid[None, :, None] - rows) ** 2 + (grid[None, None, :] - columns) ** 2
    return np.exp(-distance / 8.0)[..., None].astype(np.float32)


train_data = {"image": blob_images(1024, seed=0)}
val_data = {"image": blob_images(256, seed=1)}

model_config = VAEConfig(
    name="blob_vae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(16, 16, 1),
        latent_dim=8,
        hidden_dims=(128, 64),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        latent_dim=8,
        output_shape=(16, 16, 1),
        hidden_dims=(64, 128),
        activation="relu",
    ),
)
optimizer_config = OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3)
training_config = TrainingConfig(
    name="blob_training", batch_size=64, num_epochs=5, optimizer=optimizer_config
)

model = create_model(config=model_config, rngs=nnx.Rngs(0))
loss_fn = VAETrainer(VAETrainingConfig(kl_annealing="none")).create_loss_fn(loss_type="mse")
trainer = Trainer(model=model, training_config=training_config, rng=jax.random.key(0), loss_fn=loss_fn)

before = trainer.evaluate(val_data, batch_size=64)
after = trainer.train(train_data=train_data, num_epochs=5, batch_size=64, val_data=val_data)
print(f"validation loss {before['loss']:.1f} before, {after['loss']:.1f} after")
```

`train` takes the number of epochs and the batch size as arguments. It shuffles the data for each epoch, drops the last batch when it is not full, and returns the metrics on `val_data` when you pass it.

The optimizer trains the model's `nnx.Param` variables. The training step is compiled on the first batch and reused for every batch of the same shape.

## Data

### Arrays in Memory

`train` and `evaluate` take a dictionary of arrays with one row per record. Scale the arrays to what the model and the loss expect before the call. The `"bce"` reconstruction loss takes values in [0, 1], for example.

### A Data Loader

For data that does not fit in memory, pass `train_data_loader` and call `train_epoch`. The loader is a function that takes the batch size and returns an iterator over the batches of one epoch. The last batch here is full, so the step compiles once:

```python
shuffle = np.random.default_rng(0)


def train_loader(batch_size):
    """Yield the full batches of one epoch in a new order."""
    images = train_data["image"]
    order = shuffle.permutation(len(images))
    for start in range(0, len(images) - batch_size + 1, batch_size):
        yield {"image": images[order[start : start + batch_size]]}


trainer = Trainer(
    model=create_model(config=model_config, rngs=nnx.Rngs(0)),
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    train_data_loader=train_loader,
)
for epoch in range(training_config.num_epochs):
    metrics = trainer.train_epoch()
    print(f"epoch {epoch + 1}: loss {metrics['loss']:.1f}")
```

`train_epoch` runs neither validation nor the epoch callbacks. Call `trainer.evaluate` yourself where you want it.

### Random Changes to the Data

Do random preprocessing inside the loss function. It receives a new key at every step, and the compiled step includes the work. This loss adds uniform noise to images that have 256 gray levels:

```python
def dequantized_loss(model, batch, rng, step):
    """The VAE loss on images with uniform noise of one gray level."""
    noise_key, loss_key = jax.random.split(rng)
    noise = jax.random.uniform(noise_key, batch["image"].shape) / 256.0
    return loss_fn(model, {**batch, "image": batch["image"] + noise}, loss_key, step)


trainer = Trainer(model=model, training_config=training_config, rng=jax.random.key(0), loss_fn=dequantized_loss)
metrics = trainer.train(train_data=train_data, num_epochs=1, batch_size=64)
```

## Loss Functions

A loss function has the signature `loss_fn(model, batch, rng, step)` and returns the loss and a dictionary of metrics. `step` counts the updates and is a traced integer, so use `jnp` functions on it.

### Your Own Loss

```python
def weighted_loss(model, batch, rng, step):
    """Reconstruction error plus a KL term whose weight grows over 100 steps."""
    outputs = model(batch["image"], rngs=nnx.Rngs(sample=rng))
    error = jnp.square(outputs["reconstructed"] - batch["image"])
    reconstruction = jnp.mean(jnp.sum(error, axis=(1, 2, 3)))
    mean, log_var = outputs["mean"], outputs["log_var"]
    kl = -0.5 * jnp.mean(jnp.sum(1 + log_var - jnp.square(mean) - jnp.exp(log_var), axis=-1))
    weight = jnp.minimum(step / 100, 1.0)
    return reconstruction + weight * kl, {"reconstruction": reconstruction, "kl": kl}


trainer = Trainer(model=model, training_config=training_config, rng=jax.random.key(0), loss_fn=weighted_loss)
metrics = trainer.train(train_data=train_data, num_epochs=1, batch_size=64)
print({name: round(float(metrics[name]), 2) for name in ("reconstruction", "kl")})
```

To add a term to an existing loss, write an extension and give it to the family trainer. See [Extensions](../../guides/extensions.md).

### Several Tasks

Train on several tasks by adding their losses in one function. Put the data of every task in the batch:

```python
TASK_WEIGHTS = {"reconstruct": 1.0, "denoise": 0.5}


def multi_task_loss(model, batch, rng, step):
    """Reconstruct the images from themselves and from noisy copies."""
    noise_key, sample_key = jax.random.split(rng)
    sample_rngs = nnx.Rngs(sample=sample_key)
    noisy = batch["image"] + 0.1 * jax.random.normal(noise_key, batch["image"].shape)
    inputs = {"reconstruct": batch["image"], "denoise": noisy}
    losses = {
        task: jnp.mean(
            jnp.square(model(images, rngs=sample_rngs)["reconstructed"] - batch["image"])
        )
        for task, images in inputs.items()
    }
    total = jnp.sum(jnp.stack([TASK_WEIGHTS[task] * loss for task, loss in losses.items()]))
    return total, losses


trainer = Trainer(model=model, training_config=training_config, rng=jax.random.key(0), loss_fn=multi_task_loss)
metrics = trainer.train(train_data=train_data, num_epochs=1, batch_size=64)
```

## Learning Rate Schedules

### Schedules from the Configuration

A `SchedulerConfig` scales the learning rate of the optimizer. This one warms up for 20 steps and then follows a cosine down to a tenth of the peak:

```python
scheduled_config = TrainingConfig(
    name="scheduled_training",
    batch_size=64,
    num_epochs=5,
    optimizer=optimizer_config,
    scheduler=SchedulerConfig(
        name="warmup_cosine", scheduler_type="cosine", warmup_steps=20, min_lr_ratio=0.1
    ),
)
trainer = Trainer(model=model, training_config=scheduled_config, rng=jax.random.key(0), loss_fn=loss_fn)
trainer.train(train_data=train_data, num_epochs=5, batch_size=64)

print("steps in the schedule:", trainer.schedule_horizon)
print("learning rates:", [f"{float(trainer.schedule(step)):.1e}" for step in (0, 20, 80)])
```

`cycle_length` is not set, so the cosine spans the run. `train` knows its length once it has the data. Set `cycle_length`, or `total_steps` for the linear, polynomial and one-cycle schedules, to choose the length yourself. A loop over `train_epoch` needs it set. [Configuration](configuration.md) lists the scheduler types.

### A Schedule of Your Own

Any optax schedule works. Build the optimizer with it and pass the optimizer to the `Trainer`, which then ignores the optimizer and scheduler of the configuration:

```python
warmup_hold_decay = optax.join_schedules(
    schedules=[
        optax.linear_schedule(init_value=0.0, end_value=1e-3, transition_steps=20),
        optax.constant_schedule(1e-3),
        optax.cosine_decay_schedule(init_value=1e-3, decay_steps=40, alpha=0.1),
    ],
    boundaries=[20, 40],
)
trainer = Trainer(
    model=model,
    training_config=training_config,
    optimizer=optax.adam(warmup_hold_decay),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
)
metrics = trainer.train(train_data=train_data, num_epochs=5, batch_size=64)
```

## Gradient Clipping and Accumulation

`gradient_clip_norm` of the `OptimizerConfig` limits the global norm of the gradients. It is off by default:

```python
clipped_config = TrainingConfig(
    name="clipped_training",
    batch_size=64,
    num_epochs=1,
    optimizer=OptimizerConfig(
        name="clipped_adam", optimizer_type="adam", learning_rate=1e-3, gradient_clip_norm=1.0
    ),
)
trainer = Trainer(model=model, training_config=clipped_config, rng=jax.random.key(0), loss_fn=loss_fn)
metrics = trainer.train(train_data=train_data, num_epochs=1, batch_size=64)
```

To reach a batch size that does not fit in memory, average the gradients of several small batches before each update. `optax.MultiSteps` does this inside the optimizer:

```python
trainer = Trainer(
    model=model,
    training_config=training_config,
    optimizer=optax.MultiSteps(optax.adam(1e-3), every_k_schedule=4).gradient_transformation(),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
)
# Batches of 16 and one update for every four of them: an effective batch size of 64
metrics = trainer.train(train_data=train_data, num_epochs=1, batch_size=16)
```

[Advanced Features](advanced-features.md#gradient-accumulation) covers accumulation in a custom loop, and [dynamic loss scaling](advanced-features.md#dynamic-loss-scaling) for 16-bit training.

## Callbacks

Callbacks run around the compiled step. Pass them to the `Trainer` in a `CallbackList`.

### Early Stopping and the Best Checkpoint

`EarlyStoppingCallback` comes from substrax. `ModelCheckpoint` saves the model when the monitored metric improves and keeps the last `save_top_k` of those saves:

```python
import tempfile
from pathlib import Path

from artifex.generative_models.training.callbacks import (
    CallbackList,
    CheckpointConfig,
    EarlyStoppingCallback,
    EarlyStoppingConfig,
    ModelCheckpoint,
)

run_dir = Path(tempfile.mkdtemp())

early_stopping = EarlyStoppingCallback(
    EarlyStoppingConfig(monitor="val_loss", min_delta=0.1, patience=3)
)
best_model = ModelCheckpoint(
    CheckpointConfig(dirpath=run_dir / "best", monitor="val_loss", save_top_k=3)
)
trainer = Trainer(
    model=model,
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=CallbackList([early_stopping, best_model]),
)
trainer.train(train_data=train_data, num_epochs=50, batch_size=64, val_data=val_data)
print("stopped in epoch", early_stopping.stopped_epoch, "best step", best_model.best_checkpoint_step)
```

The metrics of `val_data` reach the callbacks with the prefix `val_`. The other metrics of an epoch are the averages over its steps. Early stopping also ends the run when the metric is not finite. Set `divergence_threshold` to end it when the metric grows past a value.

### Logging

| Callback | Output | Needs |
| --- | --- | --- |
| `ProgressBarCallback` | progress in the terminal | nothing |
| `LoggerCallback` | any artifex `Logger` | nothing |
| `TensorBoardLoggerCallback` | TensorBoard event files | the `logging` extra |
| `WandbLoggerCallback` | Weights & Biases | the `logging` extra |

```python
from artifex.generative_models.training.callbacks import LoggerCallback, LoggerCallbackConfig
from artifex.generative_models.utils.logging import ConsoleLogger

trainer = Trainer(
    model=model,
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=CallbackList(
        [LoggerCallback(ConsoleLogger(name="training"), LoggerCallbackConfig(log_every_n_steps=8))]
    ),
)
metrics = trainer.train(train_data=train_data, num_epochs=1, batch_size=64)
```

[Logging](logging.md) has the settings of each callback.

### Profiling

`JAXProfiler` records a trace of a few steps and `MemoryProfiler` records the device memory during the run. See [Profiling](profiling.md).

## Checkpoints

### Saving and Resuming

Give the `Trainer` a `workdir`, or set `checkpoint_dir` in the configuration. `train` and `train_epoch` then save every `save_frequency` steps and keep the newest `max_checkpoints`. A checkpoint holds the model, the optimizer state, the random key and the state of the loss:

```python
checkpointed_config = TrainingConfig(
    name="checkpointed_training",
    batch_size=64,
    num_epochs=2,
    optimizer=optimizer_config,
    save_frequency=16,
    max_checkpoints=2,
)


def build_trainer():
    """The same model, configuration and loss for the first run and for the resumed one."""
    return Trainer(
        model=create_model(config=model_config, rngs=nnx.Rngs(0)),
        training_config=checkpointed_config,
        rng=jax.random.key(0),
        loss_fn=loss_fn,
        workdir=str(run_dir),
    )


trainer = build_trainer()
trainer.train(train_data=train_data, num_epochs=2, batch_size=64)

resumed = build_trainer()
resumed.load_checkpoint()  # the newest one, or load_checkpoint(step)
print("resumed at step", resumed.step)
metrics = resumed.train(train_data=train_data, num_epochs=1, batch_size=64)
```

`save_checkpoint` saves at any time.

### Loading a Model Only

The checkpoints are written with substrax's `OrbaxCheckpointStore`. Open the store to load the model without a `Trainer`:

```python
from substrax.checkpoint import OrbaxCheckpointStore

restored = create_model(config=model_config, rngs=nnx.Rngs(0))
with OrbaxCheckpointStore(run_dir / "best") as store:
    step = store.best_step("val_loss", mode="min")
    checkpoint = store.restore(step, templates={"model": nnx.state(restored)})
nnx.update(restored, checkpoint.items["model"])
print("best validation loss", round(checkpoint.metadata.metrics["val_loss"], 1))
```

More in [Checkpointing](../advanced/checkpointing.md).

## Training in Stages

`train` can be called again on the same trainer. The model, the optimizer state and the step count carry over, so a curriculum is one call per stage:

```python
peak = train_data["image"].reshape(len(train_data["image"]), -1).argmax(axis=1)
is_central = np.abs(peak // 16 - 8) <= 2  # spots near the middle rows
stages = [
    ({"image": train_data["image"][is_central]}, 2),
    (train_data, 3),
]

trainer = Trainer(
    model=create_model(config=model_config, rngs=nnx.Rngs(0)),
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=loss_fn,
)
for stage_data, num_epochs in stages:
    trainer.train(train_data=stage_data, num_epochs=num_epochs, batch_size=64)
    print(f"step {trainer.step}: loss {trainer.evaluate(val_data, batch_size=64)['loss']:.1f}")
```

A stage with another batch size compiles the step once more. For another learning rate, use a schedule that changes at the right step.

## Custom Loops

Write the loop yourself when the `Trainer` does not fit, for example with two optimizers. `nnx.Optimizer` holds the optimizer state, and `nnx.jit` updates the model and the optimizer in place:

```python
model = create_model(config=model_config, rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)


@nnx.jit
def train_step(model, optimizer, batch, key, step):
    """One update; returns the loss and the norm of the gradients."""
    (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, batch, key, step)
    optimizer.update(model, grads)
    return loss, optax.global_norm(grads)


key = jax.random.key(0)
step = 0
for epoch in range(5):
    losses = []
    for batch in train_loader(64):
        loss, grad_norm = train_step(
            model, optimizer, batch, jax.random.fold_in(key, step), jnp.asarray(step)
        )
        losses.append(loss)
        step += 1
    print(f"epoch {epoch + 1}: loss {jnp.mean(jnp.stack(losses)):.1f}, grad norm {grad_norm:.1f}")
```

The loop keeps the losses as arrays and reads them once per epoch. `float(loss)` at every step makes the program wait for the device.

`train_epoch_streaming` and `train_epoch_staged` in `artifex.generative_models.training` are ready-made loops over a data pipeline and over data that is already on the device.

## Troubleshooting

### The Loss Is NaN

1. Run with `JAX_DEBUG_NANS=True`. JAX then raises an error at the operation that returned the first NaN.
2. Look at the gradient norm before the failure. If it grows, lower the learning rate, warm up, or set `gradient_clip_norm`.
3. Check the range of the data. The `"bce"` loss needs inputs and reconstructions in [0, 1].

### Training Is Slow

1. Check that the step is not compiled again and again. `JAX_LOG_COMPILES=1` prints every compilation. Batches of different shapes are the usual cause.
2. Record a trace with `JAXProfiler`. Gaps between the steps mean that the device waits for data.
3. Let callbacks read metrics every few steps and not at every step.

### Out of Memory

1. Use a smaller batch, with `optax.MultiSteps` when the effective batch size has to stay.
2. Recompute the activations in the backward pass. See [Gradient Checkpointing](../advanced/checkpointing.md#gradient-checkpointing).
3. Spread the model or the batch over several devices. See [Distributed Training](../advanced/distributed.md).

## Next Steps

<div class="grid cards" markdown>

- :material-file-document: **[Configuration Guide](configuration.md)**

    ---

    The fields of the training, optimizer and scheduler configurations

- :material-rocket: **[Training Overview](overview.md)**

    ---

    How the training system is put together

- :material-api: **[Trainer API](../../api/training/trainer.md)**

    ---

    The reference of the `Trainer` class

- :material-brain: **[RL Training](rl-training.md)**

    ---

    REINFORCE, PPO, GRPO and DPO for reward-based fine-tuning

- :material-cog: **[Advanced Features](advanced-features.md)**

    ---

    Gradient accumulation and dynamic loss scaling

</div>
