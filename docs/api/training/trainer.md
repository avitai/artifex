# Trainer API Reference

API reference for the low-level generic `Trainer`.

## Overview

`Trainer` is the shared low-level executor for NNX models when you already have
an explicit task or family objective.

It does not invent an objective from the model. Callers must provide a
step-aware objective with the signature:

```text
loss_fn(model, batch, rng, step) -> (loss, metrics)
```

That keeps the train-step boundary explicit and compatible with family-specific
trainer closures, callbacks, logging, and checkpointing.

## Example

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer

model = nnx.Linear(4, 2, rngs=nnx.Rngs(0))
training_config = TrainingConfig(
    name="example",
    batch_size=2,
    num_epochs=1,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
)


def loss_fn(model, batch, rng, step):
    del rng, step
    loss = jnp.mean((model(batch["x"]) - batch["y"]) ** 2)
    return loss, {"loss": loss}


trainer = Trainer(
    model=model,
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    workdir="./experiments/run-01",
)
batch = {"x": jnp.ones((2, 4)), "y": jnp.zeros((2, 2))}
metrics = trainer.train_step(batch)
```

## Checkpointing Integration

`Trainer` persists checkpoints through substrax's `OrbaxCheckpointStore`. When
storing application-owned state alongside trainer state (such as a data iterator
cursor), combine `checkpoint_state()` and `apply_checkpoint_state()` so metadata
validation happens before mutating live state:

```python
from substrax.checkpoint import OrbaxCheckpointStore

cursor = {"epoch": jnp.asarray(0, dtype=jnp.int32)}
with OrbaxCheckpointStore("./experiments/run-01/combined") as store:
    store.save(trainer.step, {**trainer.checkpoint_state(), "data_iterator": cursor})
    checkpoint = store.restore(
        trainer.step, templates={**trainer.checkpoint_state(), "data_iterator": cursor}
    )
    assert checkpoint.metadata.step == trainer.step
    trainer.apply_checkpoint_state(checkpoint.items, step=checkpoint.step)
```

For best-model checkpointing during training, use
[`ModelCheckpoint`](../../training/checkpoint.md) via callbacks.

## API Reference

::: artifex.generative_models.training.trainer.Trainer
    options:
      show_root_heading: true
      members_order: source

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
