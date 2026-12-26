# Checkpointing

Artifex uses the word for two things. Model checkpointing saves state to disk through Orbax. Gradient checkpointing recomputes activations in the backward pass to use less memory.

<div class="grid cards" markdown>

- :material-content-save:{ .lg .middle } **Model Checkpointing**

    ---

    Save and restore model state with Orbax

    [:octicons-arrow-right-24: Learn more](#model-checkpointing)

- :material-memory:{ .lg .middle } **Gradient Checkpointing**

    ---

    Trade computation for memory with activation recomputation

    [:octicons-arrow-right-24: Learn more](#gradient-checkpointing)

- :material-backup-restore:{ .lg .middle } **Recovery**

    ---

    Recover from failures and resume training

    [:octicons-arrow-right-24: Learn more](#recovery-and-resumption)

</div>

## Overview

Two types of checkpointing in Artifex:

1. **Model Checkpointing**: Save model state to disk for:
   - Training resumption after interruption
   - Model deployment and inference
   - Experiment tracking and reproducibility

2. **Gradient Checkpointing**: Recompute activations during backward pass to:
   - Reduce memory usage (trade compute for memory)
   - Train larger models or bigger batches
   - Enable training on memory-limited hardware

## Model Checkpointing

Model state is persisted through substrax's `OrbaxCheckpointStore`, the
Orbax-backed, step-addressed store every Avitai library shares. A checkpoint is
a step holding named items (`model`, `optimizer`, `rng`, `data_iterator`,
`extensions`), each a pytree, beside a metadata record (step, epoch, item
names, library versions, producer, metrics, extra, creation time); restoring
never executes code.

### Basic Checkpointing

```python
import jax
import optax
from flax import nnx
from substrax.checkpoint import OrbaxCheckpointStore

from artifex.generative_models.core.configuration import DecoderConfig, EncoderConfig, VAEConfig
from artifex.generative_models.factory import create_model
from artifex.generative_models.training.trainers import VAETrainer

config = VAEConfig(
    name="vae",
    encoder=EncoderConfig(
        name="encoder", input_shape=(28, 28, 1), latent_dim=16, hidden_dims=(128,), activation="relu"
    ),
    decoder=DecoderConfig(
        name="decoder", output_shape=(28, 28, 1), latent_dim=16, hidden_dims=(128,), activation="relu"
    ),
)
model = create_model(config, rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
loss_fn = VAETrainer().create_loss_fn(loss_type="mse")


@nnx.jit
def train_step(model, optimizer, batch, key, step):
    def objective(model):
        return loss_fn(model, batch, key, step)

    (loss, _), grads = nnx.value_and_grad(objective, has_aux=True)(model)
    optimizer.update(model, grads)
    return loss


batch = {"image": jax.random.uniform(jax.random.key(1), (64, 28, 28, 1))}

with OrbaxCheckpointStore("./checkpoints/experiment_1", max_to_keep=5) as store:
    for step in range(1, 21):
        loss = train_step(model, optimizer, batch, jax.random.fold_in(jax.random.key(2), step), step)
        if step % 10 == 0:
            store.save(step, {"model": nnx.state(model)}, metrics={"loss": float(loss)})
            print(f"Saved checkpoint at step {step}")
```

`max_to_keep` is Orbax's retention: the newest checkpoints are kept, `None`
keeps them all. A step already written is refused unless `overwrite=True`.

### Loading Checkpoints

Build the same model template you trained and restore its state onto it:

```python
model_template = create_model(config, rngs=nnx.Rngs(0))

with OrbaxCheckpointStore("./checkpoints/experiment_1") as store:
    step = store.latest_step()                       # or a specific step
    checkpoint = store.restore(step, templates={"model": nnx.state(model_template)})
nnx.update(model_template, checkpoint.items["model"])

print(f"Restored from step {checkpoint.metadata.step}")
```

Without templates, `store.restore(step)` returns every item as it was stored;
`store.list_steps()` and `store.best_step("loss", mode="min")` pick a checkpoint
by step or by a recorded metric, and `store.read_metadata(step)` reads the
record alone.

### Trainer Checkpoints

`Trainer.save_checkpoint()` writes the model state, the optimizer state, the RNG
key and (when any extension or objective holds leaves) the stateful extensions
as the `model`, `optimizer`, `rng`, and optional `extensions` items under the
current step, and `Trainer.load_checkpoint(step=None)`
restores the latest (or a given) step into the live trainer. Both go through the
same store under `checkpoint_dir`, which is the explicit directory, else
`workdir/checkpoints`. A trainer given neither checkpoints nowhere: `train` saves
nothing, and calling `save_checkpoint` or `load_checkpoint` raises `ValueError`.

To checkpoint trainer state together with application state, such as a data
iterator's state, save `Trainer.checkpoint_state()` with the `data_iterator` item
beside it. Restore with the same items as templates, check the record, then call
`Trainer.apply_checkpoint_state(checkpoint.items, step=checkpoint.step)`. The
[Trainer API reference](../../api/training/trainer.md#checkpointing-integration)
shows the full sequence.

### Asynchronous Checkpointing

`store.save` returns after Orbax has finished writing, so a training loop can
mutate the model immediately afterwards. Orbax's own asynchronous save is not
exposed: an in-place `nnx.update` racing a background write would corrupt the
checkpoint silently.

### Checkpoint Retention Policies

Retention is `max_to_keep`: the store keeps the newest checkpoints and deletes
the rest. Keep a checkpoint outside that window by copying its step directory,
or run two stores over two directories (frequent, short-lived checkpoints in
one; milestones in another).

## Gradient Checkpointing

The backward pass needs the activations of the forward pass. Gradient
checkpointing stores fewer of them and computes the rest again when they are
needed. A training step then uses less memory and takes longer. The loss and the
gradients are those of the model without it.

`apply_remat` wraps a layer's call. It uses `nnx.remat`, so the layer may read
and update its own state.

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.gradient_checkpointing import apply_remat


class Block(nnx.Module):
    """A residual feed-forward block."""

    def __init__(self, features: int, *, rngs: nnx.Rngs) -> None:
        self.norm = nnx.LayerNorm(features, rngs=rngs)
        self.up = nnx.Linear(features, 4 * features, rngs=rngs)
        self.down = nnx.Linear(4 * features, features, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.down(nnx.gelu(self.up(self.norm(x))))


class Network(nnx.Module):
    """A stack of blocks that stores the activations between blocks only."""

    def __init__(
        self, features: int, num_blocks: int, *, rngs: nnx.Rngs, policy: str | None = None
    ) -> None:
        self.blocks = nnx.List([Block(features, rngs=rngs) for _ in range(num_blocks)])
        self.policy = policy

    def __call__(self, x: jax.Array) -> jax.Array:
        run_block = apply_remat(Block.__call__, policy=self.policy)
        for block in self.blocks:
            x = run_block(block, x)
        return x


network = Network(features=64, num_blocks=12, rngs=nnx.Rngs(0))
x = jax.random.normal(jax.random.key(0), (256, 64))


def mean_square(network: Network, x: jax.Array) -> jax.Array:
    return jnp.mean(network(x) ** 2)


loss, grads = nnx.value_and_grad(mean_square)(network, x)
```

Artifex's `MLP` does the same for its own layers with
`use_gradient_checkpointing=True`.

### Choosing what to store

A policy says which results inside the wrapped call are stored. The names are
those of `jax.checkpoint_policies`:

| Policy | Stored inside the wrapped call |
| --- | --- |
| `None` or `"nothing_saveable"` | nothing, so it uses the least memory |
| `"dots_saveable"` | the results of matrix products |
| `"dots_with_no_batch_dims_saveable"` | the results of matrix products without a batch dimension |
| `"everything_saveable"` | everything, so nothing is computed twice |

`policy` also takes a function from `jax.checkpoint_policies`, such as
`save_only_these_names("attention")` for values marked with
`jax.ad_checkpoint.checkpoint_name`.

### Measuring the memory

The compiler reports how much temporary memory a compiled step needs, without
running it. Compare the policies on your own model before choosing one:

```python
for policy in ("everything_saveable", "dots_saveable", "nothing_saveable"):
    candidate = Network(features=64, num_blocks=12, rngs=nnx.Rngs(0), policy=policy)
    graphdef, state = nnx.split(candidate)

    def objective(state, x):
        return mean_square(nnx.merge(graphdef, state), x)

    compiled = jax.jit(jax.value_and_grad(objective)).lower(state, x).compile()
    print(policy, compiled.memory_analysis().temp_size_in_bytes)
```

Time the compiled step on the device you train on as well, since the extra
computation is the price of the memory. Wrapping every second or third block
stores more and recomputes less.

### Checkpoint Validation

A checkpoint's items describe their own trees, and a template whose tree does
not match raises `ValueError` from `store.restore`. To check that a checkpoint
reproduces the model's outputs, restore it onto a fresh template and compare.
Use a call that draws no random numbers, such as the decoder here:

```python
import jax.numpy as jnp
from flax import nnx
from substrax.checkpoint import OrbaxCheckpointStore

latents = jax.random.normal(jax.random.key(4), (2, 16))
expected = model.decode(latents)

with OrbaxCheckpointStore("./checkpoints") as store:
    store.save(100, {"model": nnx.state(model)})
    restored = create_model(config, rngs=nnx.Rngs(0))
    checkpoint = store.restore(100, templates={"model": nnx.state(restored)})
nnx.update(restored, checkpoint.items["model"])

assert jnp.array_equal(restored.decode(latents), expected)
```

## Recovery and Resumption

### Training Resumption

`Trainer.load_checkpoint()` restores the model, optimizer, RNG and extension
state from the latest step in `checkpoint_dir` and sets `trainer.step`, so a
training script resumes with one call:

```python
from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer

training_config = TrainingConfig(
    name="training",
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
)
trainer = Trainer(model=model, training_config=training_config, rng=jax.random.key(0), loss_fn=loss_fn, workdir="./run")
try:
    trainer.load_checkpoint()
    print(f"Resumed from step {trainer.step}")
except FileNotFoundError:
    print("No checkpoint found, starting from scratch")

train_data = {"image": jax.random.uniform(jax.random.key(3), (256, 28, 28, 1))}
trainer.train(train_data, num_epochs=2, batch_size=64)
```

Outside the trainer, save the model and optimizer items and restore them onto
templates of the same structure:

```python
items = {"model": nnx.state(model), "optimizer": nnx.state(optimizer)}
with OrbaxCheckpointStore("./checkpoints/experiment_1") as store:
    store.save(step + 1, items, metrics={"loss": float(loss)})

with OrbaxCheckpointStore("./checkpoints/experiment_1") as store:
    templates = {"model": nnx.state(model), "optimizer": nnx.state(optimizer)}
    checkpoint = store.restore(store.latest_step(), templates=templates)
nnx.update(model, checkpoint.items["model"])
nnx.update(optimizer, checkpoint.items["optimizer"])
```

### Checkpoint Corruption Recovery

A checkpoint that cannot be read raises from `store.restore` rather than being
reported as missing, so recovery is a loop from the newest step to the oldest:

```python
def restore_newest_readable(store, templates):
    for step in sorted(store.list_steps(), reverse=True):
        try:
            return store.restore(step, templates=templates)
        except (ValueError, OSError) as error:
            print(f"Checkpoint {step} unreadable: {error}")
    return None
```

## Best Practices

- Save the optimizer state with the model. Without it a resumed run starts Adam's
  moments from zero.
- Set `max_to_keep`. Every step saved is a full copy of the state.
- Restore a checkpoint once early in a project, as under
  [Checkpoint Validation](#checkpoint-validation), and compare the outputs.
- Use gradient checkpointing when the training step does not fit in memory. If it
  fits, the recomputation only costs time.

## Next Steps

<div class="grid cards" markdown>

- :material-cube-outline:{ .lg .middle } **Custom Architectures**

    ---

    Build custom model architectures with checkpointing

    [:octicons-arrow-right-24: Architecture guide](architectures.md)

- :material-chart-line:{ .lg .middle } **Distributed Training**

    ---

    Combine checkpointing with distributed training

    [:octicons-arrow-right-24: Distributed guide](distributed.md)

- :material-ab-testing:{ .lg .middle } **Model Parallelism**

    ---

    Use checkpointing with model parallelism

    [:octicons-arrow-right-24: Parallelism guide](parallelism.md)

- :material-speedometer:{ .lg .middle } **Training Guide**

    ---

    Return to the complete training documentation

    [:octicons-arrow-right-24: Training guide](../training/training-guide.md)

</div>
