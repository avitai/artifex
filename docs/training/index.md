# Training Systems

**Status:** `Supported runtime training reference`

`artifex.generative_models.training` keeps the shared owner set narrow: the shared package owns `Trainer`, typed optimizer and scheduler factories, callback modules, staged and streaming loop helpers, and typed RL trainer contracts. Family-specific trainer implementations live under `artifex.generative_models.training.trainers`.

## Shared Trainer

`Trainer` compiles a training step for a model and a loss function, runs it over the data and calls the callbacks. It builds the optimizer and the learning-rate schedule from the `TrainingConfig`:

```python
import jax
from flax import nnx

from artifex.generative_models.core.configuration import (
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    EarlyStoppingCallback,
    EarlyStoppingConfig,
)


class Autoencoder(nnx.Module):
    """Compress eight features to two and restore them."""

    def __init__(self, *, rngs: nnx.Rngs):
        self.encoder = nnx.Linear(8, 2, rngs=rngs)
        self.decoder = nnx.Linear(2, 8, rngs=rngs)

    def __call__(self, x):
        return self.decoder(nnx.tanh(self.encoder(x)))


def reconstruction_loss(model, batch, rng, step):
    """Return the mean squared error and the metrics of a batch."""
    loss = ((model(batch["data"]) - batch["data"]) ** 2).mean()
    return loss, {"reconstruction_loss": loss}


training_config = TrainingConfig(
    name="autoencoder",
    optimizer=OptimizerConfig(
        name="adamw", optimizer_type="adamw", learning_rate=1e-2, weight_decay=0.01
    ),
    scheduler=SchedulerConfig(
        name="cosine", scheduler_type="cosine", warmup_steps=10, min_lr_ratio=0.1
    ),
    batch_size=64,
    num_epochs=5,
)
trainer = Trainer(
    Autoencoder(rngs=nnx.Rngs(0)),
    training_config,
    rng=jax.random.key(0),
    loss_fn=reconstruction_loss,
    callbacks=CallbackList(
        [EarlyStoppingCallback(EarlyStoppingConfig(monitor="loss", patience=3))]
    ),
)

data = {"data": jax.random.normal(jax.random.key(1), (1024, 8))}
before = trainer.evaluate(data, batch_size=64)["loss"]
trainer.train(data, num_epochs=training_config.num_epochs, batch_size=training_config.batch_size)
after = trainer.evaluate(data, batch_size=64)["loss"]
print(f"Loss {before:.2f} before, {after:.2f} after {trainer.step} steps")
```

The [training overview](../user-guide/training/overview.md) explains what a run does, and the [training guide](../user-guide/training/training-guide.md) changes each part of one. To pass an optimizer of your own, see [Training Factories](factory.md).

## Family Trainers

The shared package does not hide model-specific objectives behind one universal trainer class. Use the trainer family that matches the model runtime you are actually training:

- [VAE Trainer](vae_trainer.md)
- [GAN Trainer](gan_trainer.md)
- [Diffusion Trainer](diffusion_trainer.md)
- [Flow Trainer](flow_trainer.md) using `FlowTrainingConfig(time_sampling="logit_normal")` when you want the retained shared flow-matching configuration surface
- [Energy Trainer](energy_trainer.md)
- [Autoregressive Trainer](autoregressive_trainer.md)
- [REINFORCE Trainer](reinforce.md)
- [PPO Trainer](ppo.md)
- [GRPO Trainer](grpo.md)
- [DPO Trainer](dpo.md)

## Distributed Utilities

Device meshes, sharding strategies, batch placement and cross-device
collectives are substrax's: `substrax.mesh` (`DeviceMeshManager`, `MeshRules`,
the sharding strategies and `ParallelismConfig`), `substrax.spmd` (data-parallel
sharding, `spmd_train_step`, gradient and metric reductions) and
`substrax.devices` (`DevicePlacement`, device identity). artifex ships no copy;
see the [Distributed Training guide](../user-guide/advanced/distributed.md).

## Advanced Shared Utilities

- gradient accumulation and loss scaling are `optax.MultiSteps` and `flax.training.dynamic_scale.DynamicScale`, used through the optimizer and the loss function; see the [Advanced Features guide](../user-guide/training/advanced-features.md)
- shared helper functions such as `sample_logit_normal` live in [utils.md](utils.md)
- callback surfaces live in [checkpoint.md](checkpoint.md), [logging.md](logging.md), and [profiling.md](profiling.md); the callback protocol, `CallbackList` and `EarlyStoppingCallback` are substrax's, re-exported by `artifex.generative_models.training.callbacks`

## Current Training Pages

- Callbacks: [checkpoint](checkpoint.md), [logging](logging.md), [profiling](profiling.md)
- Factories and helpers: [factory](factory.md), [utils](utils.md)
- Family trainers: [vae_trainer](vae_trainer.md), [gan_trainer](gan_trainer.md), [diffusion_trainer](diffusion_trainer.md), [flow_trainer](flow_trainer.md), [energy_trainer](energy_trainer.md), [autoregressive_trainer](autoregressive_trainer.md)
- RL trainers: [reinforce](reinforce.md), [ppo](ppo.md), [grpo](grpo.md), [dpo](dpo.md)

## Coming Soon

Standalone optimizer and scheduler module pages remain roadmap-only until real modules exist. Use the current factory owners instead.

- Planned-only or future pages: [adamw](adamw.md), [adafactor](adafactor.md), [lion](lion.md), [scheduler](scheduler.md), [optax_wrappers](optax_wrappers.md), [exponential](exponential.md), [linear](linear.md), [cosine](cosine.md), [tracking](tracking.md), [visualization](visualization.md)
