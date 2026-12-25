# Phasing in a Loss Term

> Ran in 5.6 s on 1 cpu (python 3.12.14, jax 0.12.1, substrax 0.1.54, avitai-artifex 0.1.27), from [`examples/generative_models/extensions/scheduled_loss_extension.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/extensions/scheduled_loss_extension.py) ([notebook](https://github.com/avitai/artifex/blob/main/examples/generative_models/extensions/scheduled_loss_extension.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/generative_models/extensions/scheduled_loss_extension.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Flax NNX modules, optax schedules, variational autoencoders |

## Overview

A regularising term can get in the way while a model still learns the basics. The weight of an
extension is a number or a schedule of the training step, so the term can start at zero and grow.
This example raises the weight of a bound on the latent code from zero over the first half of
training, and runs it through the general `Trainer`, which supplies the step.

## Learning Goals

1. Configure an extension whose weight is an optax schedule
2. Train through `Trainer`, which passes the step to the objective
3. Compare the reported term with the schedule

## Setup


```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    DecoderConfig,
    EncoderConfig,
    OptimizerConfig,
    TrainingConfig,
    VAEConfig,
)
from artifex.generative_models.factory import create_model_with_extensions
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig
```

    An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.


## Core Concepts

`weight` accepts any function from the step to a number that is written with JAX operations, such
as an optax schedule. It runs inside the compiled step on a traced step, so a changing weight
compiles nothing again.

## Implementation

### Step 1: Give the weight a schedule

The constraint keeps the mean of the latent code within `[-1, 1]`.


```python
POINTS = 16
STEPS = 200
RAMP = 100

schedule = optax.linear_schedule(init_value=0.0, end_value=0.5, transition_steps=RAMP)
latent_bound = BoxConstraintConfig(
    name="latent_bound", lower=-1.0, upper=1.0, value_key="mean", weight=schedule
)
```

### Step 2: Configure the model and the training


```python
vae_config = VAEConfig(
    name="small_vae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(POINTS,),
        latent_dim=4,
        hidden_dims=(64,),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        output_shape=(POINTS,),
        latent_dim=4,
        hidden_dims=(64,),
        activation="relu",
    ),
    encoder_type="dense",
)
optimizer_config = OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=3e-3)
```

### Step 3: Build the objective and the trainer

`create_loss_fn()` turns the VAE trainer into the objective that `Trainer` compiles. The objective
reads the extension's loss from `model.extensions`, where the factory put it.


```python
def build_trainer(checkpoint_dir: Path) -> Trainer:
    """Build the model, the objective with its extension, and the trainer.

    Args:
        checkpoint_dir: The directory the trainer may write checkpoints to.

    Returns:
        The trainer.
    """
    model, _ = create_model_with_extensions(
        vae_config,
        extensions_config={"box_constraint": latent_bound},
        rngs=nnx.Rngs(0, sample=1),
    )
    vae = VAETrainer(VAETrainingConfig(kl_annealing="none", beta=1e-5))
    training_config = TrainingConfig(
        name="phase_in", optimizer=optimizer_config, checkpoint_dir=checkpoint_dir
    )
    return Trainer(model, training_config, rng=jax.random.key(0), loss_fn=vae.create_loss_fn())
```

## Results

### The term follows its schedule

The metrics hold the weighted term under the extension's registered name. `main()` prints it beside
the weight the schedule gives at that step.


```python
def weight_at(step: int) -> float:
    """Return the weight the schedule gives at a step.

    Args:
        step: The training step.

    Returns:
        The weight.
    """
    return float(jnp.asarray(schedule(step)))


def main() -> dict[str, float]:
    """Run the example and return its results.

    Returns:
        The weighted term and the weight, each at the first step and the last.
    """
    data = jax.random.uniform(jax.random.key(2), (256, POINTS))
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        trainer = build_trainer(Path(checkpoint_dir))
        terms = []
        for step in range(STEPS):
            metrics = trainer.train_step({"data": data})
            terms.append(float(metrics["box_constraint"]))
            if step % 50 == 0 or step == STEPS - 1:
                print(f"step {step:3d}: weight {weight_at(step):.2f}, term {terms[-1]:.5f}")
    return {
        "first_term": terms[0],
        "last_term": terms[-1],
        "first_weight": weight_at(0),
        "last_weight": weight_at(STEPS - 1),
    }


if __name__ == "__main__":
    main()
```

    step   0: weight 0.00, term 0.00000
    step  50: weight 0.25, term 0.00373
    step 100: weight 0.50, term 0.00673
    step 150: weight 0.50, term 0.00317
    step 199: weight 0.50, term 0.00287


## Troubleshooting

### `ValueError: the weight of extension ... needs a step`

Symptom: a hand-written objective fails. Cause: the weight is a schedule and `extension_losses` was
called without a step. Solution: pass `step=step`, the argument every objective receives.

## Next Steps

- [Writing and registering a loss extension](custom_loss_extension.md)
- [Penalising values outside known bounds](constraint_extension.md)
- [Extensions guide](../../../guides/extensions.md)

### Experiments to Try

- Use `optax.join_schedules` to hold the weight at zero for a number of steps first.
- Let the weight decay to zero, so that the term only shapes the start of training.

<!-- substrax-notebooks: {"page": {"body": "4f328213d4f53489edba220cd7202fd462b24b39bf3e4877a6defc10388dee69", "figures": {}, "record": "ab54d24c95d8898b6bf71b0257af8c55222985a2c029861892a55652726e8522"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], [], ["text"]], "seconds": 5.6, "sha256": "e5df8bb153d84e84babb03839851edb60759a75377e9f62b0a65f375d6aaaa3f", "source": "examples/generative_models/extensions/scheduled_loss_extension.py", "versions": {"avitai-artifex": "0.1.27", "jax": "0.12.1", "python": "3.12.14", "substrax": "0.1.54"}}} -->
