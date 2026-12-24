# Keeping a Model's Output Inside Known Bounds

> Ran in 5.7 s on 1 cpu (python 3.12.14, jax 0.12.1, substrax 0.1.53, avitai-artifex 0.1.27), from [`examples/generative_models/extensions/constraint_extension.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/extensions/constraint_extension.py) ([notebook](https://github.com/avitai/artifex/blob/main/examples/generative_models/extensions/constraint_extension.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/generative_models/extensions/constraint_extension.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Flax NNX modules, variational autoencoders |

## Overview

A measured quantity often has known limits, while its measurements have noise that crosses them. A
model trained on the measurements learns to cross them too. This example gives a VAE the limits
through the `box_constraint` extension that Artifex ships, measures how often the reconstructions
break them, and clips what is left.

## Learning Goals

1. Configure the shipped `box_constraint` extension by name
2. Train a VAE with the penalty and compare its violations with a VAE trained without it
3. Project a model's output onto the bounds

## Setup


```python
import jax
import optax
from flax import nnx

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
)
from artifex.generative_models.extensions import BoxConstraintExtension
from artifex.generative_models.factory import create_model_with_extensions
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig
```

    An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.


## Core Concepts

The box constraint does two separate things. Its loss is the squared distance to the interval
`[lower, upper]`, zero inside, so training moves the output towards the bounds without a guarantee.
Its `project()` clips to the interval, so the result is always inside.

## Implementation

### Step 1: Describe the constraint

`value_key` names the entry of the model's output dictionary to constrain.


```python
LOWER, UPPER = 0.3, 0.7
POINTS = 16
STEPS = 300

bounds = BoxConstraintConfig(
    name="bounds", lower=LOWER, upper=UPPER, value_key="reconstructed", weight=500.0
)
```

### Step 2: Make measurements and configure the model

The true levels lie inside the bounds and the noise does not.


```python
vae_config = VAEConfig(
    name="level_vae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(POINTS,),
        latent_dim=8,
        hidden_dims=(64,),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        output_shape=(POINTS,),
        latent_dim=8,
        hidden_dims=(64,),
        activation="relu",
    ),
    encoder_type="dense",
)


def make_measurements(key: jax.Array, count: int) -> jax.Array:
    """Draw levels inside the bounds and add measurement noise.

    Args:
        key: The random key.
        count: The number of samples.

    Returns:
        The measurements, shaped ``(count, POINTS)``.
    """
    level_key, noise_key = jax.random.split(key)
    levels = jax.random.uniform(level_key, (count, POINTS), minval=LOWER, maxval=UPPER)
    return levels + 0.1 * jax.random.normal(noise_key, (count, POINTS))
```

### Step 3: Train


```python
def train(measurements: jax.Array, extensions_config: dict[str, BoxConstraintConfig]) -> jax.Array:
    """Train a VAE and return its reconstructions.

    Args:
        measurements: The training data, used as one batch.
        extensions_config: The extensions to build, by registered name.

    Returns:
        The reconstructions, shaped like the measurements.
    """
    model, _ = create_model_with_extensions(
        vae_config, extensions_config=extensions_config, rngs=nnx.Rngs(0, sample=1)
    )
    trainer = VAETrainer(VAETrainingConfig(kl_annealing="none", beta=1e-3))
    optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
    train_step = nnx.jit(VAETrainer.train_step)
    base_key = jax.random.key(1)
    for step in range(STEPS):
        train_step(
            trainer,
            model,
            optimizer,
            {"data": measurements},
            step,
            rng=jax.random.fold_in(base_key, step),
        )
    model.eval()
    return model(measurements)["reconstructed"]
```

## Results

### Violations without the penalty, with it, and after projection

`validate()` returns the violation metrics of any output. `violation_rate` is the share of entries
outside the bounds and `max_violation` the largest distance to them.


```python
def main() -> dict[str, dict[str, float]]:
    """Run the example and return its results.

    Returns:
        The violation rate and the largest violation for the unconstrained model, the constrained
        model and the constrained model's projected output.
    """
    measurements = make_measurements(jax.random.key(2), 256)
    unconstrained = train(measurements, {})
    constrained = train(measurements, {"box_constraint": bounds})

    constraint = BoxConstraintExtension(bounds)
    outputs = {
        "without": {"reconstructed": unconstrained},
        "constrained": {"reconstructed": constrained},
        "projected": constraint.project({"reconstructed": constrained}),
    }
    results = {}
    for name, output in outputs.items():
        metrics = constraint.validate(output)
        results[name] = {
            "violation_rate": float(metrics["violation_rate"]),
            "max_violation": float(metrics["max_violation"]),
        }
        print(
            f"{name:>11}: rate {results[name]['violation_rate']:.4f}, "
            f"largest {results[name]['max_violation']:.4f}"
        )
    return results


if __name__ == "__main__":
    main()
```

        without: rate 0.0923, largest 0.1928
    constrained: rate 0.0210, largest 0.0331
      projected: rate 0.0000, largest 0.0000


## Troubleshooting

### `KeyError` from the constraint

Symptom: the first step fails. Cause: the model returns a dictionary and `value_key` is missing or
names no entry of it. Solution: set `value_key` to the output to constrain.

### The violations do not shrink

Symptom: the rate stays near that of the unconstrained model. Cause: the penalty is small beside
the reconstruction loss. Solution: raise `weight`, or use `project()` where the bounds must hold.

## Next Steps

- [Writing and registering a loss extension](custom_loss_extension.md)
- [Phasing in a loss term](scheduled_loss_extension.md)
- [Extensions guide](../../../guides/extensions.md)

### Experiments to Try

- Set only `upper`, which leaves the other side free.
- Use `FlatBottomConstraintConfig` with a `tolerance` that allows a small excess at no cost.

<!-- substrax-notebooks: {"page": {"body": "811ff00a2bdc208f9cdb1f84a0c62871837308a85b20f36bda7963503309184e", "figures": {}, "record": "7a71c27f1e1fecdbc0784691054fc7cc5db2e32ef76c2e367041c469b0ebccd8"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], [], ["text"]], "seconds": 5.7, "sha256": "09dba583c0fd6d5b836685a791ba083f46afa2bd530c4333b385e6b6802231ed", "source": "examples/generative_models/extensions/constraint_extension.py", "versions": {"avitai-artifex": "0.1.27", "jax": "0.12.1", "python": "3.12.14", "substrax": "0.1.53"}}} -->
