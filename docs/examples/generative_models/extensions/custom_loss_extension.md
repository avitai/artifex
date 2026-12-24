# Writing and Registering a Loss Extension

> Ran in 4.8 s on 1 cpu (python 3.12.14, jax 0.12.1, substrax 0.1.53, avitai-artifex 0.1.27), from [`examples/generative_models/extensions/custom_loss_extension.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/extensions/custom_loss_extension.py) ([notebook](https://github.com/avitai/artifex/blob/main/examples/generative_models/extensions/custom_loss_extension.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/generative_models/extensions/custom_loss_extension.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Flax NNX modules, variational autoencoders |

## Overview

An extension adds a loss term to a model's training without a change to the model or the trainer.
This example writes a term that penalises jumps between neighbouring points of a reconstructed
curve, registers it under a name, builds a VAE with it from configuration, and compares the
roughness of the reconstructions with and without the term.

## Learning Goals

1. Create a loss extension by subclassing `LossExtension`
2. Configure it by name through the extension registry
3. Train a VAE with the term and compare its reconstructions with a VAE trained without it

## Setup


```python
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    ExtensionConfig,
    VAEConfig,
)
from artifex.generative_models.extensions import LossExtension
from artifex.generative_models.extensions.registry import get_extensions_registry
from artifex.generative_models.factory import create_model_with_extensions
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig
```

    An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.


## Core Concepts

A `LossExtension` implements `loss_fn(batch, model_outputs)` and returns a scalar. The outputs are
the dictionary the model returned, so the term costs no second forward pass. The trainer multiplies
the scalar by the configured `weight`, adds it to the loss and reports it under the extension's
name.

## Implementation

### Step 1: Write the term


```python
def roughness(curves: jax.Array) -> jax.Array:
    """Return the mean squared jump between neighbouring points.

    Args:
        curves: The curves, shaped ``(count, points)``.

    Returns:
        The scalar roughness.
    """
    return jnp.mean(jnp.square(jnp.diff(curves, axis=-1)))


class SmoothnessExtension(LossExtension):
    """Penalise the roughness of the reconstruction."""

    def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, jax.Array]) -> jax.Array:
        """Return the roughness of the reconstructed curves.

        Args:
            batch: The training batch, which this term does not need.
            model_outputs: The outputs of the VAE.

        Returns:
            The scalar loss, without the extension's weight.
        """
        del batch
        return roughness(model_outputs["reconstructed"])
```

### Step 2: Register it

The registry maps a name to the class, so a configuration can ask for the term by name.


```python
get_extensions_registry().register_extension(
    "smoothness",
    SmoothnessExtension,
    modalities=["timeseries"],
    capabilities=["regularization"],
    description="Penalty on jumps between neighbouring points",
)
```

### Step 3: Configure the model

The data are noisy sine curves of 32 points with a random phase.


```python
POINTS = 32
STEPS = 300

vae_config = VAEConfig(
    name="curve_vae",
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


def make_curves(key: jax.Array, count: int) -> jax.Array:
    """Draw noisy sine curves with values around one half.

    Args:
        key: The random key.
        count: The number of curves.

    Returns:
        The curves, shaped ``(count, POINTS)``.
    """
    phase_key, noise_key = jax.random.split(key)
    phase = jax.random.uniform(phase_key, (count, 1), maxval=2 * jnp.pi)
    positions = jnp.linspace(0.0, 2 * jnp.pi, POINTS)
    noise = 0.1 * jax.random.normal(noise_key, (count, POINTS))
    return 0.5 + 0.3 * jnp.sin(positions + phase) + noise
```

### Step 4: Train with the term

`create_model_with_extensions` assigns the extensions to `model.extensions`. The trainer reads
their losses there, and the compiled step takes the trainer.


```python
def train(curves: jax.Array, extensions_config: dict[str, ExtensionConfig]) -> dict[str, float]:
    """Train a VAE on the curves and measure its last step.

    Args:
        curves: The training curves, used as one batch.
        extensions_config: The extensions to build, by registered name.

    Returns:
        The metrics of the last step and the roughness of the reconstructions.
    """
    model, _ = create_model_with_extensions(
        vae_config, extensions_config=extensions_config, rngs=nnx.Rngs(0, sample=1)
    )
    trainer = VAETrainer(VAETrainingConfig(kl_annealing="none", beta=1e-3))
    optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
    train_step = nnx.jit(VAETrainer.train_step)

    batch = {"data": curves}
    metrics: dict[str, jax.Array] = {}
    base_key = jax.random.key(1)
    for step in range(STEPS):
        _, metrics = train_step(
            trainer,
            model,
            optimizer,
            batch,
            step,
            rng=jax.random.fold_in(base_key, step),
        )
    model.eval()
    reconstructed = model(curves)["reconstructed"]
    return {
        **{name: float(value) for name, value in metrics.items()},
        "roughness": float(roughness(reconstructed)),
    }
```

## Results

### Roughness with and without the term

`main()` trains the same VAE twice from the same seeds. The metrics of the second run contain the
weighted term under its name, `smoothness`.


```python
def main() -> dict[str, float]:
    """Run the example and return its results.

    Returns:
        The roughness of the data and of both models' reconstructions, and the weighted term.
    """
    curves = make_curves(jax.random.key(2), 256)
    without = train(curves, {})
    with_term = train(curves, {"smoothness": ExtensionConfig(name="smoothness", weight=50.0)})

    results = {
        "data": float(roughness(curves)),
        "without": without["roughness"],
        "with_term": with_term["roughness"],
        "smoothness": with_term["smoothness"],
    }
    print(f"roughness of the data:              {results['data']:.5f}")
    print(f"roughness without the extension:    {results['without']:.5f}")
    print(f"roughness with the extension:       {results['with_term']:.5f}")
    print(f"weighted term in the last metrics:  {results['smoothness']:.5f}")
    return results


if __name__ == "__main__":
    main()
```

    roughness of the data:              0.02195
    roughness without the extension:    0.00488
    roughness with the extension:       0.00160
    weighted term in the last metrics:  0.08150


## Troubleshooting

### `ValueError: Extension 'smoothness' not registered`

Symptom: the factory refuses the configuration. Cause: the module that registers the extension was
not imported. Solution: import it before building the model.

### `ValueError` saying the parameter would not be trained

Symptom: the step refuses an objective that holds an extension with an `nnx.Param`. Cause: the
extension was built by hand and given to the objective, so no optimizer of the model would train
the parameter. Solution: assign it to the model before building the optimizer,
`model.extensions = nnx.Dict({"name": extension})`, and let the objective read it there. The
factory does this.

## Next Steps

- [Penalising values outside known bounds](constraint_extension.md)
- [Phasing in a loss term](scheduled_loss_extension.md)
- [Writing an extension](../../../guides/custom-extensions.md)

### Experiments to Try

- Raise the weight and watch the reconstructions flatten.
- Penalise second differences, so that straight slopes cost nothing.

<!-- substrax-notebooks: {"page": {"body": "d3d8bf262f57e7c9ad330386595613ccc81b65090740dfd56f60bdcd7e6f2bcc", "figures": {}, "record": "5b5c46343915106ca11fd5ae5d8c36ee725c4a00ea88eedb1aa11ada0965e327"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], [], [], ["text"]], "seconds": 4.8, "sha256": "0e07e69e1ffd1ba7602d228d318e49bd057de1dc42b2e8a324df2ed084835afb", "source": "examples/generative_models/extensions/custom_loss_extension.py", "versions": {"avitai-artifex": "0.1.27", "jax": "0.12.1", "python": "3.12.14", "substrax": "0.1.53"}}} -->
