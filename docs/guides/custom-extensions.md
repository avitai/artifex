# Writing an extension

Subclass the base class for the job, give it a configuration, and register it if a configuration
should build it by name. The [extensions guide](extensions.md) says which base class to use.

## A loss term

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import ExtensionConfig
from artifex.generative_models.extensions import LossExtension


class Sparsity(LossExtension):
    """Penalise the size of the latent mean."""

    def loss_fn(self, batch, model_outputs):
        return jnp.mean(jnp.abs(model_outputs["mean"]))


term = Sparsity(ExtensionConfig(name="sparsity", weight=0.1))
```

Four rules apply to `loss_fn`:

- It returns a scalar without the weight. The trainer applies the weight once.
- It reads what the model already computed, so it adds no forward pass.
- It runs inside the compiled step. Use `jnp.where` on array values, never a Python `if`, and no
  printing or `float()`.
- Its value and its gradient are finite for every input. Guard a division by zero, and a square
  root at zero, where the gradient is infinite.

A hand-written objective reads the terms from the model it is called with, and adds them with two
functions:

```python
from artifex.generative_models.extensions import (
    add_extension_losses,
    extension_losses,
    model_extensions,
)


def objective(model, batch, rng, step):
    outputs = model(batch["data"])
    base = jnp.mean((outputs["reconstructed"] - batch["data"]) ** 2)
    terms = extension_losses(model_extensions(model), batch, outputs, step=step)
    return add_extension_losses(base, {}, terms)
```

## Settings of its own

Extend `ExtensionConfig` with a frozen dataclass, and validate in `__post_init__`:

```python
import dataclasses


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class HuberConfig(ExtensionConfig):
    """Settings of the Huber term."""

    delta: float = 1.0

    def __post_init__(self) -> None:
        super(HuberConfig, self).__post_init__()
        if self.delta <= 0.0:
            raise ValueError(f"delta must be positive, got {self.delta}")


class Huber(LossExtension):
    """Compare the reconstruction with the input by the Huber loss."""

    config: HuberConfig

    def __init__(self, config: HuberConfig, *, rngs: nnx.Rngs | None = None) -> None:
        if not isinstance(config, HuberConfig):
            raise TypeError(f"config must be HuberConfig, got {type(config).__name__}")
        super().__init__(config, rngs=rngs)

    def loss_fn(self, batch, model_outputs):
        error = jnp.abs(model_outputs["reconstructed"] - batch["data"])
        delta = self.config.delta
        return jnp.mean(
            jnp.where(error <= delta, 0.5 * error**2, delta * (error - 0.5 * delta))
        )
```

`super(HuberConfig, self)` names the class because a dataclass with `slots=True` is a new class,
which a bare `super()` does not find.

## Register it

```python
from artifex.generative_models.extensions.registry import ExtensionType, get_extensions_registry

get_extensions_registry().register_extension(
    "huber",
    Huber,
    modalities=["image", "timeseries"],
    capabilities=["reconstruction"],
    extension_type=ExtensionType.LOSS,
    description="Huber reconstruction loss",
    config_class=HuberConfig,
)

huber = get_extensions_registry().create_extension("huber", HuberConfig(name="huber", delta=0.5))
```

`create_model_with_extensions(..., extensions_config={"huber": HuberConfig(...)})` then builds it
with the model. Register it in a module that your program imports before it builds the model.

## Hold state

Choose the type of a value by what should happen to it:

| The value | Type |
| --- | --- |
| Trained with the model | `nnx.Param` |
| Updated by the extension during a step, such as a running average | a subclass of `nnx.Variable` |
| A fixed table | `nnx.Variable` |

```python
class MovingAverage(nnx.Variable):
    """A value the term updates itself."""


class CentredSparsity(LossExtension):
    """Penalise the distance of the latent mean to its running average."""

    def __init__(self, config, *, rngs=None):
        super().__init__(config, rngs=rngs)
        self.centre = MovingAverage(jnp.zeros(()))

    def loss_fn(self, batch, model_outputs):
        mean = model_outputs["mean"]
        new = 0.9 * self.centre[...] + 0.1 * jnp.mean(jax.lax.stop_gradient(mean))
        self.centre[...] = new
        return jnp.mean(jnp.abs(mean - new))
```

The training step returns the updated state. Validation runs on a copy, so it changes nothing.
Never put a Python value that changes between steps on the extension: the compiled step would
compile again.

## Hold a fixed network

Store a pretrained network as its structure and its arrays. The optimizer then sees no parameters:

```python
class FeatureDistance(LossExtension):
    """Compare the features a fixed network gives the input and its reconstruction."""

    def __init__(self, config, network, *, rngs=None):
        super().__init__(config, rngs=rngs)
        self.structure, state = nnx.split(network)
        self.values = nnx.data(nnx.as_pure(state))

    def loss_fn(self, batch, model_outputs):
        network = nnx.merge(self.structure, self.values)
        return jnp.mean(
            (network(model_outputs["reconstructed"]) - network(batch["data"])) ** 2
        )


features = FeatureDistance(
    ExtensionConfig(name="features"), nnx.Linear(16, 8, rngs=nnx.Rngs(0))
)
```

Gradients still pass through the network to the reconstruction.

## Test it

Compare the value with one worked out by hand, and run the term under the transforms a training
step uses:

```python
batch = {"data": jnp.zeros((2, 3))}
outputs = {"reconstructed": jnp.full((2, 3), 2.0), "mean": jnp.ones((2, 4))}

# delta 0.5, error 2: 0.5 * (2 - 0.25) = 0.875
assert float(huber.loss_fn(batch, outputs)) == 0.875

value, gradient = nnx.jit(
    lambda module, mean: jax.value_and_grad(
        lambda m: module.loss_fn(batch, {"mean": m})
    )(mean)
)(term, outputs["mean"])
assert jnp.isfinite(gradient).all()
```

## Related documentation

- [Extensions guide](extensions.md)
- [Example: a loss extension from start to finish](../examples/generative_models/extensions/custom_loss_extension.md)
- [Base classes](../extensions/extensions.md)
- [Registry](../extensions/registry.md)
