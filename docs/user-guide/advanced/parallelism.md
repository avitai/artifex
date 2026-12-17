# Model Parallelism

A model that does not fit on one device can have its parameters split over
several. JAX calls this sharding: each parameter carries a description of how it
is split, the training step is written as for one device, and the compiler adds
the communication between devices.

[Distributed Training](distributed.md) covers the case where the model fits on
every device and only the batch is split. Start there. It needs less
communication, and nothing in the model changes.

## Meshes

A mesh arranges the devices along named axes. The examples on this page use eight
devices, two along `data` and four along `model`:

```python
from substrax.mesh import DeviceMeshManager

mesh = DeviceMeshManager.create_hybrid_mesh(data_parallel_size=2, model_parallel_size=4)
```

To try them on a machine without eight accelerators, start Python with
`XLA_FLAGS=--xla_force_host_platform_device_count=8` and `JAX_PLATFORMS=cpu`.

## Splitting parameters

`out_sharding` names the mesh axis each dimension of a parameter is split over,
with `None` for a dimension that is not split. `nnx.with_metadata` attaches it to
the values an initializer creates:

```python
import jax
import jax.numpy as jnp
from flax import nnx

initializer = nnx.initializers.lecun_normal()


class FeedForward(nnx.Module):
    """A residual feed-forward block whose hidden features are split over `model`."""

    def __init__(self, features: int, hidden_features: int, *, rngs: nnx.Rngs) -> None:
        self.up = nnx.Linear(
            features,
            hidden_features,
            kernel_init=nnx.with_metadata(initializer, out_sharding=(None, "model")),
            bias_init=nnx.with_metadata(nnx.initializers.zeros, out_sharding=("model",)),
            rngs=rngs,
        )
        self.down = nnx.Linear(
            hidden_features,
            features,
            kernel_init=nnx.with_metadata(initializer, out_sharding=("model", None)),
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.down(nnx.gelu(self.up(x)))
```

The first kernel is split by its outputs and the second by its inputs, so each
device computes its own part of the hidden features. The only communication is the
sum after the second product. This is the layout of
[Megatron-LM](https://arxiv.org/abs/1909.08053). The forward pass names no
collective operation.

Create the model and its optimizer in a compiled function under the mesh. Each
device then allocates only its own part, and the optimizer's moments are split
like the parameters they belong to:

```python
import optax


@nnx.jit
def create() -> tuple[FeedForward, nnx.Optimizer]:
    model = FeedForward(features=64, hidden_features=256, rngs=nnx.Rngs(0))
    return model, nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)


with jax.set_mesh(mesh):
    model, optimizer = create()

kernel = model.up.kernel[...]
print(kernel.shape, kernel.addressable_shards[0].data.shape)  # (64, 256) (64, 64)
```

## Training

The step is the one you would write for one device. Split the batch over `data`
and run it under the mesh:

```python
from substrax.spmd import create_data_parallel_sharding, place_batch_on_shards


@nnx.jit
def train_step(
    model: FeedForward, optimizer: nnx.Optimizer, batch: dict[str, jax.Array]
) -> jax.Array:
    def loss_fn(model: FeedForward) -> jax.Array:
        return jnp.mean((model(batch["x"]) - batch["y"]) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss


batch = {"x": jax.random.normal(jax.random.key(1), (16, 64)), "y": jnp.zeros((16, 64))}

with jax.set_mesh(mesh):
    sharded_batch = place_batch_on_shards(batch, create_data_parallel_sharding(mesh))
    for _ in range(3):
        loss = train_step(model, optimizer, sharded_batch)
```

Check a sharded model against the same model on a mesh of one device. The losses
agree up to rounding, because the sums run in a different order.

`place_nnx_state_on_shards` from `substrax.spmd` splits the state of a model that
already exists.

## Choosing a layout

- Split along `model` when the parameters and their optimizer state do not fit.
  Every product over a split dimension needs a sum between devices, so keep that
  axis inside one machine.
- Put the remaining devices on `data`.
- The size of a split dimension must be a multiple of the size of its mesh axis.
- Profile a step with `jax.profiler.trace` to see how long the communication takes.

Artifex has no pipeline parallelism, which places different layers on different
devices.

## Using less memory on each device

- [Gradient checkpointing](checkpointing.md#gradient-checkpointing) stores fewer
  activations and computes them again in the backward pass.
- [Gradient accumulation](../training/advanced-features.md#gradient-accumulation)
  splits a batch into smaller ones that are processed in turn.

## Next steps

- [Distributed Training](distributed.md): data parallelism, device placement and several hosts
- [Checkpointing](checkpointing.md): saving and restoring sharded state
- [Custom Architectures](architectures.md): writing the model
