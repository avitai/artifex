# Diffusion with Labels

A diffusion model can generate what a label asks for. This page gives a network the label, trains it, and strengthens the label with classifier-free guidance. The blocks run in order as one program. The [diffusion guide](diffusion-guide.md) has the basics.

## A Network That Sees the Label

Each image has 8x8 pixels and shows one bright square with a side of 2, 3 or 4 pixels. The side is the label. `UNetBackboneConfig` builds a network that ignores labels, so this one gets them as extra input channels. Any module that takes `(images, timesteps, conditioning=...)` can be the backbone:

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    NoiseScheduleConfig,
    StaticThresholdConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.models.backbones.unet import UNet
from artifex.generative_models.models.diffusion import DDIMModel


def all_squares(side):
    """Every 8x8 image of one bright square, as (images, height, width, channels)."""
    dark = jnp.full((8, 8, 1), -1.0)
    corners = [(row, column) for row in range(9 - side) for column in range(9 - side)]
    return jnp.stack([dark.at[r : r + side, c : c + side].set(1.0) for r, c in corners])


def is_one_of(images, references):
    """Whether the bright pixels of each image are those of one of the references."""
    same = (images[:, None] > 0) == (references[None] > 0)
    return jnp.any(jnp.all(same, axis=(2, 3, 4)), axis=1)


NO_LABEL = 3
by_side = [all_squares(side) for side in (2, 3, 4)]
labelled_images = jnp.concatenate(by_side)
labels = jnp.repeat(jnp.arange(3), jnp.array([len(images) for images in by_side]))


class LabelledUNet(nnx.Module):
    """A U-Net that sees the label as four constant channels."""

    def __init__(self, *, rngs):
        """Build the network for one image channel and four label channels."""
        config = UNetBackboneConfig(
            name="labelled_unet",
            hidden_dims=(16, 32),
            channel_mult=(1, 2),
            num_res_blocks=1,
            use_attention=False,
            activation="silu",
            in_channels=1 + 4,
            out_channels=1,
        )
        self.unet = UNet(config, rngs=rngs)

    def __call__(self, images, timesteps, *, conditioning):
        """Predict from the noisy images and their labels."""
        channels = jax.nn.one_hot(conditioning, 4)[:, None, None, :]
        channels = jnp.broadcast_to(channels, (*images.shape[:-1], 4))
        return self.unet(jnp.concatenate([images, channels], axis=-1), timesteps)


labelled_config = DDIMConfig(
    name="labelled_squares",
    backbone=None,
    noise_schedule=NoiseScheduleConfig(
        name="cosine", schedule_type="cosine", num_timesteps=200
    ),
    input_shape=(8, 8, 1),
    prediction_type="v",
    x0_projection=StaticThresholdConfig(min_value=-1.0, max_value=1.0),
)
labelled_model = DDIMModel(
    labelled_config, backbone=LabelledUNet(rngs=nnx.Rngs(0)), rngs=nnx.Rngs(1)
)
```

## Training

The model's `loss_fn` passes `batch["conditioning"]` to the backbone, which `DiffusionTrainer` does not. So this model is trained in a loop of its own. One label in ten is replaced with `NO_LABEL`. The model then also learns to generate without a label, which guidance needs:

```python
N_STEPS = 600
optimizer = nnx.Optimizer(
    labelled_model, optax.adam(optax.cosine_decay_schedule(8e-3, N_STEPS)), wrt=nnx.Param
)


@nnx.jit
def train_step(model, optimizer, images, labels, key):
    """One update on a batch of labelled images."""
    drop_key, timestep_key, noise_key = jax.random.split(key, 3)
    is_dropped = jax.random.bernoulli(drop_key, 0.1, labels.shape)
    batch = {"x": images, "conditioning": jnp.where(is_dropped, NO_LABEL, labels)}

    def loss_fn(model):
        """The denoising loss, with the timesteps and the noise of this step."""
        return model.loss_fn(batch, rngs=nnx.Rngs(timestep=timestep_key, noise=noise_key))[
            "total_loss"
        ]

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss


for key in jax.random.split(jax.random.key(7), N_STEPS):
    batch_key, step_key = jax.random.split(key)
    batch = jax.random.randint(batch_key, (32,), 0, len(labels))
    loss = train_step(labelled_model, optimizer, labelled_images[batch], labels[batch], step_key)
print(f"loss {loss:.2f}")
```

## Classifier-Free Guidance

The model now predicts with and without the label. Guidance moves the prediction along the difference between the two. A scale of 0 ignores the label, 1 is the plain prediction for the label, and above 1 the label counts for more:

```python
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.models.diffusion import ClassifierFreeGuidance


@nnx.jit
def guided_step(model, images, timestep, next_timestep, labels, scale):
    """One DDIM step with classifier-free guidance."""
    current = jnp.full((len(images),), timestep)
    following = jnp.full((len(images),), next_timestep)
    guidance = ClassifierFreeGuidance(scale, jnp.full_like(labels, NO_LABEL))
    prediction = guidance(model, images, current, labels)
    return model.ddim_step(images, current, following, prediction, eta=0.0)


labelled_sampler = inference_view(labelled_model)  # evaluation mode
timesteps = labelled_sampler.get_ddim_timesteps(20).tolist()
step_pairs = list(zip(timesteps, [*timesteps[1:], -1]))  # -1 is the clean image
wanted = jnp.repeat(jnp.arange(3), 128)
noise = jax.random.normal(jax.random.key(8), (len(wanted), 8, 8, 1))
for scale in (0.0, 1.0, 1.5, 4.0):
    images = noise
    for timestep, next_timestep in step_pairs:
        images = guided_step(labelled_sampler, images, timestep, next_timestep, wanted, scale)
    is_right = jnp.stack(
        [is_one_of(images[wanted == label], by_side[label]).mean() for label in range(3)]
    )
    print(f"scale {scale}: right side {is_right.mean():.2f}")
```

A scale a little above 1 helps. A large one pushes the images away from the data: at 4 fewer are right than at 1.5, and none of the wrong ones is a square. The best scale depends on the model, so try several on your data.

`ClassifierGuidance` uses the gradient of a separate classifier instead of a second prediction. The [guidance reference](../../models/guidance.md) lists both.

## When Samples Ignore the Label

Check that the backbone uses `conditioning`, and that the labels reach it during training. `UNetBackboneConfig` builds a network that ignores them, and `DiffusionTrainer` does not pass them on.

## Further Reading

- [Diffusion Guide](diffusion-guide.md): schedules, averaged weights and sampling
- Ho and Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
