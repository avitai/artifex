# Editing with Diffusion

A DDIM sampler without added noise is a fixed map from noise to images. This page trains the model of the [Diffusion Guide](diffusion-guide.md) and uses that map to turn images into noise and back, to blend two images, and to fill in a missing half of an image. The blocks run in order as one program.

## The Model

The images and the model are those of the guide: 8x8 pixels, one bright 3x3 square on a dark background, 36 images in all. The model is sampled with an average of its recent parameters:

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    NoiseScheduleConfig,
    OptimizerConfig,
    StaticThresholdConfig,
    TrainingConfig,
    UNetBackboneConfig,
)
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.models.diffusion import DDIMModel
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import BaseCallback, CallbackList
from artifex.generative_models.training.trainers import DiffusionTrainer, DiffusionTrainingConfig


def all_squares(side):
    """Every 8x8 image of one bright square, as (images, height, width, channels)."""
    dark = jnp.full((8, 8, 1), -1.0)
    corners = [(row, column) for row in range(9 - side) for column in range(9 - side)]
    return jnp.stack([dark.at[r : r + side, c : c + side].set(1.0) for r, c in corners])


def is_one_of(images, references):
    """Whether the bright pixels of each image are those of one of the references."""
    same = (images[:, None] > 0) == (references[None] > 0)
    return jnp.any(jnp.all(same, axis=(2, 3, 4)), axis=1)


squares = all_squares(3)
choice = jax.random.randint(jax.random.key(0), (1024,), 0, len(squares))
train_data = {"image": squares[choice]}

model_config = DDIMConfig(
    name="squares",
    backbone=UNetBackboneConfig(
        name="small_unet",
        hidden_dims=(24,),
        channel_mult=(1,),
        time_embedding_dim=32,
        num_res_blocks=1,
        use_attention=False,
        activation="silu",
        in_channels=1,
        out_channels=1,
    ),
    noise_schedule=NoiseScheduleConfig(name="cosine", schedule_type="cosine", num_timesteps=100),
    input_shape=(8, 8, 1),
    prediction_type="v",
    num_inference_steps=20,
    x0_projection=StaticThresholdConfig(min_value=-1.0, max_value=1.0),
)
model = DDIMModel(model_config, rngs=nnx.Rngs(0))
average = nnx.EMA(model, decay=0.96, only=nnx.Param)


@nnx.jit
def update_average(average, model):
    """Move the average towards the model."""
    average.update(model)


class AverageWeights(BaseCallback):
    """Update the moving average after every training step."""

    def on_batch_end(self, trainer, batch, logs=None):
        """Add the new parameters to the average."""
        update_average(average, trainer.model)


diffusion = DiffusionTrainer(model.noise_schedule, DiffusionTrainingConfig(prediction_type="v"))
training_config = TrainingConfig(
    name="squares_training",
    batch_size=64,
    num_epochs=12,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=7e-3),
)
trainer = Trainer(
    model,
    training_config,
    rng=jax.random.key(0),
    loss_fn=diffusion.create_loss_fn(),
    callbacks=CallbackList([AverageWeights()]),
)
trainer.train(train_data, num_epochs=12, batch_size=64)
sampler = inference_view(average.apply_to(model))  # the averaged parameters, in evaluation mode
```

## A Sampling Loop

`ddim_step` is one step of the sampler. The guide's own loop around it turns noise into images, and one compiled step serves any number of steps:

```python
@nnx.jit
def ddim_step(model, images, timestep, next_timestep):
    """Remove the noise between two timesteps."""
    current = jnp.full((len(images),), timestep)
    following = jnp.full((len(images),), next_timestep)
    prediction = model(images, current)["predicted_noise"]
    return model.ddim_step(images, current, following, prediction, eta=0.0)


def step_pairs(n_steps):
    """Each timestep with the next one. The last one is -1, the clean image."""
    timesteps = sampler.get_ddim_timesteps(n_steps).tolist()
    return list(zip(timesteps, [*timesteps[1:], -1]))


def denoise(noise, n_steps=20):
    """Turn noise into images."""
    images = noise
    for timestep, next_timestep in step_pairs(n_steps):
        images = ddim_step(sampler, images, timestep, next_timestep)
    return images


images = denoise(jax.random.normal(jax.random.key(4), (32, 8, 8, 1)))
print(f"right images {is_one_of(images, squares).mean():.2f}")
```

## Inversion

Without added noise, the steps can be run backwards. `ddim_reverse` turns an image into the noise that generates it, and `denoise` brings the image back:

```python
originals = squares
for n_steps in (20, 50):
    encoded = sampler.ddim_reverse(originals, n_steps)
    restored = denoise(encoded, n_steps)
    is_restored = jnp.all((restored > 0) == (originals > 0), axis=(1, 2, 3))
    print(f"{n_steps} steps: restored {is_restored.mean():.2f}")
```

Both directions are approximations, and their error grows as the steps get fewer. On these images, 20 steps already restore all 36.

## Interpolation

Two images can be blended through their noise. Mixing with a sine and a cosine keeps the variance at one, which the model expects. A plain average would lower it:

```python
first, second = jax.random.normal(jax.random.key(5), (2, 32, 8, 8, 1))
for share in (0.0, 0.25, 0.5, 0.75, 1.0):
    mixed = jnp.cos(share * jnp.pi / 2) * first + jnp.sin(share * jnp.pi / 2) * second
    print(f"share {share}: right images {is_one_of(denoise(mixed), squares).mean():.2f}")
```

The images in between are squares too, not two squares faded into each other.

## Inpainting

To fill in a missing part, keep the known pixels in place: after each step, replace them with the original at the same noise level. The new part is then often wrong where it meets the known one, because it was made before the known pixels were put back. RePaint repairs this by adding the noise of the step again and repeating the step a few times:

```python
known = jnp.zeros((8, 8, 1), dtype=bool).at[:, :4].set(True)  # the left half


def inpaint(originals, key, repeats):
    """Generate the unknown pixels so that they fit the known ones."""
    key, start_key = jax.random.split(key)
    images = jax.random.normal(start_key, originals.shape)
    for timestep, next_timestep in step_pairs(50):
        for repeat in range(repeats):
            key, known_key, again_key = jax.random.split(key, 3)
            images = ddim_step(sampler, images, timestep, next_timestep)
            if next_timestep < 0:
                return jnp.where(known, originals, images)
            level = jnp.full((len(originals),), next_timestep)
            known_noise = jax.random.normal(known_key, originals.shape)
            images = jnp.where(known, sampler.q_sample(originals, level, known_noise), images)
            if repeat < repeats - 1:
                kept = sampler.alphas_cumprod[timestep] / sampler.alphas_cumprod[next_timestep]
                again = jax.random.normal(again_key, originals.shape)
                images = jnp.sqrt(kept) * images + jnp.sqrt(1 - kept) * again
    return images


for repeats in (1, 5):
    completed = inpaint(squares, jax.random.key(6), repeats)
    print(f"{repeats} per step: right images {is_one_of(completed, squares).mean():.2f}")
```

## Further Reading

- [Diffusion Guide](diffusion-guide.md): the model, its training and its samplers
- Song et al. (2021), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502): the deterministic sampler and its inversion
- Lugmayr et al. (2022), [RePaint](https://arxiv.org/abs/2201.09865): inpainting
