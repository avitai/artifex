# Diffusion Models User Guide

A diffusion model learns to remove noise. To generate, it starts from pure noise and removes a little of it at each step. This guide trains a small model on synthetic images and samples from it. The blocks run in order as one program. [Editing with Diffusion](diffusion-editing.md) uses the same model for inversion, interpolation and inpainting.

[Diffusion Models Explained](../concepts/diffusion-explained.md) has the theory.

## Quick Start

Each image has 8x8 pixels and shows one bright 3x3 square on a dark background. There are 36 such images, so it is easy to tell whether a generated image is right:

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

schedule_config = NoiseScheduleConfig(name="cosine", schedule_type="cosine", num_timesteps=100)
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
    noise_schedule=schedule_config,
    input_shape=(8, 8, 1),
    prediction_type="v",
    num_inference_steps=20,
    x0_projection=StaticThresholdConfig(min_value=-1.0, max_value=1.0),
)
model = DDIMModel(model_config, rngs=nnx.Rngs(0))

diffusion = DiffusionTrainer(
    model.noise_schedule,
    DiffusionTrainingConfig(prediction_type="v"),
)
training_config = TrainingConfig(
    name="squares_training",
    batch_size=64,
    num_epochs=12,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=7e-3),
)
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


trainer = Trainer(
    model,
    training_config,
    rng=jax.random.key(0),
    loss_fn=diffusion.create_loss_fn(),
    callbacks=CallbackList([AverageWeights()]),
)
metrics = trainer.train(train_data, num_epochs=12, batch_size=64)
averaged = average.apply_to(model)

samples = averaged.sample(32, rngs=nnx.Rngs(sample=1))
print(f"loss {metrics['loss']:.2f}, right images {is_one_of(samples, squares).mean():.2f}")
```

Nearly all of the generated images are one of the 36. The model is sampled with an average of its recent parameters, which [Averaged Weights](#averaged-weights) explains.

Images are `(height, width, channels)` with values in [-1, 1]. `x0_projection` clips the model's estimate of the clean image to that range at each sampling step, and the noise estimate is recomputed from the clipped image. Leave it out (the default, `None`) for data with no fixed range, such as latents or physical quantities. `DynamicThresholdConfig(percentile=...)` rescales each sample by a percentile of its absolute values instead (Saharia et al., 2022).

## The Parts of a Model

`DDPMModel` and `DDIMModel` have the same parts and the same training. They differ in how `sample` works by default: `DDPMModel` goes through every timestep and adds noise at each one, and `DDIMModel` takes `num_inference_steps` steps without adding noise.

| Part | Setting | Notes |
| --- | --- | --- |
| Network | `backbone` | `UNetBackboneConfig` for images, `UNet2DConditionBackboneConfig` for images with a text embedding. For your own network set `backbone=None` and pass the module to the model, as in [Diffusion with Labels](diffusion-labels.md) |
| Noise schedule | `noise_schedule` | `schedule_type` is `"linear"`, `"cosine"`, `"quadratic"` or `"sqrt"`; `num_timesteps` is the number of noise levels. `beta_start` and `beta_end` do not apply to the cosine schedule |
| What the network predicts | `prediction_type` | `"epsilon"` is the noise, `"x0"` the clean image, `"v"` a mix of both that is well scaled at every noise level |

The noise schedule can be used on its own. This prints how much of the image is left at four timesteps:

```python
timesteps = jnp.array([0, 25, 50, 99])
print("share of the image's variance:", model.noise_schedule.alphas_cumprod[timesteps].round(3))


@nnx.jit
def predict(model, images, timesteps):
    """The network's output for noisy images."""
    return model(images, timesteps)["predicted_noise"]


noise = jax.random.normal(jax.random.key(1), (4, 8, 8, 1))
noisy = model.q_sample(squares[:4], timesteps, noise)
prediction = predict(model, noisy, timesteps)
```

The output is called `predicted_noise` for every prediction type. Here it holds v.

A linear schedule with the default `beta_start` and `beta_end` is made for 1,000 timesteps. With fewer, the last timestep still shows the image, and sampling starts from noise the model has not seen. The cosine schedule ends in noise for any number of timesteps.

## Training

`DiffusionTrainer` computes the loss. Its settings are separate from the model's, except that both must have the same `prediction_type`. With two different ones, the loss raises an error.

| Setting | Values | Meaning |
| --- | --- | --- |
| `timestep_sampling` | `"uniform"`, `"logit_normal"`, `"mode"` | Which noise levels are trained most. `"logit_normal"` prefers the middle, `"mode"` high noise |
| `loss_weighting` | `"uniform"`, `"snr"`, `"min_snr"`, `"edm"` | How the noise levels are weighted. `"min_snr"` limits the weight of low noise at `snr_gamma` |

### Averaged Weights

The parameters move with the noise of each batch, so the quality of the samples changes from step to step. Diffusion models are usually sampled with an average of the recent parameters, which is steadier. In the Quick Start, `nnx.EMA` keeps that average, and the `AverageWeights` callback updates it after each training step.

The decay sets how far back the average reaches: 0.96 is about the last 25 updates, 0.999 the last 1,000. The average starts at the model's parameters when it is created, so keep that reach well below the number of steps. The Quick Start takes 192 steps, after which the starting parameters keep a weight of 0.96^192, about 0.0004. A checkpoint of the `Trainer` does not hold the average.

## Sampling

`sample(n)` uses the model's own sampler. The other one can be named. Pass `rngs` to choose the noise:

```python
every_timestep = averaged.sample(32, scheduler="ddpm", rngs=nnx.Rngs(sample=3))
print(f"ddpm, 100 steps: right images {is_one_of(every_timestep, squares).mean():.2f}")
```

`sample(n, steps=10)` takes 10 DDIM steps. `sample(n, eta=1.0)` adds as much noise at each step as DDPM would; `eta=0.0`, the default, adds none, so the first noise alone decides the image.

### Your Own Sampling Loop

`ddim_step` is one step of the sampler. A loop around it gives access to the images between the steps, and one compiled step serves any number of them:

```python
from artifex.generative_models.core.sampling.inference import inference_view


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


sampler = inference_view(averaged)  # the same parameters, in evaluation mode
noise = jax.random.normal(jax.random.key(4), (32, 8, 8, 1))
for n_steps in (3, 5, 10, 20):
    images = denoise(noise, n_steps)
    print(f"{n_steps} steps: right images {is_one_of(images, squares).mean():.2f}")
```

Three steps are too few. From 10 on, more steps change little. How many a model needs depends on the data and the schedule, so measure it.

## Editing Images

[Editing with Diffusion](diffusion-editing.md) trains the same model and runs the loop above backwards to turn images into noise, blends two images through their noise, and fills in a missing half of an image.

## Generating from a Label

[Diffusion with Labels](diffusion-labels.md) trains a network of your own that sees a label, and uses classifier-free guidance.

## Other Diffusion Models

| Model | What differs | Reference |
| --- | --- | --- |
| `ScoreDiffusionModel` | Trained by denoising score matching with a continuous noise level | [Score](../../models/score.md) |
| `LDMModel` | Diffusion in the latent space of an autoencoder | [Latent diffusion](../../models/latent.md) |
| `DiTModel` | A transformer in place of the U-Net | [DiT](../../models/dit.md) |
| `StableDiffusionModel` | Latent diffusion from a text prompt | [Stable Diffusion](../../models/stable_diffusion.md) |

These models have samplers of their own, which do not yet offer the settings described here. One sampler for all of them is planned in [issue 71](https://github.com/avitai/artifex/issues/71).

## Troubleshooting

| What you see | What to check |
| --- | --- |
| `ValueError` about the prediction type | `DiffusionTrainingConfig` and the model configuration need the same `prediction_type` |
| Samples are noise although the loss falls | The data is outside [-1, 1], or the schedule's last timestep still shows the image |
| Samples are nearly right | Train longer, average the weights, and compare prediction types |
| Sampling is slow | Use fewer DDIM steps, and compile the step if you write the loop yourself |

## Further Reading

- [Training Guide](../training/training-guide.md): schedules, checkpoints and callbacks
- [MNIST Tutorial](../../tutorials/basic/diffusion-mnist.md) and [API Reference](../../api/models/diffusion.md)
- Ho et al. (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Song et al. (2021), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- Nichol and Dhariwal (2021), [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672): the cosine schedule
- Salimans and Ho (2022), [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512): v-prediction
- Hang et al. (2023), [Efficient Diffusion Training via Min-SNR Weighting Strategy](https://arxiv.org/abs/2303.09556)
