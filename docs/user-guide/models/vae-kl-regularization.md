# KL Weight and Posterior Collapse

A VAE loss balances reconstruction error against the KL divergence from a standard normal prior. Changing the KL weight `beta`, annealing it during training, or setting free bits trades reconstruction fidelity against sample quality and prevents posterior collapse. This companion to the [VAE User Guide](vae-guide.md) trains six models on the same synthetic blob images to measure each setting directly. The blocks run in order as one program.

## Setup

Each image has 16x16 pixels and shows one round blob described by its row and column centre:

```python
import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    OptimizerConfig,
    TrainingConfig,
    VAEConfig,
)
from artifex.generative_models.models.vae import VAE
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig

PIXELS = jnp.arange(16.0)


def blobs(centres):
    """Images of one blob, as (images, height, width, channels) with values in [0, 1]."""
    rows = jnp.exp(-((PIXELS - centres[:, :1]) ** 2) / 4.5)
    columns = jnp.exp(-((PIXELS - centres[:, 1:]) ** 2) / 4.5)
    return (rows[:, :, None] * columns[:, None, :])[..., None]


def centres_of(images):
    """The centre of mass of each image."""
    mass = images.sum(axis=(1, 2, 3))
    rows = images.sum(axis=(2, 3)) @ PIXELS / mass
    columns = images.sum(axis=(1, 3)) @ PIXELS / mass
    return jnp.stack([rows, columns], axis=1)


centres = jax.random.uniform(jax.random.key(0), (2048, 2), minval=4.0, maxval=11.0)
test_centres = jax.random.uniform(jax.random.key(1), (256, 2), minval=4.0, maxval=11.0)
train_data = {"image": blobs(centres)}
test_images = blobs(test_centres)

encoder = EncoderConfig(
    name="encoder",
    input_shape=(16, 16, 1),
    latent_dim=8,
    hidden_dims=(256, 128),
    activation="relu",
)
decoder = DecoderConfig(
    name="decoder",
    latent_dim=8,
    output_shape=(16, 16, 1),
    hidden_dims=(128, 256),
    activation="relu",
)
training_config = TrainingConfig(
    name="blob_training",
    batch_size=64,
    num_epochs=14,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
)


def train_vae(objective_config):
    """Train a new VAE with these settings of the loss."""
    model = VAE(
        VAEConfig(name="blob_vae", encoder=encoder, decoder=decoder, encoder_type="dense"),
        rngs=nnx.Rngs(0),
    )
    loss_fn = VAETrainer(objective_config).create_loss_fn()
    trainer = Trainer(model, training_config, rng=jax.random.key(0), loss_fn=loss_fn)
    trainer.train(train_data, num_epochs=14, batch_size=64)
    model.eval()
    return model
```

## The Weight of the KL Term

The loss has two parts. The first is the squared error, summed over the pixels of an image. The second is the KL divergence, which measures how far the latent distribution of an image is from a standard normal one. `beta` is the weight of the second:

```python
def kl_per_latent(model, images):
    """The average KL divergence of each latent dimension."""
    mean, log_var = model.encode(images)
    return jnp.mean(0.5 * (mean**2 + jnp.exp(log_var) - 1 - log_var), axis=0)


def report(name, model):
    """Print how well a model rebuilds, how many latents it uses and how good its samples are."""
    rebuilt = model.reconstruct(test_images, rngs=nnx.Rngs(sample=1))
    samples = model.sample(256, rngs=nnx.Rngs(sample=2))
    print(
        f"{name}: rebuild error {jnp.mean((rebuilt - test_images) ** 2):.4f},",
        f"latents in use {jnp.sum(kl_per_latent(model, test_images) > 0.1)},",
        f"sample error {jnp.mean((samples - blobs(centres_of(samples))) ** 2):.4f}",
    )


import tempfile
from jax.experimental.compilation_cache import compilation_cache

_prev_cache_dir = jax.config.jax_compilation_cache_dir
_prev_min_secs = jax.config.jax_persistent_cache_min_compile_time_secs
_prev_min_bytes = jax.config.jax_persistent_cache_min_entry_size_bytes

with tempfile.TemporaryDirectory(prefix="artifex-vae-cache-") as cache_dir:
    compilation_cache.reset_cache()
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    try:
        for beta in (0.01, 0.1, 1.0, 4.0):
            report(f"beta {beta}", train_vae(VAETrainingConfig(beta=beta, kl_annealing="none")))
    finally:
        jax.config.update("jax_compilation_cache_dir", _prev_cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", _prev_min_secs)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", _prev_min_bytes)
        compilation_cache.reset_cache()
```

The sample error compares each generated image with a perfect blob in the same place. A small `beta` rebuilds well but leaves the latent values far from the standard normal, so the samples are poor. At 1.0 the model uses two latents, as many as the data needs, and the rebuilt images get worse. At 4.0 it ignores the latents and always returns the average image. This is called posterior collapse.

Where that happens depends on the data. With the squared error, the loss fits images whose pixels carry normal noise with variance `beta / 2`. For `beta=1` the standard deviation is 0.7, which is large for values in [0, 1]. An image with more pixels has a larger error sum, so it supports a larger `beta`.

`VAETrainer` takes the weight from `VAETrainingConfig`. The `kl_weight` of the model's config applies only to `model.loss_fn`, for loops of your own.

## Against Collapse

Two settings help when a model ignores its latents. Both have a cost:

```python
report(
    "warm-up",
    train_vae(VAETrainingConfig(beta=1.0, kl_annealing="linear", kl_warmup_steps=300)),
)
report(
    "free bits",
    train_vae(VAETrainingConfig(beta=2.0, kl_annealing="none", free_bits=0.5)),
)
```

- A warm-up raises the weight from zero over `kl_warmup_steps`, so the model learns to use the latents before the KL term pushes back. `"sigmoid"` and `"cyclical"` are other shapes. The default is a linear warm-up over 10,000 steps, so a shorter run never reaches `beta`.
- Free bits give every latent dimension an amount of KL that costs nothing, in nats. All the dimensions are then used, also the ones that the data does not need.

## Next Steps

- [VAE User Guide](vae-guide.md): quick start, latent traversal, Conditional VAE and VQ-VAE
- [VAE Explained](../concepts/vae-explained.md): the theory
- [VAE API Reference](../../api/models/vae.md): the classes and their arguments
