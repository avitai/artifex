# VAE User Guide

A variational autoencoder (VAE) compresses each input into a few latent numbers and rebuilds the input from them. The latent numbers follow a known distribution, so new data can be drawn by decoding random ones. This guide trains small VAEs on synthetic images, looks at what they learned, and adds class labels and a codebook. The blocks run in order as one program.

[VAE Explained](../concepts/vae-explained.md) has the theory.

## Quick Start

Each image has 16x16 pixels and shows one round blob. Two numbers describe an image, the row and the column of the blob's centre, so it is easy to see what the model learned:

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


model = train_vae(VAETrainingConfig(beta=0.5, kl_annealing="none"))

rebuilt = model.reconstruct(test_images, rngs=nnx.Rngs(sample=1))
print(f"squared error per pixel {jnp.mean((rebuilt - test_images) ** 2):.4f}")
average = train_data["image"].mean(axis=0)
print(f"always the average image {jnp.mean((average - test_images) ** 2):.4f}")

samples = model.sample(16, rngs=nnx.Rngs(sample=2))
print(samples.shape)  # (16, 16, 16, 1)
```

The decoders end in a sigmoid, so scale the images to [0, 1].

The encoder uses batch normalisation unless its config sets `use_batch_norm=False`. After `model.eval()`, it normalises with the statistics collected during training instead of those of the current batch. `sample`, `reconstruct`, `interpolate` and `latent_traversal` always do that. `model.encode(...)`, `model.decode(...)` and `model(...)` follow the mode of the model.

## The Parts of a Model

| Part | Setting | Notes |
| --- | --- | --- |
| Encoder | `EncoderConfig` | `hidden_dims` are the layer widths, or the channels of a convolutional encoder. `latent_dim` is the number of latent values |
| Decoder | `DecoderConfig` | `latent_dim` has to equal the encoder's. `hidden_dims` usually go the other way round |
| Kind of network | `encoder_type` | `"dense"` or `"cnn"`, for both the encoder and the decoder |

Each layer of a convolutional encoder halves the height and the width. This one ends with 4x4 maps of 32 channels:

```python
from dataclasses import replace

cnn_model = VAE(
    VAEConfig(
        name="cnn_vae",
        encoder=replace(encoder, hidden_dims=(16, 32)),
        decoder=replace(decoder, hidden_dims=(32, 16)),
        encoder_type="cnn",
    ),
    rngs=nnx.Rngs(0),
)

outputs = cnn_model(test_images[:4], rngs=nnx.Rngs(sample=1))
print({name: value.shape for name, value in outputs.items()})
```

A forward pass returns the rebuilt images, the mean and the log-variance of the latent values, and the latent values `z`. Pass call-time `rngs` in training mode to draw `z` stochastically; in `.eval()` mode `z` is the posterior mean deterministically.

## The Weight of the KL Term

The loss balances reconstruction error against the KL divergence from a standard normal prior, controlled by `beta`, KL warm-up schedules, and free bits. See [KL Weight and Posterior Collapse](vae-kl-regularization.md) for a runnable comparison across `beta` values, linear warm-up, and free bits on the same dataset.

## The Latent Space

`encode` returns the mean and the log-variance. Interpolation walks on a straight line between the means of two images:

```python
mean, log_var = model.encode(test_images)
print(mean.shape)  # (256, 8)

ends = blobs(jnp.array([[5.0, 5.0], [10.0, 10.0]]))
path = model.interpolate(ends[:1], ends[1:], steps=5)
print(centres_of(path).round(1))
```

The blob moves from one place to the other. In pixel space, a mixture of the two images would show two faint blobs.

A traversal changes one latent value and keeps the others. Pick a dimension with a large KL divergence, since the decoder ignores one near zero:

```python
def kl_per_latent(model, images):
    """The average KL divergence of each latent dimension."""
    mean, log_var = model.encode(images)
    return jnp.mean(0.5 * (mean**2 + jnp.exp(log_var) - 1 - log_var), axis=0)


kl = kl_per_latent(model, test_images)
print(kl.round(2))

traversal = model.latent_traversal(
    test_images[:1], dim=int(jnp.argmax(kl)), range_vals=(-2.0, 2.0), steps=5
)
print(centres_of(traversal).round(1))
```

Nothing in the loss asks for one latent value per property of the image, so a traversal can move the blob along both axes.

## Generating

`sample` draws standard normal latent values and decodes them. `temperature` multiplies the latent values. Below 1 the samples are more alike:

```python
for temperature in (0.5, 1.0):
    samples = model.sample(256, temperature=temperature, rngs=nnx.Rngs(sample=3))
    print(temperature, "spread of the centres:", jnp.std(centres_of(samples), axis=0).round(1))
```

`reconstruct(images)` draws the latent values, as in training. `reconstruct(images, deterministic=True)` decodes their mean, which removes the noise from a model that uses its latents. A latent that the model ignores has a mean of zero for every image, while the drawn values are rarely all near zero. The decoder gets a point it was not trained on, so judge a model with a large `beta` by drawn values.

## Conditional VAE

A `ConditionalVAE` gets the class of each image, in the encoder and in the decoder. Here the class is the quadrant of the blob. The labels reach the model through a loss of your own:

```python
from artifex.generative_models.core.configuration import ConditionalVAEConfig
from artifex.generative_models.models.vae import ConditionalVAE


def quadrant(centres):
    """0 to 3 for top left, top right, bottom left and bottom right."""
    return 2 * (centres[:, 0] > 7.5) + (centres[:, 1] > 7.5)


conditional = ConditionalVAE(
    ConditionalVAEConfig(
        name="conditional_vae",
        encoder=encoder,
        decoder=decoder,
        encoder_type="dense",
        num_classes=4,
        kl_weight=0.5,
    ),
    rngs=nnx.Rngs(0),
)


def conditional_loss(model, batch, rng, step):
    """The VAE loss of images with labels."""
    rngs = nnx.Rngs(sample=rng) if rng is not None else None
    losses = model.loss_fn(batch["image"], model(batch["image"], y=batch["label"], rngs=rngs))
    return losses["total_loss"], losses


labelled = {**train_data, "label": quadrant(centres)}
trainer = Trainer(conditional, training_config, rng=jax.random.key(0), loss_fn=conditional_loss)
trainer.train(labelled, num_epochs=14, batch_size=64)

wanted = jnp.repeat(jnp.arange(4), 64)
samples = conditional.sample(256, y=wanted, rngs=nnx.Rngs(sample=4))
print(f"in the right quadrant {jnp.mean(quadrant(centres_of(samples)) == wanted):.2f}")
```

Labels are integers or one-hot rows. Use `encoder_type="dense"`, since the convolutional networks do not take labels.

## VQ-VAE

A VQ-VAE replaces the latent values by entries of a codebook. The encoder's output is cut into pieces of `embedding_dim` values, and each piece becomes the nearest entry. With a `latent_dim` of 8 and an `embedding_dim` of 2, four codes describe an image:

```python
from artifex.generative_models.core.configuration import VQVAEConfig
from artifex.generative_models.models.vae import VQVAE

vq_model = VQVAE(
    VQVAEConfig(
        name="vq_vae",
        encoder=encoder,
        decoder=decoder,
        encoder_type="dense",
        num_embeddings=64,
        embedding_dim=2,
        commitment_cost=0.25,
    ),
    rngs=nnx.Rngs(0),
)


def vq_loss(model, batch, rng, step):
    """Reconstruction, codebook and commitment losses."""
    losses = model.loss_fn(batch["image"], model(batch["image"]))
    return losses["total_loss"], losses


trainer = Trainer(vq_model, training_config, rng=jax.random.key(0), loss_fn=vq_loss)
trainer.train(train_data, num_epochs=14, batch_size=64)
vq_model.eval()

outputs = vq_model(test_images)
codes = outputs["encoding_indices"].reshape(-1, 4)
error = jnp.mean((outputs["reconstructed"] - test_images) ** 2)
print(f"squared error per pixel {error:.4f}, codes of the first image {codes[0]}")
print(f"entries in use, as a perplexity: {outputs['perplexity']:.0f} of 64")
```

The reconstruction loss is the binary cross-entropy, which takes images in [0, 1]. A low perplexity means that most entries are never chosen. Use a smaller codebook then.

The four codes of an image depend on each other, so codes drawn at random do not give good images. Train a second model on the sequences in `codes`, such as the transformer of the [Autoregressive Guide](autoregressive-guide.md), and decode what it generates:

```python
pieces = vq_model.embeddings(codes[:4])  # (images, codes per image, embedding_dim)
decoded = vq_model.decode(pieces.reshape(4, -1))
print(bool(jnp.allclose(decoded, outputs["reconstructed"][:4], atol=1e-5)))  # True
```

## Troubleshooting

### Every Output Looks the Same

The posterior has collapsed. Print the KL divergence of each latent dimension, as above. If all of them are near zero, lower `beta`, or use a warm-up or free bits.

### Rebuilt Images Are Blurry

Lower `beta` first. If the images stay blurry with a very small weight, the network or `latent_dim` is too small. The squared error itself prefers the average of several possible images to any one of them.

### Samples Are Poor but Rebuilt Images Are Good

The latent values of the data are not close to a standard normal. Raise `beta`, or sample with a temperature below 1.

### The Loss Becomes NaN

Lower the learning rate, or set `gradient_clip_norm` in the `OptimizerConfig`. Check that the images are in [0, 1].

## Next Steps

- [KL Weight and Posterior Collapse](vae-kl-regularization.md): comparing `beta`, warm-up schedules and free bits
- [VAE Explained](../concepts/vae-explained.md): the theory
- [VAE API Reference](../../api/models/vae.md): the classes and their arguments
- [VAE MNIST Tutorial](../../tutorials/basic/vae-mnist.md): a complete example on real images
- [Training Guide](../training/training-guide.md): schedules, callbacks, checkpoints and custom loops
