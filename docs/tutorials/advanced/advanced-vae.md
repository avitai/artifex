# Advanced VAE Examples

**Level:** Advanced | **Format:** Python + Jupyter

How to build and train four VAE variants with Artifex: β-VAE, β-VAE with capacity
control, conditional VAE and VQ-VAE.

## Files

- **Python Script**: [`examples/generative_models/image/vae/advanced_vae.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/image/vae/advanced_vae.py)
- **Jupyter Notebook**: [`examples/generative_models/image/vae/advanced_vae.ipynb`](https://github.com/avitai/artifex/blob/main/examples/generative_models/image/vae/advanced_vae.ipynb)

## Prerequisites

You need the [Basic VAE Tutorial](../basic/vae-mnist.md) and some experience with JAX and
Flax NNX. The code blocks on this page build on each other, so run them in order.

<div class="grid cards" markdown>

- :material-beta:{ .lg .middle } **β-VAE**

    ---

    Disentangled representations with β-weighting

    [:octicons-arrow-right-24: Learn more](#beta-vae)

- :material-grid:{ .lg .middle } **VQ-VAE**

    ---

    Vector-Quantized VAE for discrete latent spaces

    [:octicons-arrow-right-24: Learn more](#vq-vae)

- :material-filter:{ .lg .middle } **Conditional VAE**

    ---

    Condition generation on labels or attributes

    [:octicons-arrow-right-24: Learn more](#conditional-vae)

- :material-gauge:{ .lg .middle } **β-VAE with Capacity Control**

    ---

    Burgess et al. capacity-based training for stable disentanglement

    [:octicons-arrow-right-24: Learn more](#beta-vae-with-capacity-control)

</div>

## Beta-VAE

β-VAE ([Higgins et al., 2017](https://dblp.uni-trier.de/db/conf/iclr/iclr2017.html#HigginsMPBGBML17)) weights the KL
divergence term of the VAE loss by β. With β > 1 the approximate posterior is pushed
closer to the factorised prior, which encourages disentangled latent dimensions at the
cost of reconstruction quality.

### Basic β-VAE

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration import (
    BetaVAEConfig,
    DecoderConfig,
    EncoderConfig,
)
from artifex.generative_models.models.vae import BetaVAE

encoder_config = EncoderConfig(
    name="encoder",
    input_shape=(28, 28, 1),
    latent_dim=10,
    hidden_dims=(512, 256),
    activation="relu",
)
decoder_config = DecoderConfig(
    name="decoder",
    output_shape=(28, 28, 1),
    latent_dim=10,
    hidden_dims=(256, 512),
    activation="relu",
)

config = BetaVAEConfig(
    name="beta_vae",
    encoder=encoder_config,
    decoder=decoder_config,
    encoder_type="dense",
    beta_default=4.0,
    beta_warmup_steps=1000,  # Raise β linearly from 0 to 4 over 1,000 steps
    reconstruction_loss_type="bce",
)
model = BetaVAE(config, rngs=nnx.Rngs(params=0, dropout=1, sample=2))


@nnx.jit
def train_step(model, optimizer, images, step):
    """Update the model once and return its loss terms."""

    def loss_fn(model):
        losses = model.loss_fn(images, model(images), step=step)
        return losses["total_loss"], losses

    (_, losses), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return losses


# Replace these random images with batches of your own data in [0, 1]
images = jax.random.uniform(jax.random.key(0), (32, 28, 28, 1))

optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
for step in range(10):
    losses = train_step(model, optimizer, images, jnp.asarray(step))

print(f"Loss: {losses['total_loss']:.2f}, KL: {losses['kl_loss']:.2f}, β: {losses['beta']:.3f}")
```

`loss_fn` reads the step to compute the current β. Pass `beta=` to set the weight
yourself.

### Active latent dimensions

A large β can switch latent dimensions off: their posterior equals the prior for every
input. The variance of the posterior mean over a dataset shows which dimensions still
carry information. The threshold of 0.01 is the one used by
[Burda et al. (2016)](https://arxiv.org/abs/1509.00519).

```python
means, _ = model.encode(images)
variances = jnp.var(means, axis=0)

print(f"Active dimensions: {int(jnp.sum(variances > 0.01))} of {variances.size}")
```

### Latent traversals

A traversal changes one latent dimension and keeps the others fixed. In a disentangled
model, each dimension changes one property of the image.

```python
import matplotlib.pyplot as plt


def plot_traversal(model, latent, dimension, values):
    """Decode a latent vector with one dimension replaced by each value."""
    latents = jnp.tile(latent, (len(values), 1)).at[:, dimension].set(values)
    decoded = model.decode(latents)

    figure, axes = plt.subplots(1, len(values), figsize=(15, 2))
    for axis, value, image in zip(axes, values, decoded):
        axis.imshow(image.squeeze(-1), cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(f"{value:.1f}")
        axis.axis("off")
    return figure


figure = plot_traversal(model, means[0], dimension=0, values=jnp.linspace(-3.0, 3.0, 11))
```

## VQ-VAE

VQ-VAE ([van den Oord et al., 2017](https://arxiv.org/abs/1711.00937)) replaces each
continuous encoding with the nearest vector of a learned codebook. The gradient of the
reconstruction loss is copied from the quantised vector to the encoder output.

### VQ-VAE training

`embedding_dim` is the size of a codebook vector. With a dense encoder, set it to the
latent dimension and each image gets one code. A smaller `embedding_dim` that divides the
latent dimension gives several codes per image, as here.

```python
from artifex.generative_models.core.configuration import VQVAEConfig
from artifex.generative_models.models.vae import VQVAE

vqvae_config = VQVAEConfig(
    name="vqvae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(28, 28, 1),
        latent_dim=64,
        hidden_dims=(512, 256),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        output_shape=(28, 28, 1),
        latent_dim=64,
        hidden_dims=(256, 512),
        activation="relu",
    ),
    encoder_type="dense",
    num_embeddings=128,
    embedding_dim=16,  # Four codes per image
    commitment_cost=0.25,
)
vqvae = VQVAE(vqvae_config, rngs=nnx.Rngs(params=0, dropout=1, sample=2))

optimizer = nnx.Optimizer(vqvae, optax.adam(1e-3), wrt=nnx.Param)
for step in range(10):
    losses = train_step(vqvae, optimizer, images, jnp.asarray(step))

print(f"Reconstruction: {losses['reconstruction_loss']:.2f}")
print(f"Codebook: {losses['codebook_loss']:.4f}, commitment: {losses['commitment_loss']:.4f}")
print(f"Perplexity: {losses['perplexity']:.2f} of {vqvae_config.num_embeddings}")
```

!!! warning "Monitor codebook usage"
    Perplexity is the effective number of codes a batch uses. It is 1 when every encoding
    gets the same code and `num_embeddings` when all codes are used equally often. It
    cannot exceed the number of encodings in the batch, so measure it on a batch with
    more encodings than codes.

    A value that stays close to 1 means the codebook has collapsed. Try fewer codes or a
    lower learning rate.

## Conditional VAE

A conditional VAE ([Sohn et al.,
2015](https://papers.nips.cc/paper/5775-learning-structured-output-representation-using-deep-conditional-generative-models))
gives the encoder and the decoder a label, so a sample can be drawn for a chosen class.

### Label-conditional VAE

```python
from artifex.generative_models.core.configuration import ConditionalVAEConfig
from artifex.generative_models.models.vae import ConditionalVAE

cvae_config = ConditionalVAEConfig(
    name="conditional_vae",
    encoder=encoder_config,
    decoder=decoder_config,
    encoder_type="dense",
    num_classes=10,
)
cvae = ConditionalVAE(cvae_config, rngs=nnx.Rngs(params=0, dropout=1, sample=2))


@nnx.jit
def conditional_train_step(model, optimizer, images, labels):
    """Update the model once on labelled images."""

    def loss_fn(model):
        losses = model.loss_fn(images, model(images, y=labels))
        return losses["total_loss"], losses

    (_, losses), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return losses


labels = jnp.arange(32) % 10
optimizer = nnx.Optimizer(cvae, optax.adam(1e-3), wrt=nnx.Param)
for _ in range(10):
    losses = conditional_train_step(cvae, optimizer, images, labels)

# One sample of each class
samples = cvae.generate(n_samples=10, y=jnp.arange(10))
print(samples.shape)  # (10, 28, 28, 1)
```

## Beta-VAE with Capacity Control

Capacity control ([Burgess et al., 2018](https://arxiv.org/abs/1804.03599)) raises the
amount of information the latent code may carry during training instead of fixing β.

### Key Concept

Instead of `reconstruction_loss + β * KL`, the model minimises:

```
L = reconstruction_loss + γ * |KL - C|
```

- `C` is the current capacity in nats. It rises linearly from 0 to `capacity_max` over
  `capacity_num_iter` steps.
- `γ` is a large weight that keeps the KL divergence close to `C`.

### Implementation

The model trains with the `train_step` defined for the β-VAE: `loss_fn` computes the
capacity from the step.

```python
from artifex.generative_models.core.configuration import BetaVAEWithCapacityConfig
from artifex.generative_models.models.vae import BetaVAEWithCapacity

capacity_config = BetaVAEWithCapacityConfig(
    name="beta_vae_capacity",
    encoder=encoder_config,
    decoder=decoder_config,
    encoder_type="dense",
    reconstruction_loss_type="bce",
    use_capacity_control=True,
    capacity_max=25.0,
    capacity_num_iter=5000,
    gamma=1000.0,
)
capacity_model = BetaVAEWithCapacity(
    capacity_config, rngs=nnx.Rngs(params=0, dropout=1, sample=2)
)

optimizer = nnx.Optimizer(capacity_model, optax.adam(1e-3), wrt=nnx.Param)
for step in range(10):
    losses = train_step(capacity_model, optimizer, images, jnp.asarray(step))

print(f"KL: {losses['kl_loss']:.2f}, capacity: {losses['current_capacity']:.2f}")
```

During a full run, `kl_loss` should follow `current_capacity`. If it does not, the weight
`gamma` is too small or the capacity rises too fast.

## Choosing a variant

| Variant | Use it when | Watch |
| --- | --- | --- |
| β-VAE | One factor per latent dimension matters more than sharp reconstructions | `kl_loss`, active dimensions |
| β-VAE with capacity control | A fixed β gives poor reconstructions or a collapsed posterior | `kl_loss` against `current_capacity` |
| Conditional VAE | Labels are available and samples must come from a chosen class | Samples per class |
| VQ-VAE | A discrete code is needed, for compression or for a prior over codes | `perplexity` |

Total losses of different variants are not comparable: each minimises a different
objective.

## Next Steps

<div class="grid cards" markdown>

- :material-blur:{ .lg .middle } **Diffusion Guide**

    ---

    Study the retained diffusion runtime, training flow, and API surface

    [:octicons-arrow-right-24: Diffusion guide](../../user-guide/models/diffusion-guide.md)

- :material-vector-polyline:{ .lg .middle } **Flow Guide**

    ---

    Review the retained flow architectures and public APIs

    [:octicons-arrow-right-24: Flow guide](../../user-guide/models/flow-guide.md)

- :material-book-open-variant:{ .lg .middle } **VAE Guide**

    ---

    Return to the complete VAE documentation

    [:octicons-arrow-right-24: VAE guide](../../user-guide/models/vae-guide.md)

</div>
