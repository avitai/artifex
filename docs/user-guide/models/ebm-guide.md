# Energy-Based Models User Guide

Complete guide to building, training, and using Energy-Based Models with Artifex.

## Overview

This guide shows how to configure, train and sample EBMs in Artifex:

<div class="grid cards" markdown>

- :material-cog: **Configure EBMs**

    ---

    Set up energy functions and MCMC sampling parameters

- :material-play: **Train Models**

    ---

    Train with persistent contrastive divergence and check the sampler

- :material-creation: **Generate Samples**

    ---

    Sample using Langevin dynamics

- :material-tune: **Tune & Debug**

    ---

    Choose the sampler settings and find common problems

</div>

---

## Quick Start

### Basic EBM Example

Artifex provides factory functions for common use cases:

```python
import jax.numpy as jnp
from flax import nnx
from artifex.generative_models.models.energy import create_mnist_ebm

# Initialize RNGs
rngs = nnx.Rngs(0)

# Create an EBM for images of shape (28, 28, 1)
model = create_mnist_ebm(rngs=rngs)

# Compute energy for a batch of images
batch = jnp.ones((4, 28, 28, 1))
output = model(batch)

print(f"Energy values: {output['energy']}")
print(f"Score shape: {output['score'].shape}")

# Run the sampling chain (the model is not trained yet, so the samples are noise)
samples = model.generate(n_samples=4, shape=(28, 28, 1))
print(f"Generated samples shape: {samples.shape}")
```

### Configuration-Based Approach

For more control, use the config-based API:

```python
from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import EBM

# Configure energy network
energy_config = EnergyNetworkConfig(
    name="energy_net",
    hidden_dims=(128, 256, 128),
    activation="silu",
    network_type="mlp",
)

# Configure MCMC sampling
mcmc_config = MCMCConfig(
    name="langevin",
    n_steps=60,           # Number of MCMC steps
    step_size=10.0,       # See "Choosing the Sampler Settings"
    noise_scale=0.005,
)

# Configure sample buffer (replay buffer)
buffer_config = SampleBufferConfig(
    name="buffer",
    capacity=8192,        # Maximum samples to store
    reinit_prob=0.05,     # Probability to reinitialize samples
)

# Create EBM config
config = EBMConfig(
    name="mnist_ebm",
    input_dim=784,  # Flattened MNIST
    energy_network=energy_config,
    mcmc=mcmc_config,
    sample_buffer=buffer_config,
    alpha=0.01,  # Regularization
)

# Create model
rngs = nnx.Rngs(params=0, noise=1, sample=2)
model = EBM(config, rngs=rngs)
```

---

## Creating EBM Models

### 1. Standard EBM (MLP Energy Function)

For tabular or low-dimensional data:

```python
from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import EBM

# MLP energy function configuration
energy_config = EnergyNetworkConfig(
    name="tabular_energy",
    hidden_dims=(256, 256, 128),
    activation="gelu",
    dropout_rate=0.1,
    network_type="mlp",
)

# MCMC sampling configuration
mcmc_config = MCMCConfig(
    name="mcmc",
    n_steps=60,
    step_size=0.005,
    noise_scale=0.1,
    clip_value=100.0,
)

# Sample buffer configuration
buffer_config = SampleBufferConfig(
    name="buffer",
    capacity=4096,
)

# Create EBM config
config = EBMConfig(
    name="tabular_ebm",
    input_dim=16,  # Number of features, scaled to [-1, 1]
    energy_network=energy_config,
    mcmc=mcmc_config,
    sample_buffer=buffer_config,
    alpha=0.01,
)

rngs = nnx.Rngs(params=0, noise=1, sample=2)
model = EBM(config, rngs=rngs)
```

**Key Parameters:**

| Config Class | Parameter | Default | Description |
|-------------|-----------|---------|-------------|
| `EnergyNetworkConfig` | `network_type` | "mlp" | Energy function architecture ("mlp" or "cnn") |
| `EnergyNetworkConfig` | `hidden_dims` | (128, 128) | Hidden layer dimensions |
| `EnergyNetworkConfig` | `activation` | "gelu" | Activation function name |
| `EnergyNetworkConfig` | `use_bias` | `True` | Whether the linear maps have a bias |
| `EnergyNetworkConfig` | `use_residual` | `False` | Whether each hidden layer adds its input to its output |
| `EnergyNetworkConfig` | `batch_norm` | `False` | Whether to normalize hidden layers over the batch |
| `EnergyNetworkConfig` | `dropout_rate` | 0.0 | Dropout rate; above 0, pass keys with `model.contrastive_divergence_loss(real, fake, rngs=nnx.Rngs(dropout=seed))` |
| `MCMCConfig` | `n_steps` | 60 | Number of Langevin dynamics steps |
| `MCMCConfig` | `step_size` | 0.01 | Factor of the energy gradient in a step |
| `MCMCConfig` | `noise_scale` | 0.005 | Standard deviation of the noise in a step |
| `MCMCConfig` | `clip_value` | 0.03 | Largest magnitude of each gradient entry in a step |
| `MCMCConfig` | `temperature` | 1.0 | Divides the energy during sampling |
| `SampleBufferConfig` | `capacity` | 8192 | Maximum samples in replay buffer |
| `SampleBufferConfig` | `reinit_prob` | 0.05 | Probability that a chain starts from noise |
| `EBMConfig` | `alpha` | 0.01 | Weight of the squared energies in the loss |

### 2. CNN Energy Function (for Images)

For image data:

```python
from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import DeepEBM

# CNN energy network for images
energy_config = EnergyNetworkConfig(
    name="image_energy",
    hidden_dims=(64, 128, 256),
    activation="silu",
    network_type="cnn",
)

mcmc_config = MCMCConfig(
    name="mcmc",
    n_steps=60,
    step_size=10.0,
    noise_scale=0.005,
)

buffer_config = SampleBufferConfig(
    name="buffer",
    capacity=8192,
    reinit_prob=0.05,
)

config = DeepEBMConfig(
    name="image_ebm",
    input_shape=(32, 32, 3),  # CIFAR-10 dimensions (H, W, C)
    energy_network=energy_config,
    mcmc=mcmc_config,
    sample_buffer=buffer_config,
    alpha=0.01,
)

rngs = nnx.Rngs(params=0, noise=1, sample=2)
model = DeepEBM(config, rngs=rngs)
```

### 3. Deep EBM (Complex Data)

The same model with residual blocks and more layers:

```python
from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import DeepEBM

energy_config = EnergyNetworkConfig(
    name="deep_energy",
    hidden_dims=(32, 64, 128, 256),
    activation="silu",
    network_type="cnn",
    use_residual=True,
)

mcmc_config = MCMCConfig(
    name="mcmc",
    n_steps=60,
    step_size=10.0,
    noise_scale=0.005,
)

buffer_config = SampleBufferConfig(
    name="buffer",
    capacity=8192,
)

config = DeepEBMConfig(
    name="deep_ebm",
    input_shape=(32, 32, 3),
    energy_network=energy_config,
    mcmc=mcmc_config,
    sample_buffer=buffer_config,
    alpha=0.01,
)

rngs = nnx.Rngs(params=0, noise=1, sample=2)
model = DeepEBM(config, rngs=rngs)
```

**Deep EBM Features:**

- **Residual connections**: `use_residual=True` adds the input of each block to its output
- **Normalization**: the convolutional blocks use group normalization, or batch normalization with `batch_norm=True`. Group normalization keeps the energy of a sample independent of the rest of the batch

---

## Training EBMs

### Basic Training Loop

Each update needs samples from the current model. Persistent contrastive divergence takes the starting points of its chains from the model's sample buffer, runs the chains, and puts the end points back. The example learns a density in two dimensions, so that the result can be checked:

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.models.energy import EBM, langevin_dynamics


def two_clusters(key, n):
    """Draw points from two Gaussians centred at (-0.5, 0) and (0.5, 0)."""
    side_key, noise_key = jax.random.split(key)
    side = jax.random.bernoulli(side_key, 0.5, (n,))
    centres = jnp.stack([jnp.where(side, 0.5, -0.5), jnp.zeros(n)], axis=1)
    return centres + 0.15 * jax.random.normal(noise_key, (n, 2))


@nnx.jit
def update(model, optimizer, real, start, key):
    """Run the chains from start, then take one optimizer step."""
    fake = langevin_dynamics(
        inference_view(model).energy,
        start,
        n_steps=model.mcmc.n_steps,
        step_size=model.mcmc.step_size,
        noise_scale=model.mcmc.noise_scale,
        grad_clip=model.mcmc.clip_value,
        key=key,
    )

    def loss_fn(model):
        losses = model.contrastive_divergence_loss(real, fake, alpha=0.01)
        return losses["total_loss"], losses

    (_, losses), gradients = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, gradients)
    return losses, fake


def train(model, optimizer, batches, key):
    """Update the model on every batch and return the energy gap of each update."""
    gaps = []
    for real in batches:
        key, start_key, chain_key = jax.random.split(key, 3)
        start = model.sample_buffer.sample_initial(real.shape[0], real.shape[1:], key=start_key)
        losses, fake = update(model, optimizer, real, start, chain_key)
        model.sample_buffer.update_buffer(fake)
        gaps.append(losses["fake_energy_mean"] - losses["real_energy_mean"])
    return jnp.stack(gaps)


model = EBM(
    EBMConfig(
        name="two_clusters",
        input_dim=2,
        energy_network=EnergyNetworkConfig(
            name="energy", hidden_dims=(64, 64), activation="silu", network_type="mlp"
        ),
        mcmc=MCMCConfig(
            name="mcmc", n_steps=60, step_size=0.005, noise_scale=0.1, clip_value=100.0
        ),
        sample_buffer=SampleBufferConfig(name="buffer", capacity=2048),
    ),
    rngs=nnx.Rngs(params=0, noise=1, sample=2),
)
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

data_keys = jax.random.split(jax.random.key(1), 1000)
gaps = train(model, optimizer, (two_clusters(key, 128) for key in data_keys), jax.random.key(2))
```

The chains run inside the compiled update. The buffer is a Python object, so it is read and written outside. `contrastive_divergence_loss` returns $\mathbb{E}[E(x_\text{data})] - \mathbb{E}[E(x_\text{gen})]$ plus `alpha` times the mean squared energies.

`model.train_step(batch)` computes the same losses and fills the buffer, but it does not change the parameters. Use it to look at a batch, not to train.

### Checking the Result

In two dimensions the density can be normalized on a grid and compared with the true one:

```python
axis = jnp.linspace(-1.0, 1.0, 81)
grid = jnp.stack(jnp.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
log_model = jax.nn.log_softmax(-model.energy(grid))

centres = jnp.array([[-0.5, 0.0], [0.5, 0.0]])
squared_distance = ((grid[:, None] - centres) ** 2).sum(axis=-1)
log_data = jax.nn.log_softmax(jax.nn.logsumexp(-squared_distance / (2 * 0.15**2), axis=1))

divergence = float(jnp.sum(jnp.exp(log_data) * (log_data - log_model)))
print(f"KL divergence from the data to the model: {divergence:.2f}")
print(f"Mean energy gap over the last 100 updates: {float(gaps[-100:].mean()):.2f}")
```

A uniform density has a divergence of 1.68 here. The trained model reaches about 0.05.

### Monitoring the Energy Gap

The energy gap is the mean energy of the samples minus the mean energy of the data. In a healthy run it **oscillates around zero**, and a batch with a negative gap is normal ([Nijkamp et al., 2020](https://arxiv.org/abs/1903.12370)). A gap that stays large or keeps growing means that the chains do not follow the model: the loss then falls because the samples have high energy, not because the model fits the data.

### Choosing the Sampler Settings

A step of `langevin_dynamics` adds noise of standard deviation `noise_scale`, then moves each entry against its energy gradient by `step_size` times the gradient. The gradient entry is first limited to `grad_clip`, which is `clip_value` in `MCMCConfig`. Three checks follow from this:

1. **The temperature.** For small steps the chain samples $e^{-E(x)/T}$ with $T$ = `noise_scale ** 2 / (2 * step_size)`. To sample the model's own distribution, set `step_size = noise_scale ** 2 / 2` and leave `temperature` at 1.
2. **The limit.** `clip_value` has to be larger than the gradients of the energy, or the chain samples another distribution.
3. **The move.** One step moves an entry by at most `step_size * clip_value`. When this is much smaller than `noise_scale`, the chain is close to a random walk.

The defaults, `step_size=0.01`, `noise_scale=0.005` and `clip_value=0.03`, fail the third check: the largest move is 0.0003. On the two clusters above, with the other settings unchanged and one run each, they give:

| Setting | `step_size` | `noise_scale` | `clip_value` | KL divergence | Mean gap, last 100 of 1,000 updates |
|---------|-------------|---------------|--------------|---------------|-------------------------------------|
| Matched step | 0.005 | 0.1 | 100 | 0.05 | 0.06 |
| Defaults | 0.01 | 0.005 | 0.03 | 4.26 | 18.2 |

For **images**, a matched step with little noise is very short, so published models use a larger step and accept a lower temperature. The `step_size=10.0` with `noise_scale=0.005` and a limit of 0.03 in the image configurations above comes from the [UvA tutorial on deep energy models](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial8/Deep_Energy_Models.html), which trains on MNIST. Such a model gives samples, but its energies are not a calibrated log-density. The [theory page](../concepts/ebm-explained.md#hyperparameter-guidelines) lists the settings of other papers.

---

## Generating Samples

### Sampling from the Model

`generate` runs the chain of the model's `MCMCConfig`. An option passed to the call replaces the
configured value for that call; `grad_clip` is the option for `clip_value`.

```python
samples = model.generate(
    n_samples=1000,
    shape=(2,),           # Shape of each sample, without the batch dimension
    n_steps=1000,
    rngs=nnx.Rngs(0),     # Keys for this draw; the model's own when omitted
)

print(f"Generated samples shape: {samples.shape}")
print(f"Share of samples in the left cluster: {float((samples[:, 0] < 0).mean()):.2f}")
```

The chains start from uniform noise, so they need more steps than the chains of training, which continue from the buffer. Sampling uses the model in inference mode and leaves its own mode as it is.

More steps help only when the chain samples the right distribution. Change `step_size` and `noise_scale` together, as described in [Choosing the Sampler Settings](#choosing-the-sampler-settings).

### Sampling from the Buffer

```python
# Samples that the training chains left in the buffer
buffer_samples = model.sample_from_buffer(n_samples=16)
```

---

## Advanced Techniques

### 1. Sample Buffer Management

```python
print(f"The buffer holds {model.sample_buffer.num_samples} samples")

# Start again from noise, for example after a change of the sampler settings
model.sample_buffer.clear()
```

### 2. Energy Landscape Visualization

For two-dimensional data:

```python
import matplotlib.pyplot as plt

def visualize_energy_landscape(model, data_range=(-1, 1), resolution=100):
    """Plot the energy on a square grid."""
    x = jnp.linspace(data_range[0], data_range[1], resolution)
    y = jnp.linspace(data_range[0], data_range[1], resolution)
    X, Y = jnp.meshgrid(x, y)

    # Compute energy for each point
    points = jnp.stack([X.ravel(), Y.ravel()], axis=1)
    energies = model.energy(points)
    energies = energies.reshape(resolution, resolution)

    # Plot
    plt.figure(figsize=(10, 8))
    plt.contourf(X, Y, energies, levels=50, cmap='viridis')
    plt.colorbar(label='Energy')
    plt.title('Energy Landscape')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.show()

visualize_energy_landscape(model)
```

### 3. Annealed Langevin Sampling

A chain that starts at a high temperature crosses between modes more easily. Lowering the temperature to 1 then brings it to the model's distribution:

```python
from functools import partial


@partial(nnx.jit, static_argnames=("n_samples", "shape", "n_steps"))
def annealed_sampling(model, *, n_samples, shape, n_steps, step_size, key):
    """Run Langevin dynamics while the temperature falls from 10 to 1."""
    start_key, chain_key = jax.random.split(key)
    energy_gradient = jax.grad(lambda x: model.energy(x).sum())

    def step(samples, inputs):
        temperature, step_key = inputs
        noise = jax.random.normal(step_key, samples.shape)
        samples = samples - step_size * energy_gradient(samples)
        return samples + jnp.sqrt(2 * step_size * temperature) * noise, None

    start = jax.random.uniform(start_key, (n_samples, *shape), minval=-1.0, maxval=1.0)
    schedule = (jnp.geomspace(10.0, 1.0, n_steps), jax.random.split(chain_key, n_steps))
    samples, _ = jax.lax.scan(step, start, schedule)
    return samples


annealed_samples = annealed_sampling(
    model, n_samples=16, shape=(2,), n_steps=1000, step_size=0.005, key=jax.random.key(0)
)
```

This draws samples. It is not annealed importance sampling, which estimates the normalizing constant.

---

## Troubleshooting

### Common Issues and Solutions

Check the chains first. Most problems of contrastive training come from samples that do not follow the model.

| Symptom | Check | Then try |
|---------|-------|----------|
| Energies grow without bound, NaN losses | Whether the gap stays far from zero: the chains do not reach low energies | Other sampler settings, a larger `alpha`, a smaller learning rate |
| Samples look like noise | `step_size * clip_value` against `noise_scale` | A larger step or limit, more steps |
| All samples look similar | How many chains start from noise | A larger `reinit_prob`, longer chains |
| Sudden divergence after a stable phase | The energies of data and samples just before it | A smaller learning rate, clipping of the parameter gradients with `optax.clip_by_global_norm` |

### Checking a Model

```python
def diagnose(model, real, *, n_steps, key):
    """Return the energies of the data, of noise, and of chains started from that noise."""
    start_key, chain_key = jax.random.split(key)
    start = jax.random.uniform(start_key, real.shape, minval=-1.0, maxval=1.0)
    samples = langevin_dynamics(
        inference_view(model).energy,
        start,
        n_steps=n_steps,
        step_size=model.mcmc.step_size,
        noise_scale=model.mcmc.noise_scale,
        grad_clip=model.mcmc.clip_value,
        key=chain_key,
    )
    return {
        "data energy": float(model.energy(real).mean()),
        "noise energy": float(model.energy(start).mean()),
        "sample energy": float(model.energy(samples).mean()),
    }


diagnostics = diagnose(
    model, two_clusters(jax.random.key(3), 256), n_steps=1000, key=jax.random.key(4)
)
for name, energy in diagnostics.items():
    print(f"{name}: {energy:.2f}")
```

For a trained model the sample energy is close to the data energy, and both are below the energy of noise. A sample energy near the noise energy means that the chains hardly move.

---

## Best Practices

### 1. Start Simple

Start with data whose density is known, such as the two clusters above, and check the sampler there. The factory functions build a model in one call:

```python
from artifex.generative_models.models.energy import create_simple_ebm

simple_model = create_simple_ebm(
    input_dim=2,
    rngs=nnx.Rngs(params=0, noise=1, sample=2),
    hidden_dims=(64, 64),
    activation="silu",
    mcmc_steps=60,
    step_size=0.005,
    noise_scale=0.1,
)
```

`create_simple_ebm`, `create_mnist_ebm` and `create_cifar_ebm` take the settings of
`EnergyModelSettings`: `hidden_dims`, `activation`, `use_residual`, `dropout_rate`, `mcmc_steps`,
`step_size`, `noise_scale`, `sample_buffer_capacity`, `reinit_prob` and `alpha`. Any other name
raises `TypeError`. The limit on the gradient, `clip_value`, is set through `MCMCConfig`.

### 2. Gradually Increase Complexity

```python
from artifex.generative_models.models.energy import create_mnist_ebm, create_cifar_ebm

# Images of shape (28, 28, 1)
medium_model = create_mnist_ebm(
    rngs=rngs,
    hidden_dims=(128, 256),
    mcmc_steps=60,
    step_size=10.0,
    sample_buffer_capacity=4096,
)

# Images of shape (32, 32, 3), with residual blocks
complex_model = create_cifar_ebm(
    rngs=rngs,
    hidden_dims=(64, 128, 256, 512),
    use_residual=True,
    mcmc_steps=60,
    step_size=10.0,
    sample_buffer_capacity=8192,
)
```

### 3. Scale the Data to the Sampler's Range

The chains are clipped to $[-1, 1]$, so the data has to lie in the same range. Training on images often adds the sampler's noise to the data as well, so that noise alone does not tell data and samples apart:

```python
def preprocess(images, *, key=None):
    """Scale uint8 images to [-1, 1] and, with a key, add the sampler's noise."""
    images = images.astype(jnp.float32) / 127.5 - 1.0
    if key is None:
        return images
    noise = 0.005 * jax.random.normal(key, images.shape)
    return jnp.clip(images + noise, -1.0, 1.0)
```

---

## Training on Images

The `train` function above takes any EBM and any batches of the right shape. `image_batches` stands for your own iterator over uint8 images of shape `(batch, 28, 28, 1)`:

```text
image_model = create_mnist_ebm(
    rngs=nnx.Rngs(params=0, noise=1, sample=2),
    step_size=10.0,
    noise_scale=0.005,
)
optimizer = nnx.Optimizer(image_model, optax.adam(1e-4), wrt=nnx.Param)

noise_keys = jax.random.split(jax.random.key(0), num_batches)
batches = (preprocess(images, key=key) for images, key in zip(image_batches, noise_keys))
gaps = train(image_model, optimizer, batches, jax.random.key(1))

samples = image_model.generate(n_samples=64, shape=(28, 28, 1), n_steps=256)
```

Look at the samples during training as well as the gap. No single number shows how good they are.

---

## Further Reading

- [EBM Explained](../concepts/ebm-explained.md) - Theoretical foundations
- [EBM API Reference](../../api/models/ebm.md) - Complete API documentation
- [Training Guide](../training/training-guide.md) - General training workflows
- [Examples](../../tutorials/energy/simple-ebm.md) - More EBM examples

---

## Summary

- An EBM gives data a low energy and everything else a higher one.
- Each training update needs samples of the current model. The chains that draw them decide whether training works.
- Set `step_size`, `noise_scale` and `clip_value` together, and test them on a density you know.
- The energy gap should oscillate around zero. A large or growing gap is a problem of the sampler.

For theoretical understanding, see the [EBM Explained guide](../concepts/ebm-explained.md).
