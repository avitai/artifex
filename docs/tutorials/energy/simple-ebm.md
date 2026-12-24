# Simple Energy-Based Model (EBM) Example

**Level:** Intermediate | **Runtime:** ~2 minutes (CPU) / ~30 seconds (GPU) | **Format:** Python + Jupyter

## Overview

This example shows the parts of an Energy-Based Model (EBM): energy functions, Langevin dynamics, the contrastive divergence loss, the sample buffer of persistent contrastive divergence, and a deep convolutional energy function. It does not train a model to convergence. For a training loop see the [EBM guide](../../user-guide/models/ebm-guide.md#training-ebms).

## What You'll Learn

- Energy function computation and interpretation
- Langevin dynamics for MCMC sampling
- Contrastive divergence (CD) training
- Persistent contrastive divergence with sample buffers
- Deep EBM architectures with residual connections
- Score function estimation

## Files

- **Python Script**: [`examples/generative_models/energy/simple_ebm_example.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/energy/simple_ebm_example.py)
- **Jupyter Notebook**: [`examples/generative_models/energy/simple_ebm_example.ipynb`](https://github.com/avitai/artifex/blob/main/examples/generative_models/energy/simple_ebm_example.ipynb)

## Quick Start

### Run the Python Script

```bash
# Install Artifex if needed
pip install avitai-artifex

# Run the example
python examples/generative_models/energy/simple_ebm_example.py
```

### Run the Jupyter Notebook

```bash
# Install Artifex if needed
pip install avitai-artifex

# Launch Jupyter
jupyter lab examples/generative_models/energy/simple_ebm_example.ipynb
```

## Key Concepts

### Energy-Based Models

EBMs define a probability distribution through an energy function:

$$p(x) = \frac{\exp(-E(x))}{Z}$$

Where:

- $E(x)$ is the energy function (lower energy = higher probability)
- $Z$ is the partition function (normalization constant)

### Langevin Dynamics

Sampling from the model using Langevin dynamics:

$$x_{t+1} = x_t - \eta \nabla_x E(x_t) + \sigma \cdot \text{noise}$$

Where $\eta$ is `step_size`, $\sigma$ is `noise_scale` and the noise is Gaussian. With $\eta = \sigma^2 / 2$ and small steps, the samples follow the model's own distribution.

### Contrastive Divergence Loss

Training objective that contrasts real data with model samples:

$$\mathcal{L}_{CD} = E_{x \sim p_{data}}[E(x)] - E_{x \sim p_{model}}[E(x)]$$

The goal is to:

- **Lower energy** for real data samples
- **Raise energy** for generated samples

### Persistent Contrastive Divergence

A version of CD that keeps the end points of its chains in a buffer and continues from them in the next iteration, so the chains run for more steps in total.

## Code Structure

The example demonstrates 9 major sections:

1. **Simple EBM Creation**: Basic energy-based model for MNIST
2. **Energy Computation**: Computing and interpreting energy values
3. **MCMC Sampling**: Generating samples using Langevin dynamics
4. **Configuration System**: Declarative model creation
5. **Contrastive Divergence**: Computing the CD loss
6. **Persistent CD**: Drawing samples with a buffer
7. **Deep EBM**: Complex architectures with residual connections
8. **Visualization**: Analyzing samples and energy landscapes
9. **Summary**: Key takeaways and experiments

## Example Code

### Creating a Simple EBM

```python
from flax import nnx
import jax.numpy as jnp
from artifex.generative_models.models.energy import create_mnist_ebm

# Initialize RNG
rngs = nnx.Rngs(0)

# Create EBM using factory function (recommended for MNIST)
ebm = create_mnist_ebm(rngs=rngs)

# Compute energy for data
data = jnp.ones((32, 28, 28, 1))
energy = ebm.energy(data)
print(f"Energy shape: {energy.shape}")  # (32,)
```

### Langevin Dynamics Sampling

```python
import jax
from artifex.generative_models.models.energy import langevin_dynamics

# Initialize samples
init_key, chain_key = jax.random.split(jax.random.key(0))
init_samples = jax.random.normal(init_key, (16, 28, 28, 1))

# Generate samples using MCMC (Langevin dynamics)
samples = langevin_dynamics(
    energy_fn=ebm.energy,
    initial_samples=init_samples,
    n_steps=100,
    step_size=0.01,
    noise_scale=0.005,
    key=chain_key,
)
```

### Contrastive Divergence Training

```python
# Samples from the model, started from noise
real_data = jax.random.uniform(jax.random.key(1), (16, 28, 28, 1), minval=-1.0, maxval=1.0)

# The loss and its parts
losses = ebm.contrastive_divergence_loss(real_data, samples, alpha=0.01)

print(f"Total loss: {losses['total_loss']:.4f}")
print(f"Real energy: {losses['real_energy_mean']:.4f}")
print(f"Fake energy: {losses['fake_energy_mean']:.4f}")
```

Training takes the gradient of `total_loss` with respect to the parameters, with the samples held constant.

### Persistent Contrastive Divergence

```python
from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import EBM

# Configure sample buffer for persistent CD
buffer_config = SampleBufferConfig(
    name="buffer",
    capacity=10000,
    reinit_prob=0.05,  # Probability that a chain starts from noise
)

# Full EBM config with sample buffer
config = EBMConfig(
    name="ebm_pcd",
    input_dim=784,
    energy_network=EnergyNetworkConfig(
        name="energy_net",
        hidden_dims=(256, 128),
        activation="swish",
    ),
    mcmc=MCMCConfig(name="mcmc", n_steps=60, step_size=0.01),
    sample_buffer=buffer_config,
)

ebm_pcd = EBM(config, rngs=nnx.Rngs(0))

# Compute the losses of a batch; the chains start from the buffer and end in it
batch = {"data": real_data.reshape(16, -1)}
losses = ebm_pcd.train_step(batch, rngs=nnx.Rngs(1))
print(losses["total_loss"])
```

`train_step` returns the losses and fills the buffer. It does not change the parameters: the [EBM guide](../../user-guide/models/ebm-guide.md#basic-training-loop) shows the optimizer step.

### Deep EBM Architecture

```python
from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy import DeepEBM

# Create energy network configuration
energy_network_config = EnergyNetworkConfig(
    name="deep_energy_network",
    hidden_dims=(32, 64, 128),  # Channel progression (tuple)
    activation="silu",
    network_type="cnn",
    use_residual=True,
)

# Create MCMC sampling configuration
mcmc_config = MCMCConfig(
    name="langevin_mcmc",
    n_steps=100,
    step_size=0.005,
    noise_scale=0.001,
)

# Create sample buffer configuration
sample_buffer_config = SampleBufferConfig(
    name="replay_buffer",
    capacity=8192,
    reinit_prob=0.05,
)

# Create deep EBM configuration with nested configs
deep_config = DeepEBMConfig(
    name="deep_ebm",
    input_shape=(32, 32, 3),
    energy_network=energy_network_config,
    mcmc=mcmc_config,
    sample_buffer=sample_buffer_config,
    alpha=0.001,
)

# Create model
deep_ebm = DeepEBM(config=deep_config, rngs=nnx.Rngs(0))
```

## Features Demonstrated

### Energy Function Design

- MLP-based energy functions
- CNN-based energy functions
- Deep architectures with residual connections
- Group normalization in the convolutional blocks

### MCMC Sampling

- Langevin dynamics implementation
- Step size tuning
- Temperature control
- Chain length

### Training Techniques

- The contrastive divergence loss
- The sample buffer of persistent contrastive divergence

### Advanced Architectures

- Deep convolutional EBMs
- Residual connections
- Group normalization
- Deeper CNN stacks for complex image data

## Experiments to Try

1. **Modify energy architecture**: Try different hidden dimensions or activation functions
2. **Tune MCMC parameters**: Experiment with step sizes, number of steps, temperature
3. **Compare CD vs Persistent CD**: Observe training stability and sample quality
4. **Add noise annealing**: Gradually reduce noise during sampling
5. **Conditional EBMs**: Extend to conditional generation with labels
6. **Hybrid models**: Combine EBMs with other generative models

## Next Steps

After understanding this example:

1. **Training Loop**: Train on data of a known density with the [EBM guide](../../user-guide/models/ebm-guide.md#basic-training-loop), then on images
2. **Score Matching**: Explore score matching as an alternative to CD
3. **Conditional Generation**: Add class or attribute conditioning
4. **Energy Landscape Analysis**: Visualize and analyze learned energy functions
5. **Compositional Generation**: Combine multiple EBMs for complex generation

## Troubleshooting

### Samples Look Like Noise

- Compare the largest move of a step, `step_size * grad_clip`, with `noise_scale`. At the defaults it is 0.0003 against 0.005, so the chain is close to a random walk
- See [Choosing the Sampler Settings](../../user-guide/models/ebm-guide.md#choosing-the-sampler-settings)

### Training Instability

- Check that the energy gap oscillates around zero. A large or growing gap is a problem of the sampler
- Then reduce the learning rate or increase `alpha`

### Slow Sampling

- Compile the chain, for example inside an `nnx.jit` update
- Start chains from the buffer, so that fewer steps are needed

### Memory Issues

- Reduce buffer size for persistent CD
- Use smaller batch sizes
- Reduce model size (fewer hidden dims)

## Additional Resources

- **Paper**: [A Tutorial on Energy-Based Learning](http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf)
- **Paper**: [Training Products of Experts by Minimizing Contrastive Divergence](https://www.cs.toronto.edu/~hinton/absps/tr00-004.pdf)
- **Artifex EBM Guide**: [EBM Guide](../../user-guide/models/ebm-guide.md)
- **API Reference**: [EBM API](../../api/models/ebm.md)

## Related Examples

- [MCMC Sampling](../../core/mcmc.md) - The samplers of `core.sampling`
- [DiT Demo](../diffusion/dit-demo.md) - Transformer-based generation
