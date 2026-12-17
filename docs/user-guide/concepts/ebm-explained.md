# Energy-Based Models (EBMs) Explained

<div class="grid cards" markdown>

- :material-lightning-bolt:{ .lg .middle } **Energy Functions**

    ---

    Learn distributions by assigning low energy to data and high energy to non-data, capturing complex dependencies

- :material-chart-scatter-plot:{ .lg .middle } **Flexible Modeling**

    ---

    No architectural constraints—any neural network can define the energy landscape

- :material-check-decagram:{ .lg .middle } **Unified Framework**

    ---

    Simultaneously perform classification, generation, and out-of-distribution detection

- :material-sync:{ .lg .middle } **MCMC Sampling**

    ---

    Generate samples by traversing the energy landscape using Markov Chain Monte Carlo methods

</div>

---

!!! tip "New here?"
    For a one-page map of how EBMs fit next to VAEs, GANs, Diffusion, Flows, and Autoregressive models, start with [**Generative Models — A Unified View**](generative-models-unified.md). This page is the deep-dive on energy-based models specifically.

## Overview

Energy-Based Models (EBMs), formalised in the influential tutorial by [LeCun, Chopra, Hadsell, Ranzato & Huang (2006)](http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf) and put on a deep-learning footing by [Du & Mordatch (2019)](https://arxiv.org/abs/1903.08689), are a class of **deep generative models** that learn data distributions by assigning scalar energy values to every possible configuration. Unlike models that explicitly parameterize probability distributions, EBMs define probabilities implicitly through an energy function: **lower energy corresponds to higher probability**. Later work trains them without long Markov chains, or combines them with flows and diffusion: see [Recent Advances (2024–2026)](#recent-advances-20242026-energy-flow-methods-and-implicit-ebms) below.

**What makes EBMs special?**

EBMs solve generative modeling from a fundamentally different perspective. Rather than learning to directly generate samples (GANs) or compress data through bottlenecks (VAEs), EBMs learn an **energy landscape** where:

- **Data regions have low energy** - the model assigns favorable (low) energy to realistic configurations
- **Non-data regions have high energy** - implausible configurations receive unfavorable (high) energy
- **Sampling traverses the landscape** - MCMC methods move from high to low energy regions
- **No architectural constraints** - any neural network architecture can define the energy function

### The Intuition: Probability Through Energy

Think of EBMs like a physical landscape with hills and valleys:

1. **The Energy Function** defines the terrain—each point (data configuration) has an elevation (energy value). Data points sit in deep valleys (low energy), while meaningless noise occupies high peaks (high energy).

2. **Training Shapes the Landscape** - The model learns to carve valleys where training data exists and raise peaks everywhere else, creating a terrain that naturally guides samples toward realistic outputs.

3. **Sampling Rolls Downhill** - Like a ball released on a hillside, MCMC sampling iteratively moves toward lower energy, eventually settling in valleys that correspond to realistic data.

4. **Probability is Energy-Based** - The probability of any configuration depends on its energy through the Boltzmann distribution: $p(x) \propto e^{-E(x)}$. Lower energy means exponentially higher probability.

An EBM is therefore an explicit density known up to its normalizing constant. It needs neither a normalized density nor a separate generator network.

---

## Mathematical Foundation

### The Boltzmann Distribution

EBMs define probability distributions through the **Boltzmann distribution**:

$$
p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta}
$$

where:

- $E_\theta(x)$ is the **energy function** parameterized by neural network with weights $\theta$
- $Z_\theta = \int e^{-E_\theta(x')} dx'$ is the **partition function** (normalizing constant)
- Lower energy $E_\theta(x)$ corresponds to higher probability $p_\theta(x)$

```mermaid
graph TD
    X["Data x"] --> E["Energy Function<br/>E_θ(x)"]
    E --> NegE["-E_θ(x)"]
    NegE --> Exp["exp(-E_θ(x))"]
    Exp --> Norm["÷ Z_θ"]
    Z["Partition Function<br/>Z_θ = ∫ exp(-E_θ(x')) dx'"] --> Norm
    Norm --> P["Probability p_θ(x)"]

    style X fill:#e1f5ff
    style E fill:#fff3cd
    style P fill:#c8e6c9
    style Z fill:#ffccbc
```

**Why the exponential?** The exponential function ensures probabilities are positive and creates sharp distinctions between energy levels—a small energy difference produces a large probability ratio.

### The Intractable Partition Function

The partition function $Z_\theta$ poses the **fundamental challenge** in EBM training:

$$
Z_\theta = \int e^{-E_\theta(x)} dx
$$

This integral sums over **all possible configurations** of $x$, which becomes intractable for high-dimensional data:

- **Images (256×256×3)**: $Z_\theta$ requires integration over $196{,}608$-dimensional space
- **Text (512 tokens, vocab 50k)**: $Z_\theta$ requires summing over $(50{,}000)^{512} \approx 10^{2406}$ configurations

The intractability of $Z_\theta$ makes **maximum likelihood training** directly infeasible and necessitates alternative training methods.

### Energy Functions and Neural Networks

The energy function $E_\theta(x)$ can be implemented using **any neural network architecture**:

**Multi-Layer Perceptron (MLP) Energy:**

$$
E_\theta(x) = \text{MLP}_\theta(x) \in \mathbb{R}
$$

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx

import artifex.generative_models.models.energy as ebm


class MLPEnergyFunction(nnx.Module):
    def __init__(self, hidden_dims, input_dim, *, rngs):
        layers = []
        for dim in hidden_dims:
            layers.append(nnx.Linear(input_dim, dim, rngs=rngs))
            input_dim = dim
        self.layers = nnx.List(layers)
        self.output = nnx.Linear(input_dim, 1, rngs=rngs)

    def __call__(self, x):
        for layer in self.layers:
            x = nnx.relu(layer(x))
        return self.output(x).squeeze(-1)  # Scalar energy


energy_fn = MLPEnergyFunction([32, 32], input_dim=2, rngs=nnx.Rngs(0))
energies = energy_fn(jnp.ones((4, 2)))  # [4]: one energy per input
```

**Convolutional Energy (for images):**

$$
E_\theta(x) = \text{CNN}_\theta(x) \in \mathbb{R}
$$

```python
class CNNEnergyFunction(nnx.Module):
    def __init__(self, hidden_dims, input_channels, *, rngs):
        conv_layers = []
        for out_channels in hidden_dims:
            conv_layers.append(
                nnx.Conv(input_channels, out_channels,
                         kernel_size=(3, 3), rngs=rngs)
            )
            input_channels = out_channels
        self.conv_layers = nnx.List(conv_layers)
        self.output = nnx.Linear(hidden_dims[-1], 1, rngs=rngs)

    def __call__(self, x):
        for conv in self.conv_layers:
            x = nnx.relu(conv(x))
        x = jnp.mean(x, axis=(1, 2))  # Global average pool
        return self.output(x).squeeze(-1)


cnn_energy_fn = CNNEnergyFunction([8, 16], input_channels=1, rngs=nnx.Rngs(0))
image_energies = cnn_energy_fn(jnp.ones((4, 8, 8, 1)))  # [4]
```

**Key properties:**

- **Scalar output** - energy function outputs single real number per input
- **Unrestricted architecture** - no invertibility, dimension matching, or structural requirements
- **Learned landscape** - network parameters define the energy surface topology

---

## Training Energy-Based Models

### Maximum Likelihood: The Ideal but Intractable Approach

The maximum likelihood objective seeks to maximize the log-probability of observed data:

$$
\max_\theta \mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)]
$$

Substituting the Boltzmann distribution:

$$
\log p_\theta(x) = -E_\theta(x) - \log Z_\theta
$$

Taking gradients with respect to $\theta$:

$$
\nabla_\theta \log p_\theta(x) = -\nabla_\theta E_\theta(x) - \nabla_\theta \log Z_\theta
$$

The first term $-\nabla_\theta E_\theta(x)$ is tractable—just backpropagation through the energy function evaluated at data $x$.

The second term is problematic:

$$
\nabla_\theta \log Z_\theta = \frac{1}{Z_\theta} \nabla_\theta Z_\theta = \frac{1}{Z_\theta} \int \nabla_\theta e^{-E_\theta(x')} dx'
$$

$$
= -\int \frac{e^{-E_\theta(x')}}{Z_\theta} \nabla_\theta E_\theta(x') dx' = -\mathbb{E}_{x' \sim p_\theta}[\nabla_\theta E_\theta(x')]
$$

The two terms together give

$$
\nabla_\theta \log p_\theta(x) = -\nabla_\theta E_\theta(x) + \mathbb{E}_{x' \sim p_\theta}[\nabla_\theta E_\theta(x')].
$$

The expectation requires **samples from the model distribution** $p_\theta(x)$, which have to be drawn again as the model changes. The methods below approximate it or avoid it.

### Contrastive Divergence: Practical Approximation

**Contrastive Divergence (CD)** ([Hinton, 2002 — Neural Computation](https://www.cs.toronto.edu/~hinton/absps/tr00-004.pdf)) approximates the intractable expectation using short MCMC chains:

**Algorithm**:

1. **Positive phase**: Sample data $x^+ \sim p_{\text{data}}$, compute $\nabla_\theta E_\theta(x^+)$.
2. **Negative phase**: Initialise $x^- = x^+$ (or from a persistent buffer), run $k$ MCMC steps to obtain a model sample $x^-$, compute $\nabla_\theta E_\theta(x^-)$.
3. **Gradient of the negative log-likelihood**:

    $$
    \nabla_\theta \mathcal{L}_{\text{CD}} \;\approx\; \nabla_\theta E_\theta(x^+) \;-\; \nabla_\theta E_\theta(x^-).
    $$

    Equivalently, the SGD parameter update is $\theta \leftarrow \theta - \alpha\, \nabla_\theta \mathcal{L}_{\text{CD}}$, which **lowers** the energy on data and **raises** it on model samples.

```mermaid
graph TD
    Data["Data x⁺<br/>(real sample)"] --> PosGrad["Update direction from data<br/>-∇E(x⁺)"]
    Data --> Init["Initialize<br/>x⁻ = x⁺"]
    Init --> MCMC["k MCMC Steps<br/>(typically k=1-60)"]
    MCMC --> Neg["Model Sample<br/>x⁻"]
    Neg --> NegGrad["Update direction from samples<br/>+∇E(x⁻)"]
    PosGrad --> Update["Parameter Update"]
    NegGrad --> Update

    style Data fill:#c8e6c9
    style Neg fill:#ffccbc
    style Update fill:#e1f5ff
```

**Why it works:**

- The data term pushes the energy down at data points.
- The sample term pushes the energy up at model samples.
- Short chains replace the expectation under the model, at the price of a biased gradient.
- Persistent chains (PCD) continue from earlier samples, so they run for more steps in total.

!!!warning "CD-k Limitations"
    A truncated chain does not reach the model distribution, so the gradient is biased and the trained model "may not capture the data distribution faithfully" ([Song & Kingma, 2021](https://arxiv.org/abs/2101.03288)). Persistent Contrastive Divergence (PCD) reduces the bias by continuing its chains across training iterations.

### Persistent Contrastive Divergence (PCD)

**PCD** ([Tieleman, 2008 — ICML](https://www.cs.toronto.edu/~tijmen/pcd/pcd.pdf)) maintains a persistent sample buffer across training iterations:

**Algorithm**:

1. **Initialize buffer**: $\mathcal{B} = \{x_1, x_2, \ldots, x_M\}$ with random samples
2. **Each training iteration**:
    - Sample data batch $\{x^+_i\}$
    - Sample buffer batch $\{x^-_j\} \sim \mathcal{B}$
    - Run $k$ MCMC steps from each $x^-_j$ to get updated $\tilde{x}^-_j$
    - Update buffer: $\mathcal{B} \leftarrow \mathcal{B} \cup \{\tilde{x}^-_j\}$
    - Compute gradient: $\nabla_\theta \mathcal{L} \approx \frac{1}{N}\sum_i \nabla_\theta E_\theta(x^+_i) - \frac{1}{N}\sum_j \nabla_\theta E_\theta(\tilde{x}^-_j)$
    - Update parameters by gradient descent, with $\tilde{x}^-_j$ held constant

```python
def persistent_contrastive_divergence(
    energy_fn, real_samples, sample_buffer, rng_key,
    n_mcmc_steps=60, step_size=0.01, noise_scale=0.005
):
    """Persistent Contrastive Divergence training step."""
    batch_size = real_samples.shape[0]
    sample_shape = real_samples.shape[1:]

    # Independent keys for the buffer draw and the chain's noise
    buffer_key, chain_key = jax.random.split(rng_key)

    # Sample initial points from buffer
    init_samples = sample_buffer.sample_initial(batch_size, sample_shape, key=buffer_key)

    # Run MCMC chain
    final_samples = langevin_dynamics(
        energy_fn, init_samples, n_mcmc_steps, step_size, noise_scale, chain_key
    )

    # Update buffer with new samples
    sample_buffer.update_buffer(final_samples)

    return init_samples, final_samples
```

**Advantages over CD**:

- Chains continue across iterations, so a sample has behind it the steps of many iterations.
- When the model changes slowly between updates, the samples stay closer to the model distribution than those of a chain restarted each time.

### Langevin Dynamics: MCMC Sampling

**Langevin dynamics** ([Welling & Teh, 2011 — ICML](https://www.stats.ox.ac.uk/~teh/research/compstats/WelTeh2011a.pdf)) provides the MCMC sampler for EBMs. Its discretisation uses one number $\epsilon$ for the gradient step and the noise,

$$
x_{t+1} = x_t - \frac{\epsilon}{2} \nabla_x E_\theta(x_t) + \sqrt{\epsilon} \, \xi_t, \qquad \xi_t \sim \mathcal{N}(0, I),
$$

and its samples follow $p_\theta$ when $\epsilon \to 0$ and the number of steps goes to infinity, under regularity conditions. Most deep-EBM training code uses a **decoupled** step instead, with the gradient step size $\eta$ and the noise scale $\sigma$ chosen separately:

$$
x_{t+1} = x_t - \eta\, \nabla_x E_\theta(x_t) + \sigma\, \xi_t.
$$

For small steps this samples from a distribution at another temperature,

$$
p_T(x) \propto e^{-E_\theta(x) / T}, \qquad T = \frac{\sigma^2}{2\eta},
$$

so the choice $\eta = \sigma^2 / 2$ gives $T = 1$ and the model's own distribution. [Du & Mordatch (2019)](https://arxiv.org/abs/1903.08689) use $\sigma = 0.005$ with step sizes of 10 to 100, far above the $1.25 \times 10^{-5}$ that $T = 1$ asks for. [Grathwohl et al. (2020)](https://arxiv.org/abs/1912.03263) describe the result as "a biased sampler which allows for faster training". Training code also limits the size of the gradient and clips the sample to the data range, for example $[-1, 1]$ for images. Both change the distribution that the chain samples.

**Two components:**

1. **Gradient descent** $-\eta \nabla_x E_\theta(x_t)$ moves toward lower energy.
2. **Brownian motion** $\sigma \xi_t$ explores the space and prevents the chain from collapsing onto a single mode.

```python
def langevin_dynamics(
    energy_fn, init_samples, n_steps, step_size, noise_scale, rng_key
):
    """Sample from EBM using Langevin dynamics."""
    x = init_samples

    for step in range(n_steps):
        # Compute energy gradient
        energy_grad = jax.grad(lambda x: jnp.sum(energy_fn(x)))(x)

        # Gradient descent step: -eta * grad E, with eta = step_size
        x = x - step_size * energy_grad

        # Add noise: sigma * xi, with sigma = noise_scale
        rng_key, noise_key = jax.random.split(rng_key)
        noise = jax.random.normal(noise_key, x.shape) * noise_scale
        x = x + noise

        # Clip to valid range
        x = jnp.clip(x, -1.0, 1.0)

    return x


# One PCD step on 2-D data, with artifex's persistent buffer
real_samples = jax.random.uniform(jax.random.key(0), (8, 2), minval=-1.0, maxval=1.0)
sample_buffer = ebm.SampleBuffer(capacity=64, reinit_prob=0.05)
init_samples, final_samples = persistent_contrastive_divergence(
    energy_fn, real_samples, sample_buffer, jax.random.key(1), n_mcmc_steps=10
)
```

The defaults here, $\eta = 0.01$ and $\sigma = 0.005$, are artifex's and give $T = 1.25 \times 10^{-3}$ for small gradients. artifex's `langevin_dynamics` also limits each entry of the gradient to `grad_clip=0.03`, so one step moves an entry by at most $3 \times 10^{-4}$, against noise of $5 \times 10^{-3}$. Where gradients exceed the limit, such a chain is close to a random walk. To sample the model's distribution, set `step_size` to `noise_scale ** 2 / 2` and `grad_clip` above the gradients of the energy. The [user guide](../models/ebm-guide.md#choosing-the-sampler-settings) shows the difference on a small problem.

### Score Matching: Avoiding Sampling

**Score Matching** ([Hyvärinen, 2005 — JMLR](https://jmlr.org/papers/v6/hyvarinen05a.html)) bypasses MCMC sampling by matching the **score function** (gradient of log-density):

$$
\psi_\theta(x) = \nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x)
$$

**Objective** - Minimize the Fisher divergence:

$$
\mathcal{L}_{\text{SM}} = \frac{1}{2} \mathbb{E}_{p_{\text{data}}}[\|\nabla_x E_\theta(x) + \nabla_x \log p_{\text{data}}(x)\|^2]
$$

Since $\nabla_x \log p_{\text{data}}(x)$ is unknown, Hyvärinen showed that, up to a constant that does not depend on $\theta$, this equals:

$$
\mathcal{L}_{\text{SM}} = \mathbb{E}_{p_{\text{data}}}[-\text{tr}(\nabla_x^2 E_\theta(x)) + \frac{1}{2}\|\nabla_x E_\theta(x)\|^2]
$$

**Advantages**:

- **No sampling required** during training
- **No partition function** computation needed
- **No Markov chain** to tune or to keep in a buffer

**Disadvantages**:

- **Second derivatives** $\nabla_x^2 E_\theta(x)$ in the Hyvärinen objective are expensive: the trace in $D$ dimensions takes $D$ times more backward passes than the gradient ([Song et al., 2019](https://arxiv.org/abs/1905.07088)). Sliced score matching projects it onto random directions, and denoising score matching needs no second derivative.
- **Generation still requires MCMC** at test time (or a learned sampler).
- Denoising score matching learns the score of the **noisy** data. Score-based diffusion models use it at many noise levels ([Song & Ermon, 2019 — NCSN](https://arxiv.org/abs/1907.05600); [Song et al., 2021 — score-SDE](https://arxiv.org/abs/2011.13456)).

**Denoising Score Matching** ([Vincent, 2011 — Neural Computation](https://www.iro.umontreal.ca/~vincentp/Publications/smdae_techreport.pdf)): A practical variant adds noise to data:

$$
\mathcal{L}_{\text{DSM}} = \mathbb{E}_{p_{\text{data}}(x)} \mathbb{E}_{p(\tilde{x}|x)}[\|\nabla_{\tilde{x}} E_\theta(\tilde{x}) + \frac{x - \tilde{x}}{\sigma^2}\|^2]
$$

where $\tilde{x} = x + \sigma \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$.

### Noise Contrastive Estimation (NCE)

**NCE** ([Gutmann & Hyvärinen, 2010 — AISTATS](http://proceedings.mlr.press/v9/gutmann10a.html)) frames training as **binary classification**:

**Setup**: Given data samples $\{x_i\}$ and noise samples $\{\tilde{x}_j\}$ from distribution $p_n$, train a classifier to distinguish them.

**Decision rule**: sample $x$ comes from data if $\frac{p_\theta(x)}{p_n(x)} > 1$. Substituting $\log p_\theta(x) = -E_\theta(x) - c$ where $c = \log Z_\theta$ is treated as a **learnable scalar** (so NCE estimates $\log Z_\theta$ as one extra parameter):

$$
h_\theta(x) = \sigma(-E_\theta(x) - c - \log p_n(x)).
$$

**NCE objective**:

$$
\mathcal{L}_{\text{NCE}} = -\mathbb{E}_{x \sim p_{\text{data}}}[\log h_\theta(x)] - \mathbb{E}_{\tilde{x} \sim p_n}[\log(1 - h_\theta(\tilde{x}))]
$$

**Advantages**:

- **No partition function** in gradient
- **Simple implementation** like standard classification
- **Free choice of the noise distribution** $p_n$, as long as it can be sampled and its density is known

**When to use**:

- When a noise distribution close to the data is available, such as a trained normalizing flow or autoregressive model
- When the normalizing constant itself is wanted

A simple noise distribution fails in high dimensions, because the classifier separates it from the data without learning the density. [Rhodes, Xu & Gutmann (2020)](https://arxiv.org/abs/2006.12204) see this once the KL divergence between the two exceeds about 20 nats, and bridge larger gaps with a chain of intermediate distributions.

---

## Joint Energy-Based Models (JEM)

**Joint Energy-Based Models** ([Grathwohl, Wang, Jacobsen, Duvenaud, Norouzi & Swersky, 2020 — ICLR](https://arxiv.org/abs/1912.03263)) unify generative and discriminative modeling in a single framework.

### The Key Insight

A standard classifier $p(y|x)$ can be reinterpreted as an energy model:

$$
p_\theta(y|x) = \frac{e^{f_\theta[x](y)}}{\sum_{y'} e^{f_\theta[x](y')}}
$$

where $f_\theta(x) \in \mathbb{R}^C$ are logits.

**Define energy as**:

$$
E_\theta(x, y) = -f_\theta[x](y)
$$

Then the **joint distribution** becomes:

$$
p_\theta(x, y) = \frac{e^{f_\theta[x](y)}}{Z_\theta}, \quad Z_\theta = \sum_{y'} \int e^{f_\theta[x'](y')} dx'
$$

And the **marginal** data distribution:

$$
p_\theta(x) = \frac{\sum_y e^{f_\theta[x](y)}}{Z_\theta}
$$

```mermaid
graph TD
    X["Input x"] --> F["Classifier f_θ(x)<br/>(C logits)"]
    F --> Cond["Conditional p(y|x)<br/>(softmax)"]
    F --> LogSumExp["log-sum-exp"]
    LogSumExp --> Energy["E_θ(x) = -logsumexp(f_θ(x))"]
    Energy --> Joint["Joint p(x,y)<br/>∝ exp(f_θ(x)[y])"]
    Joint --> Marg["Marginal p(x)<br/>∝ exp(-E_θ(x))"]

    style F fill:#fff3cd
    style Cond fill:#e1f5ff
    style Marg fill:#c8e6c9
```

### Training JEM

**Hybrid objective** combining classification and generation:

$$
\mathcal{L}_{\text{JEM}} = \underbrace{\mathcal{L}_{\text{class}}(f_\theta)}_{\text{discriminative}} + \lambda \underbrace{\mathcal{L}_{\text{gen}}(p_\theta)}_{\text{generative}}
$$

where:

- $\mathcal{L}_{\text{class}} = -\mathbb{E}_{(x, y) \sim p_{\text{data}}}[\log p_\theta(y|x)]$ (cross-entropy)
- $\mathcal{L}_{\text{gen}} = -\mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)]$ (MLE via SGLD)

**Training algorithm**:

1. Sample batch $\{(x_i, y_i)\}$ from labeled data
2. **Classification update**: Compute cross-entropy loss, backprop
3. **Generative update**:
   - Generate samples via SGLD
   - Compute CD gradient
   - Update parameters
4. Alternate or combine both losses

**Results of the JEM paper**:

<div class="grid cards" markdown>

- :material-brain:{ .lg .middle } **Classification**

    ---

    92.9 % accuracy on CIFAR-10, 96.7 % on SVHN and 72.2 % on CIFAR-100

- :material-image-multiple:{ .lg .middle } **Generation**

    ---

    Inception score 8.76 and FID 38.4 on CIFAR-10

- :material-shield-alert:{ .lg .middle } **Out-of-Distribution Detection**

    ---

    For CIFAR-10 against SVHN, AUROC 0.67 with $\log p(x)$ as the score, 0.83 with the size of its input gradient, and 0.89 with $\max_y p(y|x)$. The baseline classifier reaches 0.93 with the last one.

- :material-shield-check:{ .lg .middle } **Adversarial Robustness**

    ---

    More robust to adversarial examples than the same classifier trained without the generative term

- :material-label-variant:{ .lg .middle } **Calibration**

    ---

    Confidence closer to the accuracy than the baseline classifier on CIFAR-100

- :material-chart-scatter-plot:{ .lg .middle } **Hybrid Discriminative-Generative**

    ---

    The generative term needs no labels, so unlabeled data can be added to it

</div>

**Challenges**:

- **Training instability**: The sampler can fail during training, and the energies then diverge
- **Computational cost**: Requires MCMC sampling during training
- **Hyperparameter sensitivity**: Step size, noise scale, buffer size critical

[Sustek et al. (2023)](https://arxiv.org/abs/2303.04187) make the training more stable, see [Foundational Refinements](#foundational-refinements-20212023). artifex has no JEM class: write the loss above with a classifier whose energy is minus the `logsumexp` of its logits.

---

## Architecture Design

### Energy Function Design Principles

**Key considerations** when designing energy functions:

1. **Scalar output**: $E_\theta: \mathcal{X} \to \mathbb{R}$ must map inputs to single energy value
2. **Sufficient capacity**: Deep networks capture complex dependencies
3. **Residual connections**: Enable deep architectures (10+ layers)
4. **Normalization layers**: BatchNorm makes the energy of one sample depend on the rest of the batch. Reports on the other kinds differ: [Du & Mordatch (2019)](https://arxiv.org/abs/1903.08689) found that group and layer normalization hurt sampling and used spectral normalization, and [Nijkamp et al. (2020)](https://arxiv.org/abs/1903.12370) needed none
5. **Stable optimization**: Regularization, gradient clipping, and conservative step sizes keep training tractable

### MLP Energy Function (Tabular Data)

```python
# artifex's MLP energy: Linear -> activation -> Dropout per hidden layer, then a scalar output
tabular_energy_fn = ebm.MLPEnergyFunction(
    [64, 64], input_dim=8, activation=nnx.gelu, dropout_rate=0.1, rngs=nnx.Rngs(0)
)
x = jax.random.normal(jax.random.key(0), (16, 8))

# Training mode: dropout is active and takes its keys at call time
tabular_energy_fn.train()
train_energies = tabular_energy_fn(x, rngs=nnx.Rngs(dropout=1))

# Evaluation (and MCMC sampling): dropout is off, no keys needed
tabular_energy_fn.eval()
eval_energies = tabular_energy_fn(x)
```

**Use cases**: Tabular data, low-to-moderate dimensional problems (< 1000 dimensions)

### CNN Energy Function (Images)

```python
# artifex's image energy: a stack of EnergyBlocks (Conv -> GroupNorm -> SiLU, stride 2 except
# the last), global average pooling, then an MLP head down to one scalar per image
image_energy_fn = ebm.DeepCNNEnergyFunction(
    [16, 32], input_channels=3, use_residual=False, rngs=nnx.Rngs(params=0)
)
images = jax.random.uniform(jax.random.key(0), (4, 8, 8, 3), minval=-1.0, maxval=1.0)
image_energies = image_energy_fn(images)  # [4]
```

**Use cases**: Image data (MNIST, CIFAR-10, CelebA), spatial data

### Deep Energy Functions with Residual Blocks

Residual connections make deeper networks trainable:

```python
# Every block adds its input to its output, through a 1x1 convolution where the
# resolution or the number of channels changes
deep_energy_fn = ebm.DeepCNNEnergyFunction(
    [16, 32, 32, 32], input_channels=3, use_residual=True, rngs=nnx.Rngs(params=0)
)
deep_energies = deep_energy_fn(images)  # [4]
```

---

## Training Dynamics and Best Practices

### Sample Buffer Management

A persistent sample buffer keeps the end points of earlier chains:

**Buffer initialization**:

- Random noise (Gaussian or uniform)
- Real data with added noise
- Pre-trained model samples

**Buffer operations**:

```python
# artifex's SampleBuffer keeps the most recent `capacity` chain end-points
buffer = ebm.SampleBuffer(capacity=8192, reinit_prob=0.05)
sample_shape = (2,)
init_key, chain_key, next_key = jax.random.split(jax.random.key(0), 3)

# Empty buffer: every chain starts from uniform noise in [-1, 1]
init_samples = buffer.sample_initial(16, sample_shape, key=init_key)

# Run the chains, then store their end-points for the next iteration
final_samples = langevin_dynamics(energy_fn, init_samples, 10, 0.01, 0.005, chain_key)
buffer.update_buffer(final_samples)

# Later draws restart each chain from a stored sample, except a fraction
# reinit_prob (on average) that restarts from fresh noise
init_samples = buffer.sample_initial(16, sample_shape, key=next_key)
```

**Reinitialization probability**: $p_{\text{reinit}} = 0.05$ starts 5 % of the chains from noise, as [Du & Mordatch (2019)](https://arxiv.org/abs/1903.08689) do, so that new regions are visited.

### Hyperparameter Guidelines

**MCMC sampling.** Published settings differ by orders of magnitude, because the energy has no fixed scale and the gradient limit sets the move that a step can make:

| Source | Steps | Step size $\eta$ | Noise $\sigma$ | Gradient limit | Buffer, restarts |
|--------|-------|------------------|----------------|----------------|------------------|
| [Du & Mordatch (2019)](https://arxiv.org/abs/1903.08689) | 60 | 10–100 | 0.005 | 0.01 | 10,000, 5 % |
| [JEM (2020)](https://arxiv.org/abs/1912.03263) | 40 in the released command | 1 | 0.01 | not stated | 10,000, 5 % |
| [Improved CD (2021)](https://arxiv.org/abs/2012.01316) | 40 | 500 | 0.001 | not stated | 10,000 |
| [UvA tutorial 8](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial8/Deep_Energy_Models.html) | 60 | 10 | 0.005 | 0.03 | 8,192, 5 % |
| artifex defaults | 60 | 0.01 | 0.005 | 0.03 | 8,192, 5 % |

With a gradient limit $g$, one step moves an entry by at most $\eta g$: 0.3 in the tutorial and $3 \times 10^{-4}$ with artifex's defaults. Compare this number with $\sigma$ before a training run.

**Training.** The learning rate, the batch size and the regularization weight $\alpha$ depend on the problem. $\alpha$ is the weight of $\mathbb{E}[E(x)^2]$. It keeps the energies bounded, since the contrastive loss does not change when a constant is added to all of them. The UvA tutorial uses 0.1, artifex defaults to 0.01.

**Data preprocessing**:

- **Scale** the data to the range that the sampler clips to, $[-1, 1]$ by default
- **Add noise** to real data during training, at the noise scale of the sampler

### Common Training Issues

<div class="grid cards" markdown>

- :material-alert-circle: **Mode Collapse**

    ---

    **Symptom**: Generated samples lack diversity, all similar

    **Try**: Longer chains, a larger buffer, more restarts from noise

- :material-alert-circle: **Energy Explosion**

    ---

    **Symptom**: Energy values grow unbounded, NaN losses

    **Try**: First check that the chains reach low energies. When they do not, the loss can fall without bound. Then a larger $\alpha$, a smaller learning rate or spectral normalization

- :material-alert-circle: **Poor Sample Quality**

    ---

    **Symptom**: Samples look like noise or blurry averages

    **Try**: Compare the move of a step, $\eta$ times the gradient, with the noise $\sigma$. Then more steps

- :material-alert-circle: **Training Instability**

    ---

    **Symptom**: Oscillating losses, sudden divergence

    **Try**: A persistent buffer, a lower learning rate, clipping of the parameter gradients

</div>

### Monitoring and Diagnostics

**Essential metrics**:

1. **Energy values**: Monitor $\mathbb{E}[E(x_{\text{data}})]$ and $\mathbb{E}[E(x_{\text{gen}})]$
   - Their difference should **oscillate around zero**. Once the model matches the data and the chains sample the model, the two averages agree.
   - A difference that stays large means that the chains do not sample the model or that learning has not converged ([Nijkamp et al., 2020](https://arxiv.org/abs/1903.12370)). It is not a sign of a good model.

2. **MCMC diagnostics**:
   - **Energy trajectory**: Plot the energy over the steps of a chain. It should fall and then level off.
   - **Move against noise**: Compare the size of $\eta \nabla_x E$ with $\sigma$.
   - Langevin dynamics as written above accepts every move, so it has no acceptance rate. Only a Metropolis-adjusted sampler has one.

3. **Sample quality**: Visual inspection, FID/IS scores

4. **Gradient norms**: Should be stable, not exploding

```python
def training_step_with_diagnostics(
    model, optimizer, batch, buffer, rng_key, *, alpha=0.01, n_mcmc_steps=10
):
    real_data = batch['x']
    buffer_key, chain_key = jax.random.split(rng_key)

    # Generate samples: short Langevin chains started from the persistent buffer
    init_samples = buffer.sample_initial(real_data.shape[0], real_data.shape[1:], key=buffer_key)
    fake_data = langevin_dynamics(
        model.energy, init_samples, n_mcmc_steps, 0.01, 0.005, chain_key
    )
    buffer.update_buffer(fake_data)

    def loss_fn(model):
        real_energies = model.energy(real_data)
        real_energy = real_energies.mean()
        fake_energy = model.energy(fake_data).mean()
        # Contrastive loss plus alpha * E[E(x)^2], which keeps energies bounded
        loss = real_energy - fake_energy + alpha * jnp.mean(real_energies**2)
        return loss, (real_energy, fake_energy)

    (loss, (real_energy, fake_energy)), grads = nnx.value_and_grad(
        loss_fn, has_aux=True
    )(model)
    optimizer.update(model, grads)

    # Diagnostics to log or plot
    diagnostics = {
        "loss": loss,
        "real_energy": real_energy,
        "fake_energy": fake_energy,
        "energy_gap": fake_energy - real_energy,  # should oscillate around zero
        "grad_norm": optax.global_norm(grads),  # should stay bounded
    }
    return diagnostics


model = ebm.create_simple_ebm(
    input_dim=2, hidden_dims=(32, 32), rngs=nnx.Rngs(params=0)
)
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
batch = {"x": jax.random.uniform(jax.random.key(0), (16, 2), minval=-1.0, maxval=1.0)}
diagnostics = training_step_with_diagnostics(
    model, optimizer, batch, ebm.SampleBuffer(capacity=256), jax.random.key(1)
)
```

---

## Comparing EBMs with Other Generative Models

### EBMs vs GANs: Stable Training vs Sharp Samples

| Aspect | Energy-Based Models | GANs |
|--------|---------------------|------|
| **Training** | Contrastive divergence depends on a sampler that keeps up with the model; DRL and Energy Matching avoid long chains | Adversarial; commonly regularised with spectral normalization or R1 |
| **Sample quality** | Explicit energy: FID 3.34 on CIFAR-10 ([Energy Matching](https://arxiv.org/abs/2504.10612)). Implicit energy: FID 1.90 on class-conditional ImageNet 256² ([EqM](https://arxiv.org/abs/2510.02300)) | Strong; modern R3GAN / GigaGAN remain competitive |
| **Sampling speed** | Classical: tens to hundreds of MCMC steps. EqM: 250 steps for the FID above | 1 forward pass |
| **Mode coverage** | The likelihood penalises missing modes, but short chains may not visit them all | Prone to mode collapse |
| **Likelihood** | Unnormalised; exact only in small / special structures, otherwise estimated or bounded because $Z$ is intractable | None (implicit) |
| **Architecture** | Any neural network producing a scalar | Generator-discriminator pair |
| **Strong use cases** | Density estimation, OOD detection, scientific applications, hybrid generative-discriminative tasks | Real-time image synthesis, latent editing |

**When to use EBMs over GANs**:

- A score for a given input is needed, such as an unnormalised log-density or a density ratio
- Several energies are to be added, which multiplies their densities

### EBMs vs VAEs: Flexibility vs Efficiency

| Aspect | Energy-Based Models | VAEs |
|--------|---------------------|------|
| **Architecture** | Unrestricted (any scalar-output network) | Encoder-decoder with bottleneck |
| **Likelihood** | Unnormalised; exact only in small / special structures, otherwise estimated or bounded because $Z$ is intractable | Tractable lower bound (ELBO) |
| **Sample quality** | See the table above | Blurry under L2 / Gaussian decoder; sharp once paired with adversarial / VQ losses (the SD-VAE recipe) |
| **Sampling speed** | Many steps of MCMC or gradient descent | Single forward pass |
| **Training** | CD / PCD / DRL / Energy Matching | Stable (reparameterisation trick) |
| **Latent space** | No explicit latent (the energy *is* the model) | Structured, interpretable, supports interpolation |
| **Role in modern stacks** | Scoring, OOD detection, joint discriminative-generative | The *codec* feeding diffusion / flow priors |

**When to use EBMs over VAEs**:

- No need for learned latent representations
- Flexible unnormalised density more important than speed
- Want architectural flexibility
- Avoid reconstruction-based blur

### EBMs vs Diffusion Models: Principled Energy vs Iterative Denoising

| Aspect | Energy-Based Models | Diffusion Models |
|--------|---------------------|------------------|
| **Conceptual framework** | Stationary energy landscape; samples are fixed points | Time-dependent score field; samples are end of a denoising trajectory |
| **Training** | CD/PCD: a Markov chain per update. Energy Matching: a flow-matching loss, then a contrastive phase. EqM: a regression loss | A regression loss (denoising) |
| **Sampling** | Classical: tens to hundreds of MCMC steps. EqM: gradient descent, 250 steps for its best FID | 20–1000 steps un-distilled; 1–4 steps distilled |
| **Sample quality** | EqM: FID 1.90 on class-conditional ImageNet 256², better than the diffusion and flow baselines of its paper | Used across image, video and 3D generation |
| **Likelihood** | Unnormalised; $Z$ is usually intractable | ELBO / probability-flow ODE estimates |
| **Architecture** | Any scalar-output network | DiT / U-Net / MMDiT (flexible but conventionally chosen) |
| **Recent work** | Energy Matching (NeurIPS 2025), EqM (2025), EDLM (ICLR 2025), ARM↔EBM bijection (2025) | Flow-matching transformers (SD3, FLUX.1) |

!!! note "Three formal connections"
    1. **Score-based diffusion as time-indexed EBMs**: when $s_\theta(x, t)$ is a true score field, it can be written as $s_\theta(x, t) = -\nabla_x E_\theta(x, t)$ for an energy defined up to an additive constant — the score-SDE perspective ([Song et al., 2021](https://arxiv.org/abs/2011.13456)). An unconstrained vector field is not automatically conservative.
    2. **Diffusion Recovery Likelihood** ([Gao et al., 2021](https://arxiv.org/abs/2012.08125)) explicitly parameterises a *sequence* of EBMs at progressively noisier scales, recovering each from the next.
    3. **Energy Matching / Equilibrium Matching** drop the time. They train a *time-invariant* energy, or for EqM a field read as its gradient, that behaves like a denoising / flow-matching velocity field. The two paradigms share mathematical structure without becoming identical in likelihood, sampler, or modelling constraints.

---

## Recent Advances (2024–2026): Energy-Flow Methods and Implicit EBMs

Work up to 2023 made the Markov chains of training shorter or better (Improved CD, PCD variants, Diffusion Recovery Likelihood). Several methods since then borrow the **regression objectives** of flow matching and need no chain for most of the training. For a survey see [*Hitchhiker's Guide on the Relation of EBMs with Other Generative Models*](https://arxiv.org/abs/2406.13661) (Carbone, TMLR 2025), and for a reading list [Awesome-EBM](https://github.com/yataobian/awesome-ebm).

### Foundational Refinements (2021–2023)

Earlier work that the newer methods build on:

- **Improved CD** ([Du, Li, Tenenbaum & Mordatch, 2021 — ICML](https://arxiv.org/abs/2012.01316)) — adds a KL-divergence term that contrastive divergence leaves out, plus data augmentation and multi-scale processing. Inception score 7.85 and FID 25.1 on CIFAR-10.
- **Diffusion Recovery Likelihood (DRL)** ([Gao, Song, Poole, Wu & Kingma, 2021 — ICLR](https://arxiv.org/abs/2012.08125)) — trains a *sequence* of EBMs at progressively noisier scales, each one a conditional that recovers the previous scale and is easier to sample than the marginal. Inception score 8.30 and FID 9.58 on CIFAR-10.
- **Cooperative Diffusion Recovery Likelihood (CDRL)** ([Zhu et al., 2024 — ICLR](https://arxiv.org/abs/2309.05153)) — pairs each scale's EBM with an initialiser model that proposes its samples. FID 4.31 on CIFAR-10, 3.68 with a larger model, and 9.35 on ImageNet 32×32.
- **Persistently Trained Diffusion-Assisted EBMs** ([Zhang, Tan & Ou, 2023](https://arxiv.org/abs/2304.10707)) — trains one EBM over the noise levels of a diffusion with persistent chains, aiming at stable long chains, generation after training and out-of-distribution detection.
- **Stabilized training of JEMs** ([Sustek et al., 2023](https://arxiv.org/abs/2303.04187)) — adds the data sample to the estimate of the normalizer, a mutual-information term and adaptive sampler settings. Tested for accuracy and calibration on CIFAR-10, CIFAR-100 and speech data.

### Energy Matching: Unifying Flows and EBMs

**Energy Matching** ([Balcerak et al., 2025 — NeurIPS](https://arxiv.org/abs/2504.10612)) joins flow matching and energy-based models:

- Far from the data manifold, samples follow **irrotational, optimal-transport** paths from noise to data — like flow matching.
- Near the data manifold, an **entropic energy** term takes over and guides the system into a Boltzmann equilibrium — like a classical EBM.
- A *single scalar potential* parameterises both regimes; **no time conditioning, no auxiliary generators, no second network**.

The paper reports FID 3.34 on CIFAR-10 with 325 steps and 6.64 on ImageNet 32×32, better than earlier EBMs. The framework also supports interaction energies between samples, for diverse sets of samples.

### Equilibrium Matching: Implicit Energy via Gradient Descent

**Equilibrium Matching (EqM)** ([Wang & Du, 2025](https://arxiv.org/abs/2510.02300)) drops the time-conditional dynamics of diffusion and flow matching:

- It learns a **time-invariant field**, read as the gradient of an implicit energy, that vanishes on the data. The network returns the field directly, so it is a true gradient only approximately. The paper also studies variants with an explicit energy.
- Samples come from **gradient descent** on this landscape, with a free choice of step size and optimizer. The best results use 250 steps of gradient descent with Nesterov momentum. Stopping each sample once its gradient is small saves up to 60 % of the evaluations.
- It reaches **FID 1.90 on class-conditional ImageNet 256×256**, better than the diffusion and flow baselines of the paper.

The paper also uses the field to denoise partly noised images, to detect out-of-distribution inputs and to compose models.

### Energy-Based Diffusion Language Models (EDLM)

**EDLM** ([Xu et al., 2025 — ICLR](https://arxiv.org/abs/2410.21357)) adds a **full-sequence energy** to each step of a discrete diffusion model:

- The standard denoiser predicts the tokens independently, $p(x_0 \mid x_t) \approx \prod_i p(x_0^{(i)} \mid x_t)$, which ignores how they depend on each other.
- EDLM multiplies this prediction by $e^{-E_\theta(x_0, x_t)}$, with an energy of the whole sequence. The energy comes from a pretrained autoregressive model or from fine-tuning with noise contrastive estimation. Sampling draws candidates from the denoiser and reweights them by importance.
- On OpenWebText its best variant has perplexity 17.58, against 17.56 for the autoregressive baseline and 23.83 for the diffusion baseline.

See the [Diffusion explainer](diffusion-explained.md#diffusion-language-models-20242026) for other diffusion language models.

### ARMs are Secretly EBMs (2025)

**Autoregressive Language Models are Secretly Energy-Based Models** ([Blondel et al., 2025](https://arxiv.org/abs/2512.15605)) establishes an explicit *bijection* between autoregressive models and EBMs in function space:

- The mapping corresponds to a special case of the **soft Bellman equation** in maximum-entropy reinforcement learning.
- Through it, next-token prediction can be read as planning ahead over the whole sequence.

[Tan & Hong (2025)](https://arxiv.org/abs/2512.18730) use an energy-based view to analyse language models tuned with reinforcement learning.

### Maximum-Entropy IRL for Diffusion Models

[Yoon et al. (2024 — NeurIPS)](https://arxiv.org/abs/2407.00626) improve a diffusion model by **maximum-entropy inverse reinforcement learning**, with an EBM as the reward:

- The EBM estimates the log-density of the data and gives the diffusion model its reward, which helps most when sampling uses few steps.
- The diffusion model in turn supplies the samples, so the EBM trains without MCMC.

---

## Evaluation Metrics

EBMs are evaluated on **density-estimation**, **sample-quality**, **out-of-distribution-detection**, and **representation-quality** axes:

### Density-Estimation Metrics

The partition function $Z_\theta$ makes *exact* likelihood intractable, so EBMs use *bounds and ratios*:

- **Annealed Importance Sampling (AIS)** — estimates $\log Z_\theta$. The estimate is a stochastic *lower* bound on $\log Z_\theta$, so it tends to make the likelihood look too good.
- **Reverse AIS** (RAISE, [Burda, Grosse & Salakhutdinov, 2015](https://arxiv.org/abs/1412.8566)) — runs the chain from the model's side and tends to underestimate the likelihood. The two together bracket it in practice.
- **NCE estimate** — when training with NCE, the learned $c = \log Z_\theta$ is itself an estimate.

The difference of the mean energies of data and samples is a check on training, not a measure of fit. See [Monitoring and Diagnostics](#monitoring-and-diagnostics).

### Sample-Quality Metrics

EBM sampling is unconditional by default; the standard image-generation metrics apply:

- **FID** ([Heusel et al., 2017](https://arxiv.org/abs/1706.08500)), **Inception Score**, **CMMD** ([Jayasumana et al., 2024](https://arxiv.org/abs/2401.09603)).
- Figures for recent methods are in [Recent Advances](#recent-advances-20242026-energy-flow-methods-and-implicit-ebms). On CIFAR-10, CDRL's FID of 3.68 is close to DDPM's 3.17 and behind NCSN++'s 2.20.
- For language, EDLM reports **perplexity**.

### Out-of-Distribution Detection

The energy gives every input a score, which can be used to detect inputs unlike the data:

- **AUROC, AUPR** on standard CIFAR-10 vs SVHN / Textures / LSUN benchmarks. The density alone is a weak score here: JEM's $\log p(x)$ reaches AUROC 0.67 on CIFAR-10 against SVHN.
- **Likelihood-ratio scores** ([Ren et al., 2019](https://arxiv.org/abs/1906.02845)) — divide the likelihood by that of a "background" model trained on perturbed data. Plain likelihoods can be higher on OOD data than on the training data ([Nalisnick et al., 2019](https://arxiv.org/abs/1810.09136)).

### Representation Quality (JEM, conditional EBMs)

- **Linear probing** on the features below the classifier head.
- **Adversarial robustness** under PGD / AutoAttack — the JEM paper reports higher robustness than the same classifier trained without the generative term.
- **Calibration** (ECE — Expected Calibration Error) — the JEM paper reports better calibration than the baseline classifier on CIFAR-100.

---

## Production Considerations

### Inference Cost

A step of Langevin dynamics needs the gradient of the energy with respect to the input, so it costs a forward and a backward pass. A method whose network returns the field itself needs one forward pass per step. The papers above report these step counts:

| Method | Steps | Setting |
| --- | --- | --- |
| Langevin dynamics from a buffer | 40–60 | Training chains, see [Hyperparameter Guidelines](#hyperparameter-guidelines) |
| Diffusion Recovery Likelihood | 6 noise levels × 30 | CIFAR-10 |
| Energy Matching | 325 | CIFAR-10, FID 3.34 |
| Equilibrium Matching | 250 | ImageNet 256², FID 1.90 |

The chains of one batch run in parallel. Write the steps as a compiled loop such as `jax.lax.scan`, so that they add no Python overhead.

### Common Pitfalls in Production

- **Long chains that leave the data** — a model trained with short chains can give good samples at the trained chain length and poor ones after many more steps, because its own distribution differs from the data ([Nijkamp et al., 2020](https://arxiv.org/abs/1903.12370)). Sample with the chain length used in training, or train until long chains stay on the data.
- **Energies that diverge during fine-tuning** — check the chains first, then the weight $\alpha$ of the $\mathbb{E}[E^2]$ term.
- **OOD detection drift** — the AUROC on a held-out OOD set should be tracked as a *training metric*, not just a final-evaluation one.

For the broader unified picture and how EBMs fit alongside diffusion / flow / VAE / GAN / AR systems in 2026, see [Generative Models — A Unified View](generative-models-unified.md).

---

## Summary and Key Takeaways

An energy-based model gives every input an energy and defines its probability up to a constant. Training needs samples from the model, or an objective that avoids them.

### Core Principles

<div class="grid cards" markdown>

- :material-lightning-bolt: **Energy Landscape**

    ---

    Model assigns scalar energy to configurations—low energy = high probability

- :material-chart-bell-curve: **Boltzmann Distribution**

    ---

    $p(x) \propto e^{-E(x)}$ connects energy to probability via exponential

- :material-sync: **MCMC Sampling**

    ---

    Generate samples by traversing energy landscape with Langevin dynamics

- :material-brain: **Flexible Architecture**

    ---

    Any neural network can define energy function—no structural constraints

</div>

### Training Methods

| Method | Sampling During Training | Pros | Cons |
|--------|-------------------------|------|------|
| **Contrastive Divergence** | Short MCMC chains (k=1-60) | Practical, widely used | Biased gradient estimates |
| **Persistent CD** | Persistent buffer + MCMC | Longer effective chains | Chains must keep up with the changing model |
| **Score Matching** | None | No sampling needed | Expensive second derivatives |
| **NCE** | Noise samples only | Simple, no MCMC | Requires good noise distribution |

### When to Use EBMs

**Best suited for**:

- **Scoring** where an unnormalized log-density is enough, such as ranking or rejecting inputs
- **Composition** of several models by adding their energies
- **Hybrid tasks** combining generation and classification (JEM)
- **Structured prediction** with complex dependencies

**Avoid when**:

- An exact likelihood is needed (use a flow or an autoregressive model)
- Samples are needed in one network pass (use a GAN or a distilled model)
- The cost of a Markov chain in every training step is too high

---

## Next Steps

<div class="grid cards" markdown>

- :material-book-open-variant:{ .lg .middle } **[EBM User Guide](../models/ebm-guide.md)**

    ---

    Practical usage guide with implementation examples and training workflows

- :material-code-braces:{ .lg .middle } **[EBM API Reference](../../models/ebm.md)**

    ---

    The EBM and DeepEBM classes and the factory functions

- :material-school:{ .lg .middle } **[EBM Tutorial](../../tutorials/energy/simple-ebm.md)**

    ---

    Energies, sampling and the contrastive loss on small examples

- :material-flask:{ .lg .middle } **[Advanced Examples](../../tutorials/index.md)**

    ---

    Examples for the other model families

</div>

---

## Further Reading

### Seminal Papers (Must Read)

:material-file-document: **LeCun, Y., Chopra, S., Hadsell, R., Ranzato, M., & Huang, F. (2006).** "A Tutorial on Energy-Based Learning"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [Technical Report](http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Foundational tutorial establishing the energy-based learning framework

:material-file-document: **Hinton, G. E. (2002).** "Training Products of Experts by Minimizing Contrastive Divergence"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [Neural Computation 14(8)](https://www.cs.toronto.edu/~hinton/absps/tr00-004.pdf)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Introduced Contrastive Divergence, making EBM training practical

:material-file-document: **Tieleman, T. (2008).** "Training Restricted Boltzmann Machines using Approximations to the Likelihood Gradient"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [ICML 2008](https://www.cs.toronto.edu/~tijmen/pcd/pcd.pdf)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Persistent Contrastive Divergence for improved training

:material-file-document: **Hyvärinen, A. (2005).** "Estimation of Non-Normalized Statistical Models by Score Matching"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [JMLR 6](https://jmlr.org/papers/v6/hyvarinen05a.html)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Score matching method avoiding partition function

:material-file-document: **Gutmann, M., & Hyvärinen, A. (2010).** "Noise-contrastive estimation: A new estimation principle for unnormalized statistical models"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [AISTATS 2010](http://proceedings.mlr.press/v9/gutmann10a.html)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: NCE training via binary classification

### Modern EBMs and Applications

:material-file-document: **Du, Y., & Mordatch, I. (2019).** "Implicit Generation and Modeling with Energy Based Models"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:1903.08689](https://arxiv.org/abs/1903.08689) | [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/378a063b8fdb1db941e34f4bde584c7d-Abstract.html)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Modern EBMs for image generation with improved training

:material-file-document: **Grathwohl, W., Wang, K.-C., Jacobsen, J.-H., Duvenaud, D., Norouzi, M., & Swersky, K. (2020).** "Your Classifier is Secretly an Energy Based Model and You Should Treat it Like One"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:1912.03263](https://arxiv.org/abs/1912.03263) | [ICLR 2020](https://openreview.net/forum?id=HpI7BkCuHr)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Joint Energy-Based Models unifying classification and generation

:material-file-document: **Du, Y., Li, S., Tenenbaum, J., & Mordatch, I. (2020).** "Improved Contrastive Divergence Training of Energy Based Models"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2012.01316](https://arxiv.org/abs/2012.01316) | [ICML 2021](http://proceedings.mlr.press/v139/du21b.html)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Addresses gradient bias in CD with KL regularization

:material-file-document: **Gao, R., Song, Y., Poole, B., Wu, Y. N., & Kingma, D. P. (2021).** "Learning Energy-Based Models by Diffusion Recovery Likelihood"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2012.08125](https://arxiv.org/abs/2012.08125) | [ICLR 2021](https://openreview.net/forum?id=v_1Soh8QUNc)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Connects EBMs with diffusion models via recovery likelihood

### Recent Advances (2023–2026)

:material-file-document: **Luo, W., Jiang, H., Hu, T., Sun, J., Li, Z., & Zhang, Z. (2023).** "Training Energy-Based Models with Diffusion Contrastive Divergences"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2307.01668](https://arxiv.org/abs/2307.01668)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Replaces Langevin with general diffusion processes for the negative phase.

:material-file-document: **Zhu, Y., Xie, J., Wu, Y. N., & Gao, R. (2024 — ICLR).** "Learning Energy-Based Models by Cooperative Diffusion Recovery Likelihood" (CDRL)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2309.05153](https://arxiv.org/abs/2309.05153)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: An EBM per noise scale, each paired with an initialiser model.

:material-file-document: **Zhang, X., Tan, Z., & Ou, Z. (2023).** "Persistently Trained, Diffusion-Assisted Energy-Based Models"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2304.10707](https://arxiv.org/abs/2304.10707)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Persistent training over the noise levels of a diffusion.

:material-file-document: **Sustek, M., Sadhu, S., Burget, L., Hermansky, H., Villalba, J., Moro-Velazquez, L., & Dehak, N. (2023).** "Stabilized Training of Joint Energy-based Models and their Practical Applications"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2303.04187](https://arxiv.org/abs/2303.04187)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: More stable JEM training on CIFAR-10, CIFAR-100 and speech data.

:material-file-document: **Yoon, S., Hwang, H., Kwon, D., Noh, Y.-K., & Park, F. C. (2024 — NeurIPS).** "Maximum Entropy Inverse Reinforcement Learning of Diffusion Models with Energy-Based Models"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2407.00626](https://arxiv.org/abs/2407.00626)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Fine-tunes a diffusion model with an EBM as the reward, and trains the EBM without MCMC.

:material-file-document: **Balcerak, M., et al. (2025 — NeurIPS).** "Energy Matching: Unifying Flow Matching and Energy-Based Models for Generative Modeling"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2504.10612](https://arxiv.org/abs/2504.10612) | [github.com/m1balcerak/EnergyMatching](https://github.com/m1balcerak/EnergyMatching)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Single scalar potential — OT flow far from data, Boltzmann equilibrium near data.

:material-file-document: **Wang, R., & Du, Y. (2025).** "Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models" (EqM)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2510.02300](https://arxiv.org/abs/2510.02300) | [project page](https://raywang4.github.io/equilibrium_matching/)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Time-invariant field; gradient-descent sampling; FID 1.90 on class-conditional ImageNet 256².

:material-file-document: **Xu, M., Geffner, T., Kreis, K., Nie, W., Xu, Y., Leskovec, J., Ermon, S., & Vahdat, A. (2025 — ICLR).** "Energy-Based Diffusion Language Models for Text Generation" (EDLM)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2410.21357](https://arxiv.org/abs/2410.21357)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: A sequence-level energy corrects the factorised denoiser at each diffusion step.

:material-file-document: **Blondel, M., et al. (2025).** "Autoregressive Language Models are Secretly Energy-Based Models: Insights into the Lookahead Capabilities of Next-Token Prediction"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2512.15605](https://arxiv.org/abs/2512.15605)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Explicit bijection between ARMs and EBMs corresponding to the soft Bellman equation in MaxEnt RL.

:material-file-document: **Tan & Hong (2025).** "A Theoretical Lens for RL-Tuned Language Models via Energy-Based Models"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2512.18730](https://arxiv.org/abs/2512.18730)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Analyses language models tuned with reinforcement learning as energy-based models.

### Surveys

:material-file-document: **Carbone, D. (2025 — TMLR).** "Hitchhiker's Guide on the Relation of Energy-Based Models with Other Generative Models, Sampling and Statistical Physics: A Comprehensive Review"<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [arXiv:2406.13661](https://arxiv.org/abs/2406.13661)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Review connecting EBMs with GANs, VAEs, flows, MCMC, and statistical physics.

:material-github: **Awesome-EBM**<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [github.com/yataobian/awesome-ebm](https://github.com/yataobian/awesome-ebm)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Continuously-updated curated list of energy / entropy-based-model papers.

:material-web: **Energy-Based-Model.github.io — Du & Mordatch's continuously-updated EBM portal**<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [energy-based-model.github.io](https://energy-based-model.github.io/)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Project list and code links.

### Tutorial Resources

:material-web: **NYU Deep Learning Course: Energy-Based Models**<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [atcold.github.io/NYU-DLSP20/en/week07/07-1](https://atcold.github.io/NYU-DLSP20/en/week07/07-1/)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Complete lectures by Yann LeCun and Alfredo Canziani

:material-web: **UvA Deep Learning Tutorial 8: Deep Energy-Based Generative Models**<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [uvadlc-notebooks.readthedocs.io](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial8/Deep_Energy_Models.html)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Hands-on Colab notebooks with implementations

:material-web: **Stanford CS236: Deep Generative Models (EBM Lecture)**<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [Lecture Slides](https://deepgenerativemodels.github.io/assets/slides/cs236_lecture11.pdf)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Academic course materials covering EBM theory

:material-github: **Energy-Based Models GitHub Repositories**<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-link: [github.com/yilundu/improved_contrastive_divergence](https://github.com/yilundu/improved_contrastive_divergence)<br>
&nbsp;&nbsp;&nbsp;&nbsp;:material-lightbulb-outline: Official implementation of Improved CD

---

**Ready to explore Energy-Based Models?** Start with the [EBM User Guide](../models/ebm-guide.md) for practical implementations, check the [API Reference](../../api/models/ebm.md) for complete documentation, or run the [Simple EBM Example](../../tutorials/energy/simple-ebm.md) for a working walkthrough.
