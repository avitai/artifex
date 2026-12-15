# Quickstart: Train Your First VAE

This page mirrors the checked-in executable quickstart in
`docs/getting-started/quickstart.py` and the paired notebook
`docs/getting-started/quickstart.ipynb`. It keeps the public
onboarding path limited to the live VAE-first workflow that runs out of the
box with zero extra dataset dependencies using `datarax.sources.MemorySource`.

The four visual artifacts shown below (sample grid, reconstruction
comparison, training loss curve, and latent-space interpolation) illustrate
the outputs produced by this same VAE workflow trained on MNIST.

## Prerequisites

- Python 3.12 or higher
- 8 GB RAM (16 GB recommended)
- Optional: NVIDIA GPU with CUDA 12.0+ for faster training

## Step 1: Install Artifex

Choose your preferred installation method:

=== "Package Install (Recommended)"

    ```bash
    # CPU-friendly install
    pip install avitai-artifex

    # Optional Linux NVIDIA GPU support
    pip install "avitai-artifex[cuda12]"
    ```

    The PyPI distribution is named `avitai-artifex`; installed code is still imported
    as `artifex`.

=== "From Source (Contributors)"

    ```bash
    # Clone repository
    git clone https://github.com/avitai/artifex.git
    cd artifex

    # Recommended repository setup
    ./setup.sh
    source ./activate.sh
    ```

=== "Direct uv Sync (Advanced Contributors)"

    ```bash
    git clone https://github.com/avitai/artifex.git
    cd artifex

    # CPU development
    uv sync --extra dev --extra test

    # Or Linux CUDA development
    uv sync --extra cuda-dev

    source ./activate.sh
    ```

Verify installation:

```bash
python -c "import jax; print(f'JAX backend: {jax.default_backend()}')"
# Should print: JAX backend: gpu (or cpu)
```

Contributors can validate the checkout after setup with:

```bash
uv run pytest
```

## Step 2: Train Your First VAE

Create a new Python file `train_vae.py` using the same supported workflow as the
executable quickstart pair:

```python
import jax
import jax.numpy as jnp
import numpy as np
import optax
from datarax.sources import MemorySource, MemorySourceConfig
from flax import nnx

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
)
from artifex.generative_models.models.vae import VAE
from artifex.generative_models.training import train_epoch_staged
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig


# 1. Build a zero-extra-dependency synthetic MNIST-shaped dataset with MemorySource
def make_synthetic_mnist_source(num_samples: int = 2048, seed: int = 0) -> MemorySource:
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1.0, 1.0, 28, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    images_np = np.zeros((num_samples, 28, 28, 1), dtype=np.float32)
    for idx in range(num_samples):
        dx = xx - rng.uniform(-0.25, 0.25)
        dy = yy - rng.uniform(-0.25, 0.25)
        radius = np.sqrt(dx * dx + dy * dy)
        glyph = idx % 4
        if glyph == 0:
            img = np.exp(-((radius - rng.uniform(0.35, 0.55)) ** 2) / 0.015)
        elif glyph == 1:
            width = rng.uniform(0.12, 0.22)
            img = np.exp(-(dx * dx) / (width * width)) * (np.abs(dy) < 0.72)
        elif glyph == 2:
            w = rng.uniform(0.11, 0.18)
            img = np.maximum(
                np.exp(-(dy * dy) / (w * w)) * (np.abs(dx) < 0.68),
                np.exp(-(dx * dx) / (w * w)) * (np.abs(dy) < 0.68),
            )
        else:
            sigma = rng.uniform(0.22, 0.36)
            img = np.exp(-(radius * radius) / (2.0 * sigma * sigma))
        images_np[idx, :, :, 0] = np.clip(img, 0.0, 1.0)
    return MemorySource(MemorySourceConfig(), {"image": images_np})


print("Building synthetic MNIST-shaped dataset...")
dataset_source = make_synthetic_mnist_source(num_samples=2048, seed=0)
images = jnp.asarray(dataset_source.data["image"], dtype=jnp.float32)
print(f"Prepared {len(dataset_source)} images, shape: {images.shape}")

# 2. Configure an MLP VAE
encoder = EncoderConfig(
    name="mnist_mlp_encoder",
    input_shape=(28, 28, 1),
    latent_dim=16,
    hidden_dims=(256, 128),
    activation="relu",
    use_batch_norm=False,
)
decoder = DecoderConfig(
    name="mnist_mlp_decoder",
    latent_dim=16,
    output_shape=(28, 28, 1),
    hidden_dims=(256, 128),
    activation="relu",
    batch_norm=False,
)
model_config = VAEConfig(
    name="mnist_mlp_vae",
    encoder=encoder,
    decoder=decoder,
    encoder_type="dense",
    kl_weight=1.0,
)

# 3. Create model, optimizer, and trainer (linear KL annealing)
model = VAE(model_config, rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
NUM_EPOCHS = 20
BATCH_SIZE = 128
trainer = VAETrainer(
    VAETrainingConfig(
        kl_annealing="linear",
        kl_warmup_steps=len(dataset_source) // BATCH_SIZE,
        beta=1.0,
    )
)

# 4. Stage data and run a JIT-compiled training loop.
# `train_epoch_staged` JITs the *entire epoch* with @nnx.jit and a fori_loop
# over batches; the `loss_fn` factory is cached on identity, so reusing the
# same `loss_fn` across epochs avoids recompilation.
staged_data = jax.device_put(images)

# `train_epoch_staged` consumes a step-aware objective with signature
# (model, batch, rng, step); `trainer.create_loss_fn(...)` supplies that contract.
loss_fn = trainer.create_loss_fn(loss_type="bce")

# Warmup so the first measured epoch isn't dominated by JIT compile time.
_ = train_epoch_staged(
    model, optimizer, staged_data[:256], batch_size=BATCH_SIZE,
    rng=jax.random.key(999), loss_fn=loss_fn,
)

step = 0
epoch_losses: list[float] = []
for epoch in range(NUM_EPOCHS):
    step, metrics = train_epoch_staged(
        model, optimizer, staged_data,
        batch_size=BATCH_SIZE, rng=jax.random.key(epoch),
        loss_fn=loss_fn, base_step=step,
    )
    epoch_losses.append(float(metrics["loss"]))
    print(f"Epoch {epoch + 1:2d}/{NUM_EPOCHS} | Loss: {metrics['loss']:7.2f}")

# 5. Generate, reconstruct, and interpolate in the latent space
samples = model.sample(n_samples=16)
test_images = jnp.array(images[:8])
reconstructed = model.reconstruct(test_images, deterministic=True)

# Linearly interpolate between two sample images' encoded means
mu_a, _ = model.encoder(images[0:1])
mu_b, _ = model.encoder(images[1:2])
ts = jnp.linspace(0.0, 1.0, 10).reshape(-1, 1)
z_path = (1.0 - ts) * mu_a + ts * mu_b
interpolation = model.decoder(z_path)
```

Run the script:

```bash
python train_vae.py
```

Sample output (loss values vary slightly run-to-run):

```console
Building synthetic MNIST-shaped dataset...
Prepared 2048 images, shape: (2048, 28, 28, 1)
Epoch  1/20 | Loss:  356.29
Epoch  2/20 | Loss:  227.89
Epoch  3/20 | Loss:  212.53
...
Epoch 20/20 | Loss:  139.26
```

### Training loss curve

Loss falls quickly during the BCE-dominated phase, then stabilizes once
linear KL annealing has fully kicked in:

![VAE training loss on MNIST](../assets/quickstart/vae_loss_curve.png)

## Step 3: Inspect Reconstructions

Encoding eight test images and decoding them back through the model
produces a faithful reconstruction. The decoder is the same network used
for unconditional sampling, so strong reconstructions confirm that the
encoder-decoder pair has learned a usable latent representation:

![Original (top) vs VAE-reconstructed (bottom)](../assets/quickstart/vae_reconstruction.png)

## Step 4: Generate New Samples

Drawing $z \sim \mathcal{N}(0, I)$ from the prior and decoding produces
a fresh batch of digits. With KL annealing complete, the latent
distribution closely matches the standard-normal prior and most random
draws decode into recognizable strokes:

![Random samples drawn from the VAE prior](../assets/quickstart/vae_samples.png)

## Step 5: Walk the Latent Manifold

Encoding two real digits to their latent means and linearly interpolating
between them produces a smooth morph from one digit into the other. Each
frame is decoded from a point on the line $z_t = (1-t)\,\mu_A + t\,\mu_B$,
so a continuous transition is direct evidence that the VAE has learned a
usable latent geometry rather than memorizing isolated points:

![Latent-space interpolation between two real digits](../assets/quickstart/vae_latent_interpolation.png)

## Reproducing These Visuals

The script in `docs/getting-started/quickstart.py` saves all four PNGs
into the current working directory:

| Artifact | File | Source step in `quickstart.py` |
| --- | --- | --- |
| Loss curve | `vae_loss_curve.png` | Step 6, after the training loop |
| Sample grid | `vae_samples.png` | Step 6, after `model.sample(...)` |
| Reconstructions | `vae_reconstruction.png` | Step 6, after `model.reconstruct(...)` |
| Latent interpolation | `vae_latent_interpolation.png` | Step 6, after the decoder interpolation |

The Jupyter notebook (`quickstart.ipynb`) is auto-generated from the
`.py` script via `scripts/jupytext_converter.py sync`.

## What You Just Did

1. Built an in-memory synthetic MNIST-shaped dataset with `MemorySource(MemorySourceConfig(), ...)` and zero extra dependencies
2. Configured an MLP VAE with `VAEConfig`
3. Used `VAETrainer` with linear KL annealing
4. Trained with `train_epoch_staged`, where the entire epoch (the inner
   `fori_loop` over batches) is `@nnx.jit`-compiled and the
   `loss_fn`-keyed factory is cached across epochs
5. Generated new samples, reconstructions, and a latent-space interpolation

## Next Steps

- Learn the architecture in [Core Concepts](core-concepts.md)
- Deep dive into latent models in the [VAE Guide](../user-guide/models/vae-guide.md)
- Explore additional public model families in [Model Implementations](../models/index.md)
- Browse runnable examples in [Examples](../tutorials/index.md)
