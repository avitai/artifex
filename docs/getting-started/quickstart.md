# Quickstart: Train Your First VAE

This page mirrors the checked-in executable quickstart in
`docs/getting-started/quickstart.py` and the paired notebook
`docs/getting-started/quickstart.ipynb`. It keeps the public
onboarding path limited to the live VAE-first workflow that is already
exercised in the repository.

The four visual artifacts shown below (sample grid, reconstruction
comparison, training loss curve, and latent-space interpolation) are
outputs produced by running the same script end-to-end on MNIST.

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

The quickstart reads an ArrayRecord-prepared MNIST split through
`datarax.sources.from_tfds(..., in_memory=True)` without importing TensorFlow.
Install `avitai-artifex` and `datarax[data]` in one command so the resolver
keeps Artifex's compatible JAX pin:

```bash
# Install Artifex together with Datarax's ArrayRecord reader (no TensorFlow)
pip install avitai-artifex 'datarax[data]'
```

`tfds.builder("mnist").download_and_prepare()` writes TFRecord by default, for
which `from_tfds` returns a `TFDSStreamingSource` (with no `.data` attribute)
regardless of `in_memory`. Prepare MNIST once as ArrayRecord in a separate
process with `pip install 'datarax[tfds]'`:

```python
import tensorflow_datasets as tfds

tfds.builder("mnist", file_format="array_record").download_and_prepare()
```

If MNIST is already prepared locally as TFRecord, re-prepare it as ArrayRecord
in a clean directory passed as `data_dir=...` to both
`tfds.builder("mnist", data_dir=..., file_format="array_record").download_and_prepare()`
and `from_tfds("mnist", "train", data_dir=..., in_memory=True)` (or set the
same `TFDS_DATA_DIR` environment variable in both processes).

If you have custom in-memory NumPy or JAX arrays and want no extra dataset
dependencies, wrap them directly with
`datarax.sources.MemorySource(MemorySourceConfig(), {"image": images_np})`.

Create a new Python file `train_vae.py` using the same supported MLP VAE
workflow as the executable quickstart pair:

```python
import jax
import jax.numpy as jnp
import optax
from datarax.sources import from_tfds
from flax import nnx
from substrax.rng import SAMPLE_STREAM

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
)
from artifex.generative_models.models.vae import VAE
from artifex.generative_models.training import train_epoch_staged
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig

# 1. Load MNIST with the current Datarax TFDS factory in memory
print("Loading MNIST...")
mnist_source = from_tfds("mnist", "train", in_memory=True)
images = jnp.asarray(mnist_source.data["image"], dtype=jnp.float32) / 255.0
num_samples = len(mnist_source)
print(f"Loaded {num_samples} images, shape: {images.shape}")

# 2. Configure an MLP VAE (512 -> 256 hidden dims, 32-dim latent)
LATENT_DIM = 32
HIDDEN_DIMS = (512, 256)
ACTIVATION = "relu"

encoder = EncoderConfig(
    name="mnist_mlp_encoder",
    input_shape=(28, 28, 1),
    latent_dim=LATENT_DIM,
    hidden_dims=HIDDEN_DIMS,
    activation=ACTIVATION,
    use_batch_norm=False,
)
decoder = DecoderConfig(
    name="mnist_mlp_decoder",
    latent_dim=LATENT_DIM,
    output_shape=(28, 28, 1),
    hidden_dims=HIDDEN_DIMS,
    activation=ACTIVATION,
    batch_norm=False,
)
model_config = VAEConfig(
    name="mnist_mlp_vae",
    encoder=encoder,
    decoder=decoder,
    encoder_type="dense",
    kl_weight=1.0,
)

# 3. Create model, optimizer, and trainer (linear KL ramp over the first epoch)
NUM_EPOCHS = 60
BATCH_SIZE = 128

model = VAE(model_config, rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
trainer = VAETrainer(
    VAETrainingConfig(
        kl_annealing="linear",
        kl_warmup_steps=num_samples // BATCH_SIZE,
        beta=1.0,
    )
)

# 4. Stage data and run a JIT-compiled training loop.
# `train_epoch_staged` JITs the *entire epoch* with @nnx.jit and a fori_loop
# over `num_samples // BATCH_SIZE` full batches; the `loss_fn` factory is
# cached on identity, so reusing the same `loss_fn` across epochs avoids
# recompilation.
staged_data = jax.device_put(images)

# `train_epoch_staged` consumes a step-aware objective with signature
# (model, batch, rng, step); `trainer.create_loss_fn(...)` supplies that contract.
loss_fn = trainer.create_loss_fn(loss_type="bce")

# Epoch 1 includes JIT compilation; subsequent epochs reuse the cached compiled program.
step = 0
epoch_losses: list[float] = []
for epoch in range(NUM_EPOCHS):
    step, metrics = train_epoch_staged(
        model,
        optimizer,
        staged_data,
        batch_size=BATCH_SIZE,
        rng=jax.random.key(epoch),
        loss_fn=loss_fn,
        base_step=step,
    )
    epoch_losses.append(float(metrics["loss"]))
    print(f"Epoch {epoch + 1:2d}/{NUM_EPOCHS} | Loss: {metrics['loss']:7.2f}")

# 5. Generate, reconstruct, and interpolate in the latent space
samples = model.sample(n_samples=16, rngs=nnx.Rngs(**{SAMPLE_STREAM: 1}))
test_images = jnp.array(images[:8])
reconstructed = model.reconstruct(test_images, deterministic=True)

# Linearly interpolate between two real digits' encoded means
mu_a, _ = model.encoder(images[0:1])
mu_b, _ = model.encoder(images[7:8])
ts = jnp.linspace(0.0, 1.0, 10).reshape(-1, 1)
z_path = (1.0 - ts) * mu_a + ts * mu_b
interpolation = model.decoder(z_path)
```

Run the script:

```bash
python train_vae.py
```

Sample output (loss values vary slightly across devices and runs):

```console
Loading MNIST...
Loaded 60000 images, shape: (60000, 28, 28, 1)
Epoch  1/60 | Loss:  142.06
Epoch  2/60 | Loss:  118.80
Epoch  3/60 | Loss:  112.66
...
Epoch 60/60 | Loss:   97.27
```

### Training loss curve

Loss falls quickly during the early epochs and converges smoothly once
linear KL annealing reaches full weight at the start of epoch 2:

![VAE training loss on MNIST](../assets/quickstart/vae_loss_curve.png)

## Step 3: Inspect Reconstructions

Encoding eight test digits and decoding them back through the model
produces a faithful reconstruction. The decoder is the same network used
for unconditional sampling, so sharp reconstructions confirm that the
encoder-decoder pair has learned a usable latent representation:

![Original (top) vs VAE-reconstructed (bottom)](../assets/quickstart/vae_reconstruction.png)

## Step 4: Generate New Samples

Drawing $z \sim \mathcal{N}(0, I)$ from the prior and decoding produces
a fresh batch of digits. With KL annealing complete, the latent
distribution closely matches the standard-normal prior and random
draws decode into recognizable strokes:

![Random samples drawn from the VAE prior](../assets/quickstart/vae_samples.png)

## Step 5: Walk the Latent Manifold

Encoding two real digits to their latent means and linearly interpolating
between them produces a smooth morph from one digit into the other. Each
frame is decoded from a point on the line $z_t = (1-t)\,\mu_A + t\,\mu_B$,
giving direct evidence that the VAE has learned a smooth latent geometry
rather than memorizing isolated points:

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
`.py` script via `scripts/jupytext_converter.py py-to-nb`.

## What You Just Did

1. Loaded MNIST in memory with `from_tfds(..., in_memory=True)`
2. Configured an MLP VAE with `VAEConfig` (`512 -> 256`, 32-dim latent)
3. Used `VAETrainer` with linear KL annealing ramping over the first epoch
   (`kl_warmup_steps=num_samples // BATCH_SIZE`)
4. Trained with `train_epoch_staged`, where the entire epoch (the inner
   `fori_loop` over batches) is `@nnx.jit`-compiled and the
   `loss_fn`-keyed factory is cached across epochs
5. Generated new samples with `substrax.rng.SAMPLE_STREAM`, computed
   reconstructions, and built a linear latent-space interpolation

## Next Steps

- Learn the architecture in [Core Concepts](core-concepts.md)
- Deep dive into latent models in the [VAE Guide](../user-guide/models/vae-guide.md)
- Explore additional public model families in [Model Implementations](../models/index.md)
- Browse runnable examples in [Examples](../tutorials/index.md)
