# Frequently Asked Questions

Common questions about Artifex and their answers. The Python examples run in order as one program.

## Installation

### Q: How do I install Artifex?

**A**: Package users can install Artifex directly:

```bash
pip install avitai-artifex
```

For GPU support:

```bash
pip install "avitai-artifex[cuda12]"
```

If you are contributing to the repository instead of installing the published package, use:

```bash
./setup.sh
source ./activate.sh
```

See the [Installation Guide](../getting-started/installation.md) for more details.

### Q: Do I need a GPU?

**A**: No, Artifex works on CPU. However, training large models is much faster on GPU. Artifex automatically uses GPU if available.

### Q: Which Python version should I use?

**A**: Python 3.12 or later. Every job in CI runs Python 3.12.

## Models

### Q: Which models does Artifex support?

**A**: Artifex supports:

- VAE (Variational Autoencoders)
- GAN (Generative Adversarial Networks)
- Diffusion Models (DDPM, DDIM)
- Flow Models (RealNVP, Glow, MAF, IAF, neural spline flows, flow matching)
- Energy-Based Models
- Autoregressive Models (Transformer, PixelCNN, WaveNet)

[Model Implementations](../models/index.md) lists them.

### Q: Can I use custom architectures?

**A**: Yes! Artifex provides flexibility for custom models. See [Custom Architectures](../user-guide/advanced/architectures.md).

## Training

### Q: How do I train a model?

**A**: Give the `Trainer` a model, a `TrainingConfig` and a loss function:

```python
import tempfile
from pathlib import Path

import jax
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer


def squared_error(model, batch, rng, step):
    """Return the loss and the metrics of a batch."""
    loss = ((model(batch["x"]) - batch["y"]) ** 2).mean()
    return loss, {"squared_error": loss}


training_config = TrainingConfig(
    name="first_run",
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=5e-2),
    checkpoint_dir=Path(tempfile.mkdtemp()),
    save_frequency=16,
)
x = jax.random.normal(jax.random.key(0), (512, 4))
train_data = {"x": x, "y": 2.0 * x}

model = nnx.Linear(4, 4, rngs=nnx.Rngs(0))
trainer = Trainer(model, training_config, rng=jax.random.key(0), loss_fn=squared_error)
metrics = trainer.train(train_data, num_epochs=10, batch_size=64)
print(f"loss after {trainer.step} steps: {metrics['loss']:.3f}")
```

Each model family has a trainer that supplies its loss. See the [Training Overview](../user-guide/training/overview.md).

### Q: Training is slow. How can I speed it up?

**A**: Several options:

1. **Use GPU**: Much faster than CPU
2. **Increase batch size**: Better GPU utilization
3. **Use mixed precision**: `dtype=jnp.bfloat16`
4. **JIT compilation**: `Trainer` compiles its training step. Put `nnx.jit` on the step of a loop of your own
5. **Data parallelism**: Distribute across multiple GPUs

See [Distributed Training](../user-guide/advanced/distributed.md).

### Q: My model's loss is NaN. What's wrong?

**A**: Common causes:

1. **Learning rate too high**: Try reducing it (e.g., 1e-4 instead of 1e-3)
2. **Gradient explosion**: Set `gradient_clip_norm` in the `OptimizerConfig`
3. **Numerical instability**: Check for divisions by zero or log(0)
4. **Bad initialization**: Use proper weight initialization

### Q: How do I save checkpoints during training?

**A**: Set `checkpoint_dir` in the `TrainingConfig`, as above, or give the `Trainer` a `workdir`. The trainer then saves every `save_frequency` steps. Without either it saves nothing.

### Q: How do I load a trained model?

**A**: Build the model and the trainer as before, then load the newest checkpoint into them:

```python
restored = Trainer(nnx.Linear(4, 4, rngs=nnx.Rngs(1)), training_config, rng=jax.random.key(0), loss_fn=squared_error)
restored.load_checkpoint()
print(f"restored step {restored.step}")
```

Artifex does not ship trained weights. See [Checkpointing](../user-guide/advanced/checkpointing.md).

## Data

### Q: What data formats does Artifex support?

**A**: Artifex supports:

- Images (PNG, JPG, NumPy arrays)
- Text (tokenized sequences)
- Audio (waveforms, spectrograms)
- Multi-modal (combined modalities)

See [Data Guide](../user-guide/data/data-guide.md).

### Q: How do I use my own dataset?

**A**: Wrap your data in a datarax `MemorySource`:

```python
import jax.numpy as jnp
from datarax import Pipeline
from datarax.sources import MemorySource, MemorySourceConfig
from flax import nnx

data = {"image": jax.random.uniform(jax.random.key(1), (100, 8, 8, 1)), "label": jnp.zeros((100,))}
dataset = MemorySource(MemorySourceConfig(), data)

sample = dataset[0]  # one record
pipeline = Pipeline(source=dataset, stages=[], batch_size=16, rngs=nnx.Rngs(0), shuffle=True)
batch = next(iter(pipeline))  # 16 records
```

See [Custom Datasets](../user-guide/data/data-guide.md#custom-datasets).

### Q: Can I use data augmentation?

**A**: Yes. A datarax operator in the pipeline changes each record, with a random key of its own:

```python
from datarax.operators import ElementOperator, ElementOperatorConfig


def random_flip(element, key):
    """Mirror half of the images."""
    image = element.data["image"]
    image = jnp.where(jax.random.bernoulli(key), image[:, ::-1], image)
    return element.replace(data={**element.data, "image": image})


flip = ElementOperator(
    ElementOperatorConfig(stochastic=True, stream_name="augment"),
    fn=random_flip,
    rngs=nnx.Rngs(augment=2),
)
pipeline = Pipeline(source=dataset, stages=[flip], batch_size=16, rngs=nnx.Rngs(0), shuffle=True)
augmented = next(iter(pipeline))
```

## Technical

### Q: Why JAX instead of PyTorch/TensorFlow?

**A**: JAX offers:

- Automatic differentiation
- JIT compilation for speed
- Functional programming style
- Vectorization with `vmap` and parallelism with array sharding
- Better for research and experimentation

### Q: Why Flax NNX specifically?

**A**: Flax NNX is:

- Modern and actively developed
- More Pythonic than Linen
- Better for complex architectures
- Easier state management
- Official Flax direction

### Q: Can I mix PyTorch/TensorFlow with Artifex?

**A**: No. Artifex uses JAX/Flax NNX exclusively. However, you can:

- Convert PyTorch/TensorFlow weights to JAX
- Use Artifex for training, export for PyTorch inference
- Integrate at the data loading level

### Q: How do I debug JAX code?

**A**: Debugging tips:

1. **Disable JIT**: Run the failing call inside `with jax.disable_jit():`
2. **Print values**: Use `jax.debug.print()`
3. **Check shapes**: Print intermediate shapes
4. **Use assertions**: Add shape checks
5. **Breakpoints**: Use `jax.debug.breakpoint()`

See [Debugging](https://docs.jax.dev/en/latest/debugging.html) in the JAX documentation.

## Performance

### Q: How much memory do I need?

**A**: It depends on the model, the batch size and the number type. Compile your training step and ask JAX before you start a long run:

```python
import optax


@nnx.jit
def train_step(model, optimizer, x, y):
    """Take one gradient step."""
    loss, gradients = nnx.value_and_grad(lambda m: ((m(x) - y) ** 2).mean())(model)
    optimizer.update(model, gradients)
    return loss


optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
compiled = train_step.lower(model, optimizer, x[:64], 2.0 * x[:64]).compile()
memory = compiled.memory_analysis()
print(f"arguments {memory.argument_size_in_bytes} bytes, working memory {memory.temp_size_in_bytes} bytes")
```

Gradient accumulation trains with a large effective batch in less memory, see [Advanced Features](../user-guide/training/advanced-features.md).

### Q: How many GPUs do I need?

**A**: One GPU is sufficient for most tasks. Multiple GPUs help with:

- Larger batch sizes (data parallelism)
- Larger models (model parallelism)
- Faster training (distributed training)

See [Distributed Training](../user-guide/advanced/distributed.md).

### Q: Can I train on CPU?

**A**: Yes, but it's slow. Recommended for:

- Testing and debugging
- Small models
- Limited datasets

Not recommended for production training.

## Deployment

### Q: How do I deploy a trained model?

**A**: Several options:

1. **Export model**: Save with checkpointing
2. **Create REST API**: Use Flask/FastAPI
3. **Containerize**: Use Docker
4. **Cloud deployment**: Deploy to cloud platforms

See [Deployment Guide](../user-guide/integrations/deployment.md).

### Q: Can I convert models to ONNX?

**A**: Artifex has no ONNX export. Serve the model from Python, as the [Deployment Guide](../user-guide/integrations/deployment.md) shows.

### Q: How do I optimize for inference?

**A**: Optimization techniques:

1. **JIT compilation**: Put `nnx.jit` on the function that calls the model
2. **Batching**: Process multiple samples together
3. **Mixed precision**: Use bfloat16
4. **Model pruning**: Remove unnecessary parameters

See [Optimization](../user-guide/integrations/deployment.md#experimental-production-optimization).

## Troubleshooting

### Q: I get "Out of Memory" errors

**A**: Solutions:

1. **Reduce batch size**: Smaller batches use less memory
2. **Gradient accumulation**: Simulate larger batches
3. **Gradient checkpointing**: Trade compute for memory
4. **Mixed precision**: Use bfloat16
5. **Model parallelism**: Split model across devices

### Q: Tests are failing

**A**: Common issues:

1. **Missing dependencies in a source checkout**: Run `uv sync --extra dev --extra test`
2. **CUDA not available**: Some tests require GPU
3. **Outdated code**: Pull latest changes
4. **Environment issues in a source checkout**: Rebuild with `./setup.sh --force-clean` and `source ./activate.sh`

### Q: Import errors

**A**: Check:

1. **Installation**: `python -c "import artifex; print(artifex.__file__)"`
2. **Python path**: Verify artifex is installed
3. **Source checkout**: If you are contributing from the repo, activate with `source ./activate.sh`
4. **Source-checkout dependencies**: Re-sync with `uv sync --extra dev --extra test`

## Contributing

### Q: How can I contribute?

**A**: Many ways to contribute:

- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation
- Help others in discussions

See [Contributing Guide](contributing.md).

### Q: I found a bug. What should I do?

**A**: Please open a GitHub issue with:

- Description of the bug
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version, etc.)

### Q: Can I request a feature?

**A**: Yes! Open a GitHub issue describing:

- Feature description
- Use case
- Why it's useful
- Possible implementation ideas

## Getting Help

### Q: Where can I get help?

**A**: Several resources:

- **Documentation**: Start here
- **GitHub Issues**: For bugs and features
- **GitHub Discussions**: For questions
- **Examples**: Check examples directory

### Q: Documentation is unclear

**A**: Please let us know! Open an issue describing:

- Which page is unclear
- What's confusing
- What would help

We appreciate feedback to improve docs.

## License

### Q: What's the license?

**A**: Artifex is open source under the MIT License. You can:

- Use commercially
- Modify the code
- Distribute
- Use privately

See LICENSE file for details.

### Q: Can I use Artifex in my company?

**A**: Yes! The MIT License allows commercial use.
