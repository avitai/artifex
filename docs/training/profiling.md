# Profiling Callbacks

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.callbacks.profiling`

**Source:** `src/artifex/generative_models/training/callbacks/profiling.py`

Profiling callbacks run through the shared `Trainer` callback system. Artifex
currently exposes a narrow JAX trace profiler and a separate memory profiler.

## ProfilingConfig

```python
from artifex.generative_models.training.callbacks import ProfilingConfig

config = ProfilingConfig(
    log_dir="logs/profiles",
    start_step=10,
    end_step=20,
)
```

`ProfilingConfig` only controls where traces are written and which training
steps define the capture window.

## MemoryProfileConfig

```python
from artifex.generative_models.training.callbacks import MemoryProfileConfig

config = MemoryProfileConfig(
    log_dir="logs/memory",
    profile_every_n_steps=100,
    log_device_memory=True,
)
```

`MemoryProfileConfig` controls the output directory and how often device memory
snapshots are collected.

## Shared Trainer Integration

```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import (
    CallbackList,
    JAXProfiler,
    MemoryProfileConfig,
    MemoryProfiler,
    ProfilingConfig,
)

log_dir = Path(tempfile.mkdtemp())
data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch."""
    return jnp.mean((model(batch["data"]) - batch["data"]) ** 2), {}


trainer = Trainer(
    model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
    training_config=TrainingConfig(
        name="profiled",
        batch_size=32,
        num_epochs=2,
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
    ),
    rng=jax.random.key(0),
    loss_fn=loss_fn,
    callbacks=CallbackList(
        [
            JAXProfiler(
                ProfilingConfig(log_dir=str(log_dir / "profiles"), start_step=10, end_step=12)
            ),
            MemoryProfiler(
                MemoryProfileConfig(log_dir=str(log_dir / "memory"), profile_every_n_steps=4)
            ),
        ]
    ),
)
trainer.train(train_data=data, num_epochs=2, batch_size=32)
```

## Practical Guidance

- Set `start_step` after the first JIT warmup steps.
- Keep the trace window short.
- Use `MemoryProfiler` when you need long-running memory visibility.
- Treat `JAXProfiler` and `MemoryProfiler` as separate tools; they solve
  different problems.

## API Reference

::: artifex.generative_models.training.callbacks.profiling.ProfilingConfig
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.profiling.JAXProfiler
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.profiling.MemoryProfileConfig
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.callbacks.profiling.MemoryProfiler
    options:
      show_root_heading: true
      members_order: source

## Related Documentation

- [Training Systems](index.md)
- [Logging Callbacks](logging.md)
- [User Guide: Profiling](../user-guide/training/profiling.md)
