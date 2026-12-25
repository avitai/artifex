# Training Profiling

Two callbacks look at what training costs. `JAXProfiler` records a trace of a few steps, which shows
where the time goes. `MemoryProfiler` records the device memory in use during the whole run. The
examples share one small model:

```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer

run_dir = Path(tempfile.mkdtemp())
data = {"data": jax.random.normal(jax.random.key(0), (256, 8))}
training_config = TrainingConfig(
    name="callbacks",
    batch_size=32,
    num_epochs=2,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
)


def loss_fn(model, batch, rng, step):
    """Reconstruction error of a batch, and a second metric to record."""
    error = model(batch["data"]) - batch["data"]
    return jnp.mean(error**2), {"mean_absolute_error": jnp.mean(jnp.abs(error))}


def train_with(callbacks):
    """Train a small model for two epochs of eight steps with the given callbacks."""
    trainer = Trainer(
        model=nnx.Linear(8, 8, rngs=nnx.Rngs(0)),
        training_config=training_config,
        rng=jax.random.key(0),
        loss_fn=loss_fn,
        callbacks=callbacks,
    )
    trainer.train(train_data=data, num_epochs=2, batch_size=32, val_data=data)
```

## Trace A Few Steps

```python
from artifex.generative_models.training.callbacks import CallbackList, JAXProfiler, ProfilingConfig

profiler = JAXProfiler(
    ProfilingConfig(log_dir=str(run_dir / "profiles"), start_step=10, end_step=12)
)
train_with(CallbackList([profiler]))
```

| Setting | Meaning |
| --- | --- |
| `log_dir` | directory of the trace files |
| `start_step` | the global step the trace starts at |
| `end_step` | the global step the trace ends at |

- Start after the first steps, which include the compilation of the training step.
- Trace few steps. A trace grows with each one.
- Open the trace in TensorBoard with its profiler plugin, the separate package `xprof`.
- On macOS the callback records nothing and logs a warning.

## Follow The Memory

```python
from artifex.generative_models.training.callbacks import MemoryProfileConfig, MemoryProfiler

memory = MemoryProfiler(
    MemoryProfileConfig(log_dir=str(run_dir / "memory"), profile_every_n_steps=4)
)
train_with(CallbackList([memory]))
print((run_dir / "memory" / "memory_profile.json").read_text())
```

The file has one entry per recorded step with the bytes in use and their peak for each device. CPU
devices report no memory statistics, so their entries are empty.

## Related Documentation

- [Logging](logging.md)
- [Training Guide](training-guide.md)
- [Training Profiling Reference](../../training/profiling.md)
