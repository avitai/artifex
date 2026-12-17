# Training System Overview

Artifex provides a training system built on JAX/Flax NNX. The training infrastructure handles the training lifecycle from model initialization to checkpointing and evaluation.

<div class="grid cards" markdown>

- :material-rocket-launch: **Easy to Use**

    ---

    Simple, intuitive API for training any generative model with sensible defaults

- :material-cog: **Highly Configurable**

    ---

    Type-safe frozen dataclass configuration with YAML support

- :material-scale-balance: **Flexible**

    ---

    Support for custom training loops, optimizers, and learning rate schedules

- :material-gauge: **Research-Focused**

    ---

    Checkpointing, resuming, logging, and metrics tracking built-in for experimentation

</div>

## Training Architecture

The Artifex training system follows a modular, composable architecture:

```mermaid
graph TB
    subgraph "Training Configuration"
        TC[TrainingConfig]
        OC[OptimizerConfig]
        SC[SchedulerConfig]

        TC -->|contains| OC
        TC -->|optional| SC
    end

    subgraph "Trainer"
        T[Trainer]
        TS[Optimizer state + step + rng]
        OPT[Optimizer]

        T -->|manages| TS
        T -->|uses| OPT
    end

    subgraph "Training Loop"
        STEP[train_step]
        VAL[validate_step]
        EPOCH[train_epoch]
        EVAL[evaluate]

        EPOCH -->|calls| STEP
        EPOCH -->|periodic| VAL
        EVAL -->|uses| VAL
    end

    subgraph "Persistence"
        CKPT[Checkpointing]
        LOG[Logging]
        METRICS[MetricsLogger]

        T -->|saves| CKPT
        T -->|writes| LOG
        T -->|tracks| METRICS
    end

    TC -->|configures| T
    T -->|executes| EPOCH
    STEP -->|updates| TS
    CKPT -->|saves| TS
```

## Core Components

### 1. Trainer

The `Trainer` class is the central component for training generative models:

```python
from artifex.generative_models.training import Trainer
from artifex.generative_models.core.configuration import (
    TrainingConfig,
    OptimizerConfig,
)

# Create optimizer configuration
optimizer_config = OptimizerConfig(
    name="adam_optimizer",
    optimizer_type="adam",
    learning_rate=1e-3,
    gradient_clip_norm=1.0,
)

# Create training configuration
training_config = TrainingConfig(
    name="vae_training",
    batch_size=128,
    num_epochs=100,
    optimizer=optimizer_config,
    save_frequency=1000,
    log_frequency=100,
)

# Generic Trainer executes an explicit task objective.
loss_fn = task_loss_fn

# Initialize trainer
trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
    train_data_loader=train_loader,
    val_data_loader=val_loader,
    workdir="./experiments/vae",
)
```

**Key Features:**

- **Type-Safe Configuration**: Uses frozen dataclass configuration with validation
- **Automatic Setup**: Handles optimizer initialization, state management, and checkpointing
- **Flexible Training**: Supports custom loss functions and training loops
- **Built-in Logging**: Integrates with Artifex's logging system and external trackers
- **Checkpointing**: Automatic saving and loading of training state

### 2. Trainer Runtime State

`Trainer` keeps the optimizer state, RNG key, and current step internally.
Those runtime details are not exposed as a public `TrainingState` type.

What remains public is the execution surface:

- `train_step(batch)`
- `validate_step(batch)`
- `train_epoch()`
- `train(train_data, num_epochs, batch_size, val_data=None, val_interval=...)`
- `evaluate(data, batch_size)`
- `save_checkpoint(path=None)`
- `load_checkpoint(path)`

### 3. Configuration System

Artifex uses a unified, type-safe configuration system built on frozen dataclasses:

```python
from artifex.configs import (
    TrainingConfig,
    OptimizerConfig,
    SchedulerConfig,
)

# Optimizer configuration
optimizer = OptimizerConfig(
    name="adamw_optimizer",
    optimizer_type="adamw",
    learning_rate=3e-4,
    weight_decay=0.01,
    beta1=0.9,
    beta2=0.999,
)

# Learning rate scheduler
scheduler = SchedulerConfig(
    name="cosine_scheduler",
    scheduler_type="cosine",
    warmup_steps=1000,
    cycle_length=10000,
    min_lr_ratio=0.1,
)

# Complete training configuration
training_config = TrainingConfig(
    name="diffusion_training",
    batch_size=64,
    num_epochs=200,
    optimizer=optimizer,
    scheduler=scheduler,
    gradient_clip_norm=1.0,
    save_frequency=5000,
)
```

**Advantages:**

- **Type Safety**: dataclass validation runs at construction time
- **IDE Support**: Full autocompletion and type checking
- **Serialization**: Easy YAML/JSON save/load
- **Validation**: Built-in constraints and custom validators
- **Documentation**: Self-documenting with field descriptions

See [Configuration Guide](configuration.md) for complete details.

## Training Loop Mechanics

### Basic Training Flow

```mermaid
sequenceDiagram
    participant User
    participant Trainer
    participant Model
    participant Optimizer
    participant Storage

    User->>Trainer: trainer.train_epoch()

    loop For each batch
        Trainer->>Model: compute loss
        Model-->>Trainer: loss + metrics
        Trainer->>Trainer: compute gradients
        Trainer->>Optimizer: update parameters
        Optimizer-->>Trainer: new parameters

        alt Step % save_frequency == 0
            Trainer->>Storage: save checkpoint
        end

        alt Step % log_frequency == 0
            Trainer->>Storage: log metrics
        end
    end

    Trainer-->>User: epoch metrics
```

### Training Step

The core training step is JIT-compiled for performance:

```python
def _train_step(state, batch, objective_fn):
    """Single training step (JIT-compiled)."""
    rng, step_rng = jax.random.split(state["rng"])

    # Define loss function
    def loss_fn(model):
        loss, metrics = objective_fn(model, batch, step_rng)
        return loss, metrics

    # Compute gradients
    (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state["model"])

    # Update parameters
    updates, opt_state = optimizer.update(
        grads, state["opt_state"], state["params"]
    )
    params = optax.apply_updates(state["params"], updates)

    # Create new state
    new_state = {
        "step": state["step"] + 1,
        "params": params,
        "opt_state": opt_state,
        "rng": rng,
    }

    return new_state, metrics
```

**Key Points:**

1. **Functional Style**: Pure function with immutable updates
2. **JIT Compilation**: Compiled once, runs fast
3. **RNG Splitting**: Proper random number handling
4. **Gradient Computation**: Uses `jax.value_and_grad` for efficiency
5. **State Updates**: Returns new state (immutable)

### Validation Step

Validation uses the same loss function without updates:

```python
def _validate_step(state, batch):
    """Single validation step."""
    _, val_rng = jax.random.split(state["rng"])

    # Compute validation loss (no gradients)
    loss, metrics = objective_fn(state["model"], batch, val_rng)
    metrics["loss"] = loss

    return metrics
```

### Epoch Training

An epoch iterates over the loader until it is exhausted; `train_epoch(steps=n)` stops after
`n` batches instead. This is what `Trainer.train_epoch` does:

```python
def train_epoch(trainer, steps=None):
    """Train for one epoch."""
    data_iter = trainer.train_data_loader(trainer.training_config.batch_size)
    epoch_metrics = []

    for batch in itertools.islice(data_iter, steps):
        metrics = trainer.train_step(batch)
        epoch_metrics.append(metrics)

        # Periodic checkpointing
        if trainer.step % trainer.training_config.save_frequency == 0:
            trainer.save_checkpoint()

    # Average metrics
    avg_metrics = {
        key: sum(m[key] for m in epoch_metrics) / len(epoch_metrics)
        for key in epoch_metrics[0].keys()
        if key != "step"
    }

    return avg_metrics
```

`Trainer.train`, which builds its own datarax pipeline over in-memory data, drops the
epoch's ragged final batch (PyTorch's rule), records the batches per epoch in
`trainer.steps_per_epoch`, and gives a schedule whose horizon is not configured (`total_steps`
for linear, polynomial and one-cycle schedules, `cycle_length` for cosine) the run's length,
`num_epochs` times that count. `Trainer.evaluate` keeps the final batch and averages over the
real records only.

## Checkpointing

### Automatic Checkpointing

Checkpoints are automatically saved during training:

```python
# Configure checkpointing
training_config = TrainingConfig(
    name="my_training",
    batch_size=32,
    num_epochs=100,
    optimizer=optimizer_config,
    checkpoint_dir="./checkpoints",
    save_frequency=1000,  # Save every 1000 steps
    max_checkpoints=5,    # Keep last 5 checkpoints
)

loss_fn = task_loss_fn

trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
)

# Training automatically saves checkpoints
trainer.train_epoch()
```

### Manual Checkpointing

Save and load checkpoints manually:

```python
# Save a checkpoint under the current step, in trainer.checkpoint_dir
trainer.save_checkpoint()

# Load the latest checkpoint (or a specific step)
trainer.load_checkpoint()
trainer.load_checkpoint(step=5000)

# Resume training
trainer.train_epoch()  # Continues from loaded state
```

### Checkpoint Contents

Each checkpoint is written through substrax's `OrbaxCheckpointStore` and carries
the complete training state as four named items, with the step, the producer
and the library versions in its metadata record:

```python
{
    "model": nnx.State(...),      # Model state
    "optimizer": (...),           # Optimizer state
    "rng": Array(...),            # RNG key
    "extensions": {...},          # Every extension's state
}
```

**Best Practices:**

- Save checkpoints to fast storage (SSD) for quick I/O
- Use `max_checkpoints` to limit disk usage
- Save best model separately based on validation metrics
- Checkpoints are addressed by step; keep the step in your run notes
- Test checkpoint loading before long training runs

## Logging and Monitoring

### Built-in Logging

Artifex includes structured logging:

```python
from flax import nnx

from artifex.benchmarks.metrics.image import create_fid_metric
from artifex.benchmarks.metrics.precision_recall import create_precision_recall_metric
from artifex.generative_models.utils.logging import FileLogger, MetricsLogger

# Create loggers; the metrics take the feature extractor you evaluate with
rngs = nnx.Rngs(0)
logger = FileLogger(name="training_logger", log_dir="./logs")
metrics_logger = MetricsLogger(
    logger=logger,
    metrics={
        "fid": create_fid_metric(rngs, feature_extractor=feature_extractor),
        "precision_recall": create_precision_recall_metric(rngs, feature_extractor=feature_extractor),
    },
)
loss_fn = task_loss_fn

# Initialize trainer with loggers
trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
    logger=logger,
    metrics_logger=metrics_logger,
)

# Logs are written automatically during training
trainer.train_epoch()
```

### Custom Logging Callbacks

Implement custom logging with callbacks:

```python
def custom_log_callback(step, metrics, prefix="train"):
    """Custom logging function."""
    print(f"[{prefix}] Step {step}: Loss = {metrics['loss']:.4f}")

    # Log to external system (e.g., wandb, tensorboard)
    if wandb_enabled:
        wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=step)

loss_fn = task_loss_fn

trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
    log_callback=custom_log_callback,
)
```

### Metrics Tracking

The trainer automatically tracks:

- **Training Loss**: Loss value for each batch
- **Validation Loss**: Periodic validation metrics
- **Learning Rate**: Current learning rate (with schedulers)
- **Gradient Norms**: L2 norm of gradients
- **Model-Specific Metrics**: KL divergence, reconstruction loss, etc.

Example metrics access:

```python
# Train for an epoch
metrics = trainer.train_epoch()

print(f"Epoch loss: {metrics['loss']:.4f}")

# Access training history
for step, metric in enumerate(trainer.train_metrics):
    print(f"Step {step}: {metric['loss']:.4f}")

# Validation metrics
val_metrics = trainer.evaluate(val_data, batch_size=64)
print(f"Validation loss: {val_metrics['loss']:.4f}")
```

## Optimizers

Artifex supports multiple optimizers through Optax:

### Available Optimizers

| Optimizer | Best For | Key Parameters |
|-----------|----------|----------------|
| **Adam** | General purpose, most models | `learning_rate`, `beta1`, `beta2` |
| **AdamW** | Transformers, weight decay needed | `learning_rate`, `weight_decay` |
| **SGD** | Large batch training, momentum | `learning_rate`, `momentum` |
| **RMSProp** | RNNs, non-stationary objectives | `learning_rate`, `momentum`, `eps` |
| **AdaGrad** | Sparse gradients, NLP | `learning_rate`, `eps` |

### Optimizer Configuration

```python
# Adam optimizer
adam_config = OptimizerConfig(
    name="adam",
    optimizer_type="adam",
    learning_rate=1e-3,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
)

# AdamW with weight decay
adamw_config = OptimizerConfig(
    name="adamw",
    optimizer_type="adamw",
    learning_rate=3e-4,
    weight_decay=0.01,
)

# SGD with momentum
sgd_config = OptimizerConfig(
    name="sgd",
    optimizer_type="sgd",
    learning_rate=0.1,
    momentum=0.9,
)
```

### Gradient Clipping

Prevent gradient explosion with clipping:

```python
# Clip by global norm (recommended)
optimizer_config = OptimizerConfig(
    name="clipped_adam",
    optimizer_type="adam",
    learning_rate=1e-3,
    gradient_clip_norm=1.0,  # Clip to norm of 1.0
)

# Clip by value
optimizer_config = OptimizerConfig(
    name="value_clipped_adam",
    optimizer_type="adam",
    learning_rate=1e-3,
    gradient_clip_value=0.5,  # Clip values to [-0.5, 0.5]
)
```

## Learning Rate Schedules

### Available Schedules

| Schedule | Description | Use Case |
|----------|-------------|----------|
| **Constant** | Fixed learning rate | Simple training, debugging |
| **Linear** | Linear decay | Short training runs |
| **Cosine** | Cosine annealing | Most deep learning (recommended) |
| **Exponential** | Exponential decay | Traditional ML |
| **Step** | Step-wise decay | Milestone-based training |
| **MultiStep** | Multiple milestones | Fine-grained control |

### Schedule Configuration

```python
# Cosine schedule with warmup (recommended)
cosine_schedule = SchedulerConfig(
    name="cosine_warmup",
    scheduler_type="cosine",
    warmup_steps=1000,
    cycle_length=50000,
    min_lr_ratio=0.1,  # End at 10% of initial LR
)

# Linear schedule
linear_schedule = SchedulerConfig(
    name="linear_decay",
    scheduler_type="linear",
    warmup_steps=500,
    total_steps=10000,
    min_lr_ratio=0.0,  # Decay to 0
)

# Step schedule
step_schedule = SchedulerConfig(
    name="step_decay",
    scheduler_type="step",
    step_size=5000,  # Decay every 5000 steps
    gamma=0.1,       # Multiply LR by 0.1
)

# MultiStep schedule
multistep_schedule = SchedulerConfig(
    name="multistep",
    scheduler_type="multistep",
    milestones=(10000, 20000, 30000),
    gamma=0.1,
)
```

### Schedule Visualization

```python
import matplotlib.pyplot as plt
import numpy as np

def visualize_schedule(scheduler_config, base_lr=1e-3, total_steps=10000):
    """Visualize learning rate schedule."""
    schedule = create_schedule(scheduler_config, base_lr)
    steps = np.arange(total_steps)
    lrs = [schedule(step) for step in steps]

    plt.figure(figsize=(10, 4))
    plt.plot(steps, lrs)
    plt.xlabel("Step")
    plt.ylabel("Learning Rate")
    plt.title(f"{scheduler_config.scheduler_type} Schedule")
    plt.grid(True)
    plt.show()

# Visualize cosine schedule
visualize_schedule(cosine_schedule)
```

## Evaluation

Evaluate your trained model with validation data and modality-specific metrics:

```python
# Basic validation during training
val_metrics = trainer.evaluate(val_data, batch_size=128)
print(f"Validation loss: {val_metrics['loss']:.4f}")

# Model-specific metrics
if hasattr(model, 'reconstruction_loss'):
    print(f"Reconstruction loss: {val_metrics['reconstruction_loss']:.4f}")
    print(f"KL divergence: {val_metrics['kl_loss']:.4f}")
```

For complete evaluation with FID, Inception Score, and other metrics, see the [Benchmarks documentation](../../benchmarks/index.md).

## Complete Training Example

Here's a complete training workflow:

```python
from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    VAEConfig,
)
from artifex.generative_models.factory import create_model
from artifex.generative_models.training import Trainer
from flax import nnx

# 1. Create model configuration
encoder_config = EncoderConfig(
    name="vae_encoder",
    input_shape=(28, 28, 1),
    latent_dim=64,
    hidden_dims=(512, 256),
    activation="relu",
)
decoder_config = DecoderConfig(
    name="vae_decoder",
    latent_dim=64,
    output_shape=(28, 28, 1),
    hidden_dims=(256, 512),
    activation="relu",
)
model_config = VAEConfig(
    name="vae_mnist",
    encoder=encoder_config,
    decoder=decoder_config,
    kl_weight=1.0,
)

# 2. Initialize model
rngs = nnx.Rngs(42)
model = create_model(config=model_config, rngs=rngs)

# 3. Configure optimizer
optimizer_config = OptimizerConfig(
    name="adamw",
    optimizer_type="adamw",
    learning_rate=3e-4,
    weight_decay=0.01,
    gradient_clip_norm=1.0,
)

# 4. Configure learning rate schedule
scheduler_config = SchedulerConfig(
    name="cosine_warmup",
    scheduler_type="cosine",
    warmup_steps=1000,
    cycle_length=50000,
    min_lr_ratio=0.1,
)

# 5. Create training configuration
training_config = TrainingConfig(
    name="vae_training",
    batch_size=128,
    num_epochs=100,
    optimizer=optimizer_config,
    scheduler=scheduler_config,
    save_frequency=5000,
    log_frequency=100,
    checkpoint_dir="./checkpoints/vae",
)

loss_fn = task_loss_fn
best_val_loss = float("inf")

# 6. Initialize trainer
trainer = Trainer(
    model=model,
    training_config=training_config,
    loss_fn=loss_fn,
    train_data_loader=train_loader,
    val_data_loader=val_loader,
    workdir="./experiments/vae",
)

# 7. Train
for epoch in range(training_config.num_epochs):
    # Train epoch
    train_metrics = trainer.train_epoch()
    print(f"Epoch {epoch + 1}: Train Loss = {train_metrics['loss']:.4f}")

    # Validate
    val_metrics = trainer.evaluate(val_data, batch_size=128)
    print(f"Epoch {epoch + 1}: Val Loss = {val_metrics['loss']:.4f}")

    # Save best model
    if val_metrics['loss'] < best_val_loss:
        best_val_loss = val_metrics['loss']
        trainer.save_checkpoint()

# 8. Use the model's generation surface after training
samples = model.generate(n_samples=16)
```

## Key Design Principles

### 1. Functional Programming

The training system uses functional programming principles:

- **Immutable Updates**: States are never modified in-place
- **Pure Functions**: Training steps are deterministic
- **JAX Transformations**: Compatible with jit, grad, vmap, pmap

```python
# Immutable state updates
new_state = {**old_state, "step": old_state["step"] + 1}

# Pure function (same inputs → same outputs)
@jax.jit
def train_step(state, batch):
    # No side effects
    return new_state, metrics
```

### 2. Type Safety

All configurations use typed dataclass validation for type safety:

```python
# Type-safe configuration
config = TrainingConfig(
    name="my_training",
    batch_size=32,        # int: validated
    num_epochs=100,       # int: validated
    optimizer=opt_config, # OptimizerConfig: validated
)

# Invalid configuration raises error at creation
try:
    bad_config = TrainingConfig(
        name="bad",
        batch_size="invalid",  # TypeError: not an int
        optimizer=opt_config,
    )
except (TypeError, ValueError) as e:
    print(e)
```

### 3. Composability

Components are designed to be composable:

```python
# Compose optimizer with gradient clipping
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(learning_rate=1e-3),
)

# Compose learning rate schedules
schedule = optax.join_schedules(
    schedules=[warmup_schedule, cosine_schedule],
    boundaries=[warmup_steps],
)

# Compose training callbacks
def composed_callback(step, metrics, prefix="train"):
    log_to_file(step, metrics, prefix)
    log_to_wandb(step, metrics, prefix)
    update_progress_bar(step, metrics)
```

### 4. JAX-First Design

Leverages JAX for performance and scalability:

- **JIT Compilation**: Training steps are JIT-compiled
- **Automatic Differentiation**: Gradients computed with `jax.grad`
- **Device Agnostic**: Runs on CPU, GPU, or TPU
- **Parallelization**: Ready for data and model parallelism

## Summary

The Artifex training system provides:

- ✅ **Type-Safe Configuration**: Frozen dataclass-based with validation
- ✅ **Flexible Training**: Custom loops, optimizers, and schedules
- ✅ **Research-Ready Features**: Checkpointing, logging, monitoring
- ✅ **High Performance**: JIT compilation and JAX optimizations
- ✅ **Easy to Use**: Simple API with sensible defaults
- ✅ **Well-Tested**: Complete test coverage

## Next Steps

<div class="grid cards" markdown>

- :material-book-open-variant: **[Training Guide](training-guide.md)**

    ---

    Practical guide with examples for common training scenarios

- :material-cog-outline: **[Configuration Guide](configuration.md)**

    ---

    Deep dive into the configuration system and best practices

- :material-api: **[Trainer API](../../api/training/trainer.md)**

    ---

    Complete API reference for the Trainer class

</div>

---

*Continue to the [Training Guide](training-guide.md) for practical examples and advanced patterns.*
