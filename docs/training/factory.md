# Training Factories

**Status:** `Supported runtime training surface`

**Modules:** `artifex.generative_models.training.optimizers.factory`, `artifex.generative_models.training.schedulers.factory`

**Sources:** `src/artifex/generative_models/training/optimizers/factory.py`, `src/artifex/generative_models/training/schedulers/factory.py`

Artifex owns one shared optimizer factory and one shared scheduler factory. The public contract is typed: pass `OptimizerConfig` and `SchedulerConfig`, then feed the resulting Optax objects into `Trainer` or a family-specific loop. The optimizer itself is built by `substrax.optim`: the factory maps `OptimizerConfig` onto substrax's specification, with the schedule as the optimizer's learning rate.

## Optimizer Factory

```python
from artifex.generative_models.core.configuration import OptimizerConfig
from artifex.generative_models.training import create_optimizer

optimizer = create_optimizer(
    model,
    OptimizerConfig(
        name="adamw",
        optimizer_type="adamw",
        learning_rate=1e-3,
        weight_decay=0.01,
    ),
)
```

Supported optimizer types today: `adam`, `adamw`, `sgd`, `rmsprop`, `adagrad`, `lamb`, `radam`, and `nadam`. A weight decay is accepted on `adamw` and `lamb` only, and `momentum` reaches `sgd` and `rmsprop`.

## Scheduler Factory

```python
from artifex.generative_models.core.configuration import SchedulerConfig
from artifex.generative_models.training import create_scheduler

scheduler = create_scheduler(
    SchedulerConfig(
        name="cosine",
        scheduler_type="cosine",
        warmup_steps=1_000,
        cycle_length=100_000,
        min_lr_ratio=0.1,
    ),
    base_lr=1e-3,
)
```

| `scheduler_type` | Learning rate | Settings |
| --- | --- | --- |
| `constant`, `none` | The base rate | |
| `linear` | Falls in a straight line | `total_steps` |
| `polynomial` | Falls with the remaining fraction of the run raised to `power` | `total_steps`, `power` |
| `cosine` | Falls along half a cosine period | `cycle_length` |
| `exponential` | Is multiplied by `decay_rate` over every `decay_steps` steps, smoothly | `decay_steps`, `decay_rate` |
| `step` | Is multiplied by `gamma` at once, every `step_size` steps | `step_size`, `gamma` |
| `multistep` | Is multiplied by `gamma` at each milestone | `milestones`, `gamma` |
| `cyclic` | Rises and falls in a straight line, once per cycle | `cycle_length` |
| `one_cycle` | Rises for 30% of the run, falls along a cosine for 60%, then falls to a tenth of the lowest rate | `total_steps` |

`min_lr_ratio` sets the lowest rate as a fraction of the base rate. `constant` ignores it.

With `warmup_steps`, the rate first rises in a straight line from zero to the base rate, and the schedule starts after it. `total_steps`, `milestones` and the cosine schedule's `cycle_length` count from the start of the run, so they include the warmup. `cyclic` and `one_cycle` start at the lowest rate and rise by themselves, so they refuse `warmup_steps`.

The `Trainer` fills in `total_steps`, or the cosine schedule's `cycle_length`, from the length of the run when you leave it out.

## Shared Trainer Integration

```python
from artifex.generative_models.core.configuration import (
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)
from artifex.generative_models.training import Trainer, create_optimizer, create_scheduler

optimizer_config = OptimizerConfig(
    name="adamw",
    optimizer_type="adamw",
    learning_rate=1e-3,
    weight_decay=0.01,
)
scheduler_config = SchedulerConfig(
    name="cosine",
    scheduler_type="cosine",
    warmup_steps=1_000,
    cycle_length=100_000,
    min_lr_ratio=0.1,
)
training_config = TrainingConfig(
    name="factory-demo",
    optimizer=optimizer_config,
    scheduler=scheduler_config,
    batch_size=32,
    num_epochs=10,
)

scheduler = create_scheduler(
    SchedulerConfig(
        name="cosine",
        scheduler_type="cosine",
        warmup_steps=1_000,
        cycle_length=100_000,
        min_lr_ratio=0.1,
    ),
    base_lr=optimizer_config.learning_rate,
)
optimizer = create_optimizer(
    model,
    OptimizerConfig(
        name="adamw",
        optimizer_type="adamw",
        learning_rate=1e-3,
        weight_decay=0.01,
    ),
    schedule=scheduler,
)

trainer = Trainer(
    model=model,
    training_config=training_config,
    optimizer=optimizer,
    loss_fn=loss_fn,
)
```

Standalone pages like `adamw.md`, `cosine.md`, and `scheduler.md` stay in the coming-soon bucket because Artifex does not ship those as standalone runtime training modules today.
