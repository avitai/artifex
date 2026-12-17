# Training Factories

**Status:** `Supported runtime training surface`

**Modules:** `artifex.generative_models.training.optimizers.factory`, `artifex.generative_models.training.schedulers.factory`

**Sources:** `src/artifex/generative_models/training/optimizers/factory.py`, `src/artifex/generative_models/training/schedulers/factory.py`

`create_optimizer` builds an Optax transformation from an `OptimizerConfig`, and `create_scheduler` builds a learning-rate schedule from a `SchedulerConfig`. `Trainer` calls both for you. Call them yourself in a training loop of your own.

## Optimizer Factory

```python
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig
from artifex.generative_models.training import create_optimizer

model = nnx.Linear(8, 8, rngs=nnx.Rngs(0))
transformation = create_optimizer(
    model,
    OptimizerConfig(
        name="adamw",
        optimizer_type="adamw",
        learning_rate=1e-3,
        weight_decay=0.01,
    ),
)
```

The factory maps the config onto the optimizer specification of `substrax.optim`, which builds the transformation. The model is needed because the transformation reads its parameter tree.

The optimizer types are `adam`, `adamw`, `sgd`, `rmsprop`, `adagrad`, `lamb`, `radam`, and `nadam`. A weight decay is accepted on `adamw` and `lamb` only, and `momentum` reaches `sgd` and `rmsprop`.

## Scheduler Factory

```python
from artifex.generative_models.core.configuration import SchedulerConfig
from artifex.generative_models.training import create_scheduler

schedule = create_scheduler(
    SchedulerConfig(
        name="cosine",
        scheduler_type="cosine",
        warmup_steps=20,
        cycle_length=500,
        min_lr_ratio=0.1,
    ),
    base_lr=1e-2,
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

## In a Training Loop

Pass the schedule to `create_optimizer`, where it replaces the configured learning rate, and wrap the result in `nnx.Optimizer`:

```python
import jax

optimizer = nnx.Optimizer(
    model,
    create_optimizer(
        model,
        OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
        schedule=schedule,
    ),
    wrt=nnx.Param,
)


@nnx.jit
def train_step(model, optimizer, batch):
    """Take one gradient step on the squared reconstruction error."""
    loss, gradients = nnx.value_and_grad(lambda m: ((m(batch) - batch) ** 2).mean())(model)
    optimizer.update(model, gradients)
    return loss


for key in jax.random.split(jax.random.key(1), 500):
    loss = train_step(model, optimizer, jax.random.normal(key, (32, 8)))
print(f"Loss after 500 steps: {loss:.1e}")
```

`Trainer` does this from the `optimizer` and `scheduler` fields of its `TrainingConfig`, see [Training Systems](index.md#shared-trainer). Its `optimizer` argument takes any Optax transformation in place of the configured one. The schedule is then part of that transformation, and the trainer does not use the `scheduler` field.

Standalone pages like `adamw.md`, `cosine.md`, and `scheduler.md` describe planned modules that artifex does not have yet.
