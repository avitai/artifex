# Energy Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.trainers.energy_trainer`

**Source:** `src/artifex/generative_models/training/trainers/energy_trainer.py`

`EnergyTrainer` trains an energy function with contrastive divergence or denoising
score matching.

The model is a module whose call returns one energy per sample, such as
`MLPEnergyFunction` or `CNNEnergyFunction`. `EBM` and `DeepEBM` return a dictionary of
outputs, which the trainer does not accept. Train them with the loop of the
[EBM guide](../user-guide/models/ebm-guide.md#basic-training-loop).

## Quick Start

```python
import jax
import optax
from flax import nnx

from artifex.generative_models.models.energy import MLPEnergyFunction
from artifex.generative_models.training.trainers import (
    EnergyTrainer,
    EnergyTrainingConfig,
)

model = MLPEnergyFunction([64, 64], input_dim=2, rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
trainer = EnergyTrainer(EnergyTrainingConfig(training_method="cd", mcmc_steps=20))

data_key, step_key = jax.random.split(jax.random.key(0))
batch = {"data": jax.random.normal(data_key, (128, 2))}
loss, metrics = trainer.train_step(model, optimizer, batch, step_key)
```

## Configuration

::: artifex.generative_models.training.trainers.energy_trainer.EnergyTrainingConfig
    options:
      show_root_heading: true
      members_order: source

### Runtime-Active Fields

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training_method` | `"cd"` | One of `cd`, `pcd`, or `score_matching` |
| `mcmc_steps` | `20` | Number of Langevin updates for negative samples |
| `step_size` | `0.01` | Langevin step size |
| `noise_scale` | `0.005` | Factor of the noise, on top of `sqrt(step_size)` |
| `gradient_clipping` | `1.0` | Bound `c` on the norm of each sample's input gradient. A norm `n` below `c` is also scaled, by `n / c` |
| `replay_buffer_size` | `10000` | Replay-buffer capacity for `pcd` |
| `replay_buffer_init_prob` | `0.95` | Probability of drawing PCD starts from the replay buffer |
| `energy_regularization` | `0.0` | Optional energy-value penalty |
| `gradient_penalty_weight` | `0.0` | Optional gradient penalty weight |

## Langevin Sampling

The negative samples come from Langevin dynamics:

```python
negatives = trainer.run_mcmc_chain(model, batch["data"], step_key, num_steps=20)
```

A step is `x - step_size / 2 * gradient + sqrt(step_size) * noise_scale * noise`, with the
gradient scaled as in the table above. Where that scaling is inactive, the chain samples
the model's own distribution for `noise_scale=1.0` and small steps.

The trainer does not expose alternate sampler families in its public config.

## Training Methods

### Contrastive Divergence

```python
EnergyTrainingConfig(training_method="cd", mcmc_steps=20)
```

### Persistent Contrastive Divergence

`training_method="pcd"` does not keep its chains: a step that is not compiled raises an
error from the second call on, and a compiled step does not update the replay buffer. Use the
loop of the [EBM guide](../user-guide/models/ebm-guide.md#basic-training-loop), which keeps its
chains in the model's sample buffer.

### Score Matching

```python
EnergyTrainingConfig(training_method="score_matching")
```

## API Reference

::: artifex.generative_models.training.trainers.energy_trainer.EnergyTrainer
    options:
      show_root_heading: true
      members_order: source

## Related Documentation

- [Training Systems](index.md)
- [Energy Models](../user-guide/models/ebm-guide.md)
