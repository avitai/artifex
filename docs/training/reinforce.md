# REINFORCE Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.rl.reinforce`

**Source:** `src/artifex/generative_models/training/rl/reinforce.py`

`REINFORCETrainer` trains over typed autoregressive rollout batches rather than
ad-hoc dictionaries.

## Quick Start

```python
from flax import nnx
import jax.numpy as jnp
import optax

from artifex.generative_models.training import REINFORCEConfig, REINFORCETrainer
from artifex.generative_models.training.rl import (
    GeneratedBatch,
    GeneratedSequenceBatch,
    SequenceRolloutBatch,
)


class PolicyModel(nnx.Module):
    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8, *, rngs: nnx.Rngs) -> None:
        self.embed = nnx.Embed(vocab_size, hidden_dim, rngs=rngs)
        self.head = nnx.Linear(hidden_dim, vocab_size, rngs=rngs)

    def __call__(self, tokens: jnp.ndarray) -> jnp.ndarray:
        return self.head(self.embed(tokens))


model = PolicyModel(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
trainer = REINFORCETrainer(model, optimizer, REINFORCEConfig(entropy_coeff=0.01))

token_sequences = jnp.arange(12, dtype=jnp.int32).reshape(2, 6) % 16
sequence_rewards = jnp.array([1.0, -0.5], dtype=jnp.float32)
response_mask = jnp.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]] * 2, dtype=jnp.float32)
token_rewards = jnp.array([[0.0, 0.0, 0.25, 0.25, 0.5]] * 2, dtype=jnp.float32)

sequence_batch = GeneratedSequenceBatch(
    generation=GeneratedBatch(
        outputs=token_sequences,
        rewards=sequence_rewards,
    ),
    response_mask=response_mask,
)
rollout = SequenceRolloutBatch(
    sequence_batch=sequence_batch,
    token_rewards=token_rewards,
)

loss, metrics = trainer.train_step(rollout)
```

## Typed Batch Contract

`REINFORCETrainer` consumes `SequenceRolloutBatch`:

- `GeneratedBatch` stores the generated outputs and optional sequence rewards
- `GeneratedSequenceBatch` adds token-aligned masks for prompt/response splits
- `SequenceRolloutBatch` carries rollout-specific tensors such as
  `token_rewards`, `returns`, `advantages`, and `old_log_probs`

If `returns` are absent, the trainer derives them from `token_rewards` or from
terminal `sequence_rewards`.

## Configuration

::: artifex.generative_models.training.rl.configs.REINFORCEConfig
    options:
      show_root_heading: true
      members_order: source

## API Reference

::: artifex.generative_models.training.rl.reinforce.REINFORCETrainer
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.rl.types.SequenceRolloutBatch
    options:
      show_root_heading: true
      members_order: source

## Related Documentation

- [PPO Trainer](ppo.md)
- [GRPO Trainer](grpo.md)
- [RL Training Guide](../user-guide/training/rl-training.md)
