# PPO Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.rl.ppo`

**Source:** `src/artifex/generative_models/training/rl/ppo.py`

`PPOTrainer` operates on typed autoregressive rollout batches with explicit
old-policy log probabilities, returns, and advantages.

## Quick Start

```python
from flax import nnx
import jax.numpy as jnp
import optax

from artifex.generative_models.training import PPOConfig, PPOTrainer
from artifex.generative_models.training.rl import (
    GeneratedBatch,
    GeneratedSequenceBatch,
    SequenceRolloutBatch,
)


class ActorCriticModel(nnx.Module):
    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8, *, rngs: nnx.Rngs) -> None:
        self.embed = nnx.Embed(vocab_size, hidden_dim, rngs=rngs)
        self.actor = nnx.Linear(hidden_dim, vocab_size, rngs=rngs)
        self.critic = nnx.Linear(hidden_dim, 1, rngs=rngs)

    def __call__(self, tokens: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = nnx.relu(self.embed(tokens))
        return self.actor(h), self.critic(h).squeeze(-1)


model = ActorCriticModel(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(3e-4), wrt=nnx.Param)
trainer = PPOTrainer(model, optimizer, PPOConfig())

token_sequences = jnp.arange(12, dtype=jnp.int32).reshape(2, 6) % 16
response_mask = jnp.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]] * 2, dtype=jnp.float32)
old_log_probs = jnp.full((2, 5), -1.0, dtype=jnp.float32)
returns = jnp.ones((2, 5), dtype=jnp.float32)
advantages = jnp.array([[0.0, 0.5, 0.5, -0.5, -0.5]] * 2, dtype=jnp.float32)
dones = jnp.array([[0.0, 0.0, 0.0, 0.0, 1.0]] * 2, dtype=jnp.float32)

sequence_batch = GeneratedSequenceBatch(
    generation=GeneratedBatch(outputs=token_sequences),
    response_mask=response_mask,
)
rollout = SequenceRolloutBatch(
    sequence_batch=sequence_batch,
    old_log_probs=old_log_probs,
    returns=returns,
    advantages=advantages,
    dones=dones,
)

loss, metrics = trainer.train_step(rollout)
```

## Typed Batch Contract

`PPOTrainer` requires a `SequenceRolloutBatch` with:

- `old_log_probs=` aligned to `sequences[:, 1:]`
- `returns=` aligned to the same action-token layout
- `advantages=` aligned to the same action-token layout

The sequence wrapper comes from `GeneratedSequenceBatch`, which itself wraps the
generic `GeneratedBatch`.

## Configuration

::: artifex.generative_models.training.rl.configs.PPOConfig
    options:
      show_root_heading: true
      members_order: source

## API Reference

::: artifex.generative_models.training.rl.ppo.PPOTrainer
    options:
      show_root_heading: true
      members_order: source

## Related Documentation

- [REINFORCE Trainer](reinforce.md)
- [GRPO Trainer](grpo.md)
- [RL Training Guide](../user-guide/training/rl-training.md)
