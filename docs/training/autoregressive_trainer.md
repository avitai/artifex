# Autoregressive Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.trainers.autoregressive_trainer`

**Source:** `src/artifex/generative_models/training/trainers/autoregressive_trainer.py`

`AutoregressiveTrainer` trains a model to predict the next token, with teacher forcing, scheduled
sampling, label smoothing and padding. The caller owns the model, the optimizer and the loop.

## Quick start

```python
import jax
import optax
from flax import nnx

from artifex.generative_models.core.configuration.autoregressive_config import (
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.models.autoregressive import TransformerAutoregressiveModel
from artifex.generative_models.training.trainers import (
    AutoregressiveTrainer,
    AutoregressiveTrainingConfig,
)

model = TransformerAutoregressiveModel(
    TransformerConfig(
        name="text",
        vocab_size=64,
        sequence_length=16,
        num_layers=1,
        network=TransformerNetworkConfig(
            name="network", hidden_dims=(32,), activation="gelu", embed_dim=32, num_heads=4
        ),
    ),
    rngs=nnx.Rngs(0),
)
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
trainer = AutoregressiveTrainer(
    AutoregressiveTrainingConfig(label_smoothing=0.1, pad_token_id=0)
)
batch = {"input_ids": jax.random.randint(jax.random.key(1), (4, 16), 1, 64)}

train_step = nnx.jit(AutoregressiveTrainer.train_step)
loss, metrics = train_step(trainer, model, optimizer, batch, step=10, key=jax.random.key(0))
```

The compiled step takes the trainer as its first argument. State held by an extension of the
trainer is then updated with the model's.

## The model it expects

The trainer calls `model(tokens, mask=mask, rngs=rngs)` and reads `logits` from the returned dict,
where `logits[:, t]` predicts token `t + 1`. `mask` marks the real tokens, shape
`(batch, length)`, and is `None` without a `pad_token_id`. The model applies the causal rule itself.
Without a `key`, `rngs` is `None`.

## Scheduled sampling

Teacher forcing gives the model the true previous tokens, which it does not have when it generates.
Scheduled sampling ([Bengio et al., 2015](https://arxiv.org/abs/1506.03099)) replaces a growing
share of them by the model's own:

```python
sampled = AutoregressiveTrainer(
    AutoregressiveTrainingConfig(
        scheduled_sampling="linear",
        sampling_warmup_steps=100,
        sampling_decay_steps=1_000,
        min_teacher_forcing_prob=0.5,
    )
)
loss, metrics = train_step(sampled, model, optimizer, batch, step=600, key=jax.random.key(1))
```

`"exponential"` and `"inverse_sigmoid"` take their rate from `sampling_decay_rate`, which has no
default. Scheduled sampling needs a `key` and adds one forward pass to each step, which draws a
token for every position from the true previous tokens
([Duckworth et al., 2019](https://arxiv.org/abs/1906.04331)). With `use_teacher_forcing=False`,
every input token after the first is such a drawn token.

## Extensions

`AutoregressiveTrainer(config, extensions=...)` adds the weighted loss of each extension, reported
under its name. See the [extensions guide](../guides/extensions.md).

## Padding mask

`create_padding_mask(tokens, pad_token_id)` returns the mask the trainer gives the model, `True`
at real tokens.
