# GRPO Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.rl.grpo`

**Source:** `src/artifex/generative_models/training/rl/grpo.py`

`GRPOTrainer` consumes grouped typed rollout batches. The runtime expects
prompt-group structure to be explicit through `GroupRolloutBatch`.

## Quick Start

```python
from flax import nnx
import jax.numpy as jnp
import optax

from artifex.generative_models.training import GRPOConfig, GRPOTrainer
from artifex.generative_models.training.rl import (
    GeneratedBatch,
    GeneratedSequenceBatch,
    GroupRolloutBatch,
    SequenceRolloutBatch,
)


class PolicyModel(nnx.Module):
    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8, *, rngs: nnx.Rngs) -> None:
        self.embed = nnx.Embed(vocab_size, hidden_dim, rngs=rngs)
        self.head = nnx.Linear(hidden_dim, vocab_size, rngs=rngs)

    def __call__(self, tokens: jnp.ndarray) -> jnp.ndarray:
        return self.head(self.embed(tokens))


model = PolicyModel(rngs=nnx.Rngs(0))
reference_model = PolicyModel(rngs=nnx.Rngs(1))
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)

trainer = GRPOTrainer(
    model,
    optimizer,
    GRPOConfig(num_generations=4, clip_param=0.2, beta=0.01),
    reference_model=reference_model,
)

token_sequences = jnp.arange(24, dtype=jnp.int32).reshape(4, 6) % 16
sequence_rewards = jnp.array([1.0, 0.5, -0.5, -1.0], dtype=jnp.float32)
response_mask = jnp.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]] * 4, dtype=jnp.float32)
old_log_probs = jnp.full((4, 5), -1.0, dtype=jnp.float32)

sequence_batch = GeneratedSequenceBatch(
    generation=GeneratedBatch(
        outputs=token_sequences,
        rewards=sequence_rewards,
    ),
    response_mask=response_mask,
)
rollout = SequenceRolloutBatch(
    sequence_batch=sequence_batch,
    old_log_probs=old_log_probs,
)
grouped_rollout = GroupRolloutBatch(
    rollout=rollout,
    group_size=4,
)

loss, metrics = trainer.train_step(grouped_rollout)
```

## Typed Batch Contract

`GRPOTrainer` expects:

- a `SequenceRolloutBatch` carrying `old_log_probs=`
- sequence-level rewards on the wrapped `GeneratedBatch` via `sequence_rewards=`
- a `GroupRolloutBatch` with explicit `group_size=`

When a `reference_model` is provided, KL regularization is computed from the
reference policy directly. Batch-level reference log probabilities are not part
of the public GRPO surface.

## Advantage Estimators (`grpo` and `drgrpo`)

`GRPOConfig.advantage_estimator` supports two within-group advantage estimators:

- **`"grpo"`** (default): standard z-score normalization $(r_i - \mu_G) / (\sigma_G + \epsilon)$ within each prompt/context group, paired with masked-token mean surrogate normalization (Shao et al., 2024).
- **`"drgrpo"`**: centered mean-subtracted group advantages $r_i - \mu_G$ without dividing by group standard deviation $\sigma_G$, paired on autoregressive sequences with fixed-horizon normalization $1 / (\text{batch\_size} \times L_{\max})$ (`GRPOConfig.max_horizon`, defaulting to the batch's padded width when `None`) rather than variable active-token counts, eliminating both variance-normalization and response-length biases (Liu et al., 2025, *Understanding R1-Zero-Like Training: A Critical Perspective*, `arXiv:2503.20783`).

## Iterative Flow-GRPO Post-Training

`GRPOTrainer` also trains continuous-time iterative generative policies such as `FlowMatchingModel` via `IterativeGenerationBatch`, `IterativePolicyAdapter`, and `FlowGRPOPolicyAdapter` (Liu et al., 2025, *Flow-GRPO: Training Flow Matching Models via Online RL*, `arXiv:2505.05470`):

- **`FlowGRPOPolicyAdapter`** (`artifex.generative_models.training.rl.FlowGRPOPolicyAdapter`) slices contiguous stochastic windows directly from the rollout's recorded `window_states` metadata and evaluates per-step Gaussian SDE transition `(mean, std)` parameters (`transition_mean_std`), log-densities (`transition_log_probs`), and closed-form Rao-Blackwellized Gaussian KL divergences (`transition_kl`, $\frac{1}{2}\text{mean}(((\mu_p - \mu_q)/\sigma_k)^2)$ via `gaussian_transition_kl`) on active stochastic rollout window steps via an unconditional `jax.lax.scan` over pure NNX state trees without per-step parameter copies. Because the Gaussian SDE transition variance $\sigma_k^2 = g_k^2 \Delta t_k$ depends only on schedule parameters rather than policy weights and iterative updates normalize over active stochastic steps, iterative GRPO requires `GRPOConfig(entropy_coeff=0.0, max_horizon=None)` and raises `ValueError` otherwise (and a KL weight $\beta_{\text{no-dt}}$ calibrated without $\Delta t_k$ in the variance denominator corresponds to `beta = beta_no_dt * dt`).
- **Reference model auto-binding & explicit loss signature**: passing `reference_model=` alongside `policy_adapter=FlowGRPOPolicyAdapter(model, ...)` automatically constructs a matching `FlowGRPOPolicyAdapter` via `policy_adapter.bind(reference_model)`, and `GRPOTrainer.create_loss_fn()` accepts `(model, batch, reference_model=None)` so `GRPOTrainer.train_step` and `@nnx.jit` callers pass `reference_model` explicitly without cross-trace closure state; passing a mismatched `reference_adapter` type raises `TypeError`.
- **Windowed SDE rollout utilities** (`artifex.generative_models.training.rl.flow_rollout`):
  - `validate_flow_sde_window(time_grid, sde_step_indices, *, noise_level=...)` verifies positivity of the score-corrected state coefficient $1 - a^2 \Delta t_k / (2(1 - \sigma_{\text{denom}, k}))$ (where $\sigma_{\text{denom}, 0} = \sigma_1 = 1 - \Delta t_0$ at $t_0 = 0$) before rollout, paired with runtime `substrax.control_flow.error_if` checking on traced grids under `jit`.
  - `FlowSDERolloutConfig`, `flow_sde_step_mean_std(...)`, `gaussian_transition_kl(...)`, and `rollout_flow_grpo_window(model, x_init, time_grid, *, rngs, config=...)` execute mixed deterministic-ODE / stochastic-SDE window rollouts under eager execution or `nnx.jit`.

```python
import jax
import jax.numpy as jnp
from flax import nnx
import optax

from artifex.generative_models.training.rl import (
    FlowGRPOPolicyAdapter,
    FlowSDERolloutConfig,
    GeneratedBatch,
    GRPOConfig,
    GRPOTrainer,
    GroupRolloutBatch,
    IterativeGenerationBatch,
    rollout_flow_grpo_window,
)


class FlowModel(nnx.Module):
    def __init__(self, dim: int = 4, *, rngs: nnx.Rngs) -> None:
        self.x_proj = nnx.Linear(dim, 8, rngs=rngs)
        self.t_proj = nnx.Linear(1, 8, rngs=rngs)
        self.out_proj = nnx.Linear(8, dim, rngs=rngs)

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        return self.out_proj(nnx.silu(self.x_proj(x) + self.t_proj(t[:, None])))


flow_model = FlowModel(rngs=nnx.Rngs(0))
frozen_flow_model = FlowModel(rngs=nnx.Rngs(1))
initial_noise = jax.random.normal(jax.random.key(2), (4, 4), dtype=jnp.float32)


def reward_fn(outputs: jax.Array) -> jax.Array:
    return -jnp.mean(outputs**2, axis=-1)


policy_adapter = FlowGRPOPolicyAdapter(
    flow_model,
    noise_level=0.7,
)
trainer = GRPOTrainer(
    flow_model,
    nnx.Optimizer(flow_model, optax.adam(1e-4), wrt=nnx.Param),
    GRPOConfig(
        num_generations=4,
        advantage_estimator="drgrpo",
        beta=0.01,
        entropy_coeff=0.0,
    ),
    reference_model=frozen_flow_model,
    policy_adapter=policy_adapter,
)

time_grid = jnp.linspace(0.0, 1.0, 11, dtype=jnp.float32)
iter_batch = rollout_flow_grpo_window(
    flow_model,
    initial_noise,
    time_grid,
    rngs=nnx.Rngs(default=jax.random.key(0)),
    config=FlowSDERolloutConfig(
        window_bounds=(0, 2),
        noise_level=0.7,
    ),
)
scored_iter = IterativeGenerationBatch(
    generation=GeneratedBatch(
        outputs=iter_batch.generation.outputs,
        conditioning=iter_batch.generation.conditioning,
        generation_metadata=iter_batch.generation.generation_metadata,
        rewards=reward_fn(iter_batch.generation.outputs),
    ),
    step_indices=iter_batch.step_indices,
    transition_log_probs=iter_batch.transition_log_probs,
    trajectory_mask=iter_batch.trajectory_mask,
)
grouped = GroupRolloutBatch(rollout=scored_iter, group_size=4)
loss, metrics = trainer.train_step(grouped)
```

## Configuration

::: artifex.generative_models.training.rl.configs.GRPOConfig
    options:
      show_root_heading: true
      members_order: source

## API Reference

::: artifex.generative_models.training.rl.grpo.GRPOTrainer
    options:
      show_root_heading: true
      members_order: source

::: artifex.generative_models.training.rl.types.GroupRolloutBatch
    options:
      show_root_heading: true
      members_order: source

## References

- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. `arXiv:2402.03300`.
- Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., & Lin, M. (2025). Understanding R1-Zero-Like Training: A Critical Perspective. `arXiv:2503.20783`.
- Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P., Zhang, D., & Ouyang, W. (2025). Flow-GRPO: Training Flow Matching Models via Online RL. `arXiv:2505.05470`.

## Related Documentation

- [PPO Trainer](ppo.md)
- [DPO Trainer](dpo.md)
- [RL Training Guide](../user-guide/training/rl-training.md)
