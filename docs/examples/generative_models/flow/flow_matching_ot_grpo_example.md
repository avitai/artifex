# Flow Matching with Minibatch Optimal Transport and Flow-GRPO Post-Training

> Ran in 32.2 s on 1 gpu (NVIDIA GeForce RTX 4090) (python 3.12.14, jax 0.11.1, substrax 0.1.44, avitai-artifex 0.1.18), from [`examples/generative_models/flow/flow_matching_ot_grpo_example.py`](https://github.com/avitai/artifex/blob/main/examples/generative_models/flow/flow_matching_ot_grpo_example.py) ([notebook](https://github.com/avitai/artifex/blob/main/examples/generative_models/flow/flow_matching_ot_grpo_example.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/generative_models/flow/flow_matching_ot_grpo_example.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Tutorial |
| **Devices** | CPU-compatible |
| **Prerequisites** | Flax NNX modules, continuous-time flow matching, policy gradients |

## Overview

`FlowMatchingModel` integrates a continuous-time vector field `dx/dt = v(x, t)` from
Gaussian noise at `t = 0` to target data at `t = 1` using the shared PyTree steppers in
`artifex.generative_models.core.sampling.ode`. `FlowTrainer` supports mean-cost-normalized,
thresholded minibatch entropic optimal transport coupling (`coupling="sinkhorn"`,
`FlowTrainer.couple_source_noise`) to straighten conditional flow paths on the standard 2D
two-moons benchmark (Tong et al., 2024; Pooladian et al., 2023; Cuturi, 2013), and
`GRPOTrainer` with `FlowGRPOPolicyAdapter` post-trains the learned velocity field over a
sliced stochastic SDE window starting at `t = 0` (`FlowSDERolloutConfig`,
`rollout_flow_grpo_window`; Liu et al., 2025).

## Learning Goals

1. Compare independent vs thresholded Sinkhorn minibatch OT (`FlowTrainer.couple_source_noise`)
2. Pretrain `FlowMatchingModel` with `FlowTrainer` and evaluate exact ODE `log_prob`
3. Verify the index-0 Flow-GRPO SDE kernel and Dr.GRPO + Gaussian KL loss, then post-train

## Setup


```python
import math

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from artifex.generative_models.core.configuration import FlowMatchingConfig
from artifex.generative_models.models.flow import FlowLogProbConfig, FlowMatchingModel
from artifex.generative_models.training.rl import (
    flow_sde_step_mean_std,
    FlowGRPOPolicyAdapter,
    FlowSDERolloutConfig,
    GeneratedBatch,
    GroupRolloutBatch,
    GRPOConfig,
    GRPOTrainer,
    IterativeGenerationBatch,
    rollout_flow_grpo_window,
    validate_flow_sde_window,
)
from artifex.generative_models.training.trainers import FlowTrainer, FlowTrainingConfig
```

## Core Concepts

Minibatch optimal transport conditional flow matching (OT-CFM; Tong et al., 2024; Pooladian et al.,
2023) solves a mean-cost-normalized entropy-regularized coupling (Cuturi, 2013) to marginal
threshold `sinkhorn_threshold` between source draws $x_0$ and active target samples $x_1$ via
`FlowTrainer.couple_source_noise` before forming linear interpolants $x_t = (1 - t)x_0 + t x_1$,
reducing expected squared transport cost $\mathbb{E}[\|x_1 - x_0\|^2]$ and trajectory curvature.

After pretraining, Flow-GRPO (Liu et al., 2025, `arXiv:2505.05470`, Sections 3.1-3.2) converts a
contiguous sub-window of integration steps (including windows starting at step `0`, where
$1 - \sigma_1 = \Delta t_0$) into a score-corrected Gaussian SDE while keeping remaining steps
deterministic ODE steps, recording the sliced window in rollout metadata so `FlowGRPOPolicyAdapter`
evaluates reverse-mode policy updates and closed-form Gaussian KL over only the active window steps
against a frozen `reference_model` using unbiased mean-centered `Dr.GRPO` group advantages
(Liu et al., 2025, `arXiv:2503.20783`, Section 3.2).

### Primary Literature

- **OT-CFM & 2D Two-Moons Benchmark**: Tong et al., *Improving and Generalizing Flow-Based
  Generative Models with Minibatch Optimal Transport*, TMLR 2024 (`arXiv:2302.00482`, Sections 3.2
  and 4.1); Pooladian et al., *Multisample Flow Matching*, ICML 2023 (`arXiv:2304.14772`); Cuturi,
  *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*, NeurIPS 2013.
- **Flow-GRPO**: Liu et al., *Flow-GRPO: Training Flow Matching Models via Online RL*, 2025
  (`arXiv:2505.05470`, Sections 3.1-3.2, ODE-to-SDE step discretization and clipped surrogate with
  closed-form Gaussian transition KL).
- **Dr.GRPO**: Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, 2025
  (`arXiv:2503.20783`, Section 3.2, group-mean-centered advantage without standard-deviation
  division).

## Implementation

### Step 1: Sample the 2D two-moons target distribution


```python
PRETRAIN_STEPS = 250
POSTTRAIN_STEPS = 24
BATCH_SIZE = 64
GROUP_SIZE = 8
NUM_GROUPS = 4
SDE_WINDOW = (0, 2)
NOISE_LEVEL = 0.7


def sample_two_moons(key: jax.Array, count: int, noise_std: float = 0.08) -> jax.Array:
    """Draw 2D points from the centered two-moons benchmark (Tong et al., 2024, Section 4.1).

    Args:
        key: Typed PRNG key for crescent selection, angles, and isotropic perturbation.
        count: Number of 2D samples.
        noise_std: Isotropic Gaussian perturbation scale around the two crescents.

    Returns:
        Centered two-moons array of shape ``(count, 2)``.
    """
    branch_key, angle_key, eps_key = jax.random.split(key, 3)
    upper = jax.random.bernoulli(branch_key, 0.5, (count,))
    angles = jax.random.uniform(angle_key, (count,), minval=0.0, maxval=math.pi)
    x_upper = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    x_lower = jnp.stack([1.0 - jnp.cos(angles), 0.5 - jnp.sin(angles)], axis=-1)
    clean = jnp.where(upper[:, None], x_upper, x_lower) - jnp.array([0.5, 0.25], dtype=jnp.float32)
    return 1.5 * clean + noise_std * jax.random.normal(eps_key, (count, 2))
```

### Step 2: Define a width-64 conditional velocity MLP and `FlowMatchingModel`


```python
class VelocityMLP(nnx.Module):
    """Three-layer width-64 MLP vector field ``v_theta(x, t, conditioning)``."""

    def __init__(self, dim: int = 2, hidden: int = 64, *, rngs: nnx.Rngs) -> None:
        """Initialize the linear projections.

        Args:
            dim: Spatial state dimension.
            hidden: Hidden width (64 matching standard 2D OT-CFM benchmarks).
            rngs: Initialization RNG container.
        """
        self.x_in = nnx.Linear(dim, hidden, rngs=rngs)
        self.t_in = nnx.Linear(1, hidden, rngs=rngs)
        self.c_in = nnx.Linear(dim, hidden, rngs=rngs)
        self.mid = nnx.Linear(hidden, hidden, rngs=rngs)
        self.out = nnx.Linear(hidden, dim, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        t: jax.Array,
        *,
        conditioning: jax.Array | None = None,
    ) -> jax.Array:
        """Predict instantaneous velocity at state ``x`` and time ``t``.

        Args:
            x: Batch of states with shape ``(batch, dim)``.
            t: Batch of times in ``[0, 1]`` with shape ``(batch,)``.
            conditioning: Optional context vector of shape ``(batch, dim)``.

        Returns:
            Velocity tensor with shape ``(batch, dim)``.
        """
        h = self.x_in(x) + self.t_in(t[:, None])
        if conditioning is not None:
            h = h + self.c_in(conditioning)
        h = nnx.silu(self.mid(nnx.silu(h)))
        return self.out(h)
```

### Step 3: Define the upper-right crescent reward, kernel check, and windowed rollout helper

The pretrained two-moons distribution places equal mass on the upper-left and lower-right crescents.
For online RL post-training, the reward favors samples near the right crescent tip $(+1.5, -0.4)$.


```python
PREFERRED_TIP = jnp.array([1.5, -0.4], dtype=jnp.float32)


def crescent_tip_reward(samples: jax.Array) -> jax.Array:
    """Score terminal 2D moon samples by negative squared distance to ``(1.5, -0.4)``.

    Args:
        samples: Generated 2D points of shape ``(batch, 2)``.

    Returns:
        Per-sample scalar rewards of shape ``(batch,)``.
    """
    return -jnp.sum(jnp.square(samples - PREFERRED_TIP), axis=-1)


def verify_flow_grpo_kernel_and_loss(
    trainer: GRPOTrainer,
    reference_model: FlowMatchingModel,
    grouped_batch: GroupRolloutBatch[IterativeGenerationBatch],
    time_grid: jax.Array,
) -> tuple[float, float]:
    """Check step-0 SDE transition and post-update GRPO loss against exact analytical formulas.

    Evaluated after at least one policy update so ``trainer.model`` differs from
    ``reference_model`` (non-unit importance ratios, non-zero clipped surrogate loss, and strictly
    positive closed-form Gaussian KL).

    Args:
        trainer: Configured ``GRPOTrainer`` after a policy update step.
        reference_model: Frozen reference ``FlowMatchingModel`` that generated ``grouped_batch``.
        grouped_batch: Grouped rollout batch on ``time_grid``.
        time_grid: 1D increasing schedule starting at ``0.0``.

    Returns:
        Tuple ``(max_kernel_diff, abs_loss_diff)``.
    """
    x_probe = jnp.array([[0.6, -0.4], [-0.3, 0.9]], dtype=jnp.float32)
    v_probe = jnp.array([[0.5, 0.2], [-0.2, 0.4]], dtype=jnp.float32)
    dt0 = time_grid[1] - time_grid[0]
    mean0, std0 = flow_sde_step_mean_std(
        x_probe, v_probe, time_grid[0], dt0, noise_level=NOISE_LEVEL
    )
    g0_exact = NOISE_LEVEL * jnp.sqrt(1.0 / dt0)
    mean0_exact = (1.0 - 0.5 * (g0_exact**2) * dt0) * x_probe + dt0 * v_probe
    std0_exact = jnp.broadcast_to(g0_exact * jnp.sqrt(dt0), x_probe.shape)
    kernel_diff = float(
        jnp.maximum(jnp.max(jnp.abs(mean0 - mean0_exact)), jnp.max(jnp.abs(std0 - std0_exact)))
    )

    loss_val, metrics = trainer.compute_loss(grouped_batch)
    rollout = grouped_batch.rollout
    rewards = rollout.generation.rewards
    old_lp = rollout.transition_log_probs
    mask = rollout.trajectory_mask
    assert rewards is not None
    assert old_lp is not None
    assert mask is not None

    grouped_r = rewards.reshape(NUM_GROUPS, GROUP_SIZE)
    centered_adv = (grouped_r - jnp.mean(grouped_r, axis=1, keepdims=True)).reshape(-1)
    pol_adapter = FlowGRPOPolicyAdapter(trainer.model, noise_level=NOISE_LEVEL)
    ref_adapter = FlowGRPOPolicyAdapter(reference_model, noise_level=NOISE_LEVEL)
    new_lp, mean_p, std_p = pol_adapter.transition_log_probs_and_mean_std(rollout)
    mean_q, _ = ref_adapter.transition_mean_std(rollout)

    ratios = jnp.exp(new_lp - old_lp)
    adv_step = centered_adv[:, None] * mask
    clip_eps = trainer.config.clip_param
    surr = jnp.minimum(
        ratios * adv_step, jnp.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * adv_step
    )
    expected_policy_loss = -jnp.sum(surr * mask) / jnp.sum(mask)
    safe_std = jnp.where(std_p > 0.0, std_p, jnp.ones_like(std_p))
    step_kl = jnp.where(
        jnp.any(std_p > 0.0, axis=-1),
        0.5 * jnp.mean(jnp.square((mean_p - mean_q) / safe_std), axis=-1),
        0.0,
    )
    expected_kl = jnp.sum(step_kl * mask) / jnp.sum(mask)
    expected_total = expected_policy_loss + trainer.config.beta * expected_kl
    if abs(float(expected_policy_loss)) <= 1e-5 or float(expected_kl) <= 1e-6:
        raise RuntimeError(
            "Expected non-zero post-update policy loss and KL for live parity verification, got "
            f"policy_loss={float(expected_policy_loss):.3e}, kl={float(expected_kl):.3e}"
        )
    loss_diff = float(
        jnp.abs(loss_val - expected_total) + jnp.abs(metrics["kl_penalty"] - expected_kl)
    )
    return kernel_diff, loss_diff


def collect_grouped_rollout(
    model: FlowMatchingModel,
    time_grid: jax.Array,
    key: jax.Array,
) -> GroupRolloutBatch[IterativeGenerationBatch]:
    """Roll out grouped index-0 windowed SDE trajectories and attach terminal rewards.

    Args:
        model: Active flow policy model.
        time_grid: Increasing time grid of shape ``(num_steps + 1,)``.
        key: Step PRNG key.

    Returns:
        Typed ``GroupRolloutBatch`` ready for ``GRPOTrainer.train_step``.
    """
    init_key, rollout_key = jax.random.split(key)
    total = NUM_GROUPS * GROUP_SIZE
    x_init = jax.random.normal(init_key, (total, 2))
    cond = jnp.zeros((total, 2), dtype=jnp.float32)
    iter_batch = rollout_flow_grpo_window(
        model,
        x_init,
        time_grid,
        rngs=nnx.Rngs(default=rollout_key),
        config=FlowSDERolloutConfig(
            window_bounds=SDE_WINDOW,
            noise_level=NOISE_LEVEL,
            conditioning=cond,
        ),
    )
    rewards = crescent_tip_reward(iter_batch.generation.outputs)
    scored = IterativeGenerationBatch(
        generation=GeneratedBatch(
            outputs=iter_batch.generation.outputs,
            conditioning=iter_batch.generation.conditioning,
            generation_metadata=iter_batch.generation.generation_metadata,
            rewards=rewards,
        ),
        step_indices=iter_batch.step_indices,
        transition_log_probs=iter_batch.transition_log_probs,
        trajectory_mask=iter_batch.trajectory_mask,
    )
    return GroupRolloutBatch(rollout=scored, group_size=GROUP_SIZE)
```

## Results

### Two-moons OT-CFM pretraining, exact ODE log-density, and index-0 Flow-GRPO post-training

`main()` compares expected squared transport cost between independent and Sinkhorn minibatch OT
coupling via `FlowTrainer.couple_source_noise`, pretrains `FlowMatchingModel` on the two-moons
distribution, evaluates exact continuous-time ODE log-densities via `FlowLogProbConfig`, verifies
the index-0 SDE transition kernel (`std = 0.700` on a 10-step uniform grid) and initial GRPO loss
against their analytical expressions, and runs Flow-GRPO post-training against a frozen reference
policy.


```python
def main() -> dict[str, float]:
    """Execute two-moons OT-CFM pretraining, kernel verification, and Flow-GRPO post-training.

    Returns:
        Summary metrics covering OT transport cost reduction, pretraining losses, mean exact
        log-prob, analytical kernel/loss parity errors, and pre/post Flow-GRPO reward.
    """
    fm_config = FlowMatchingConfig(
        name="ot_flow_two_moons",
        input_shape=(2,),
        solver="rk4",
        num_steps=16,
        prediction_type="velocity",
    )
    backbone = VelocityMLP(dim=2, hidden=64, rngs=nnx.Rngs(0))
    model = FlowMatchingModel(fm_config, backbone)
    pre_opt = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
    ind_trainer = FlowTrainer(FlowTrainingConfig(coupling="independent"))
    flow_trainer = FlowTrainer(
        FlowTrainingConfig(
            time_sampling="uniform",
            prediction_type="velocity",
            coupling="sinkhorn",
            sinkhorn_epsilon=0.05,
            sinkhorn_iters=500,
            sinkhorn_threshold=1e-4,
        )
    )
    jit_flow_step = nnx.jit(flow_trainer.train_step)

    dataset = sample_two_moons(jax.random.key(10), 2048)
    x0_probe = jax.random.normal(jax.random.key(1), (BATCH_SIZE, 2))
    x1_probe = dataset[:BATCH_SIZE]
    x0_ind = ind_trainer.couple_source_noise(x0_probe, x1_probe, jax.random.key(2))
    x0_ot = flow_trainer.couple_source_noise(x0_probe, x1_probe, jax.random.key(2))
    ind_cost = float(jnp.mean(jnp.sum(jnp.square(x1_probe - x0_ind), axis=-1)))
    ot_cost = float(jnp.mean(jnp.sum(jnp.square(x1_probe - x0_ot), axis=-1)))
    print(
        f"Two-moons squared pairing cost (independent -> Sinkhorn OT): "
        f"{ind_cost:.4f} -> {ot_cost:.4f}"
    )

    pre_losses: list[float] = []
    for step in range(PRETRAIN_STEPS):
        start = (step * BATCH_SIZE) % dataset.shape[0]
        batch = {"data": dataset[start : start + BATCH_SIZE]}
        loss, _ = jit_flow_step(
            model,
            pre_opt,
            batch,
            jax.random.fold_in(jax.random.key(20), step),
        )
        pre_losses.append(float(loss))

    eval_samples = model.sample(64, rngs=nnx.Rngs(default=jax.random.key(30)))
    mean_log_prob = float(
        jnp.mean(model.log_prob(eval_samples[:16], config=FlowLogProbConfig(num_steps=16)))
    )
    reward_before = float(jnp.mean(crescent_tip_reward(eval_samples)))
    print(f"OT-CFM pretrain loss (first -> last): {pre_losses[0]:.4f} -> {pre_losses[-1]:.4f}")
    print(f"Mean exact ODE log_prob: {mean_log_prob:.4f}, reward before RL: {reward_before:.4f}")

    time_grid = jnp.linspace(0.0, 1.0, 11, dtype=jnp.float32)
    min_state_coef = validate_flow_sde_window(time_grid, (0, 1), noise_level=NOISE_LEVEL)
    print(f"Index-0 Flow-GRPO SDE window minimum state coefficient: {min_state_coef:.4f}")

    reference_model = nnx.clone(model)
    rl_opt = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
    grpo_trainer = GRPOTrainer(
        model,
        rl_opt,
        GRPOConfig(
            num_generations=GROUP_SIZE,
            clip_param=0.2,
            beta=0.004,
            entropy_coeff=0.0,
            advantage_estimator="drgrpo",
        ),
        reference_model=reference_model,
        policy_adapter=FlowGRPOPolicyAdapter(
            model,
            noise_level=NOISE_LEVEL,
        ),
    )

    initial_rollout = collect_grouped_rollout(model, time_grid, jax.random.key(39))
    grpo_trainer.train_step(initial_rollout)
    kernel_diff, loss_diff = verify_flow_grpo_kernel_and_loss(
        grpo_trainer,
        reference_model,
        initial_rollout,
        time_grid,
    )
    print(f"Analytical parity (step-0 kernel diff={kernel_diff:.2e}, loss diff={loss_diff:.2e})")

    for step in range(1, POSTTRAIN_STEPS):
        rollout_group = collect_grouped_rollout(
            model,
            time_grid,
            jax.random.fold_in(jax.random.key(40), step),
        )
        grpo_trainer.train_step(rollout_group)

    post_samples = model.sample(64, rngs=nnx.Rngs(default=jax.random.key(30)))
    reward_after = float(jnp.mean(crescent_tip_reward(post_samples)))
    print(f"Reward after Flow-GRPO post-training: {reward_after:.4f}")

    return {
        "independent_pairing_cost": ind_cost,
        "sinkhorn_pairing_cost": ot_cost,
        "pretrain_first_loss": pre_losses[0],
        "pretrain_last_loss": pre_losses[-1],
        "mean_exact_log_prob": mean_log_prob,
        "kernel_parity_diff": kernel_diff,
        "loss_parity_diff": loss_diff,
        "reward_before_grpo": reward_before,
        "reward_after_grpo": reward_after,
    }


if __name__ == "__main__":
    main()
```

    Two-moons squared pairing cost (independent -> Sinkhorn OT): 4.4624 -> 0.7534
    OT-CFM pretrain loss (first -> last): 0.5435 -> 0.2120
    Mean exact ODE log_prob: -2.1504, reward before RL: -4.4262
    Index-0 Flow-GRPO SDE window minimum state coefficient: 0.7550
    Analytical parity (step-0 kernel diff=0.00e+00, loss diff=1.16e-10)
    Reward after Flow-GRPO post-training: -1.2560


## Troubleshooting

### `ValueError: FlowTrainer prediction_type ... disagrees with model.config.prediction_type`

Symptom: `FlowTrainer.compute_loss` or `train_step` raises before training begins. Cause:
`FlowTrainingConfig.prediction_type` and `FlowMatchingConfig.prediction_type` disagree. Solution:
set both configs to the same parameterization (`"velocity"`, `"x_start"`, or `"noise"`).

### `ValueError` from `validate_flow_sde_window` on aggressive `noise_level`

Symptom: `validate_flow_sde_window` or `rollout_flow_grpo_window` refuses a stochastic step index.
Cause: when `noise_level` exceeds $\sqrt{2 (1 - \sigma_{\text{denom}, k}) / \Delta t_k}$ (for
example $a \ge \sqrt{2} \approx 1.414$ at step `0`), the state coefficient falls to $\le 0$ and
inverts $x_k$. Solution: keep `noise_level` below the reported `a_max` threshold (typical values
are `0.5` to `0.8`).

## Next Steps

- [Flow Trainer Reference](https://artifex.readthedocs.io/en/latest/training/flow_trainer/)
- [GRPO Trainer Reference](https://artifex.readthedocs.io/en/latest/training/grpo/)

### Experiments to Try

- Compare `coupling="independent"` against `coupling="sinkhorn"` at `num_steps=4` RK4 integration.
- Switch `prediction_type` to `"x_start"` on both `FlowMatchingConfig` and `FlowTrainingConfig`.
- Move `SDE_WINDOW` from `(0, 2)` to `(2, 2)` and compare terminal diversity vs. reward gain.

<!-- substrax-notebooks: {"page": {"body": "0d5be5df2e8d53827fb8949261c2747130aa16b39a0c3471b712b1f1a57906aa", "figures": {}, "record": "56c54c840db5591791f979c0bffee78cba6821c808c313be616fccf1c07a4500"}, "provenance": {"device": "1 gpu (NVIDIA GeForce RTX 4090)", "outputs": [[], [], [], [], ["text"]], "seconds": 32.2, "sha256": "afa6a74fc65d0a1b76245e9d74863defe7b62d47a82219ff268d869a8b63913d", "source": "examples/generative_models/flow/flow_matching_ot_grpo_example.py", "versions": {"avitai-artifex": "0.1.18", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.44"}}} -->
