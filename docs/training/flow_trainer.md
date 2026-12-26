# Flow Trainer

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.trainers.flow_trainer`

**Source:** `src/artifex/generative_models/training/trainers/flow_trainer.py`

`FlowTrainer` implements the flow-matching runtime that Artifex actually ships:
linear Gaussian-noise-to-data interpolation plus configurable time sampling.

## Quick Start

```python
from flax import nnx
import jax
import jax.numpy as jnp
import optax

from artifex.generative_models.training.trainers import (
    FlowTrainer,
    FlowTrainingConfig,
)


class FlowModel(nnx.Module):
    def __init__(self, dim: int = 8, *, rngs: nnx.Rngs) -> None:
        self.x_proj = nnx.Linear(dim, dim, rngs=rngs)
        self.t_proj = nnx.Linear(1, dim, rngs=rngs)

    def __call__(self, x_t: jax.Array, t: jax.Array) -> jax.Array:
        return self.x_proj(x_t) + self.t_proj(t[:, None])


model = FlowModel(rngs=nnx.Rngs(0))
batch = {"image": jnp.ones((4, 8), dtype=jnp.float32)}
optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
trainer = FlowTrainer(
    FlowTrainingConfig(
        time_sampling="logit_normal",
        logit_normal_loc=0.0,
        logit_normal_scale=1.0,
    )
)

key = jax.random.key(0)
loss, metrics = trainer.train_step(model, optimizer, batch, key)
```

## Configuration

::: artifex.generative_models.training.trainers.flow_trainer.FlowTrainingConfig
    options:
      show_root_heading: true
      members_order: source

### Runtime-Active Fields

| Parameter | Default | Description |
|-----------|---------|-------------|
| `time_sampling` | `"uniform"` | Time distribution used for interpolation samples (`"uniform"`, `"logit_normal"`, `"u_shaped"`) |
| `logit_normal_loc` | `0.0` | Mean of the latent normal before the logistic transform |
| `logit_normal_scale` | `1.0` | Scale of the latent normal before the logistic transform |
| `prediction_type` | `"velocity"` | Regression target parameterization (`"velocity"`, `"x_start"`, or `"noise"`), validated against `model.config.prediction_type` when present |
| `coupling` | `"independent"` | Minibatch pairing strategy (`"independent"` or `"sinkhorn"`) |
| `sinkhorn_epsilon` | `0.05` | Relative entropic regularization scale multiplied by the mean active pairwise squared cost |
| `sinkhorn_iters` | `500` | Maximum number of log-domain Sinkhorn dual iterations |
| `sinkhorn_threshold` | `1e-4` | L1 row-marginal stopping threshold for Sinkhorn coupling |
| `sinkhorn_on_nonconvergence` | `"fallback"` | Unconverged Sinkhorn handling: `"fallback"` (pure-JAX independent pairing + `ot_converged=False` metric, safe for `shard_map`/SPMD/`jax.export`) or `"error"` (runtime `error_if`) |

## Time Sampling Strategies

### Uniform

```python
FlowTrainingConfig(time_sampling="uniform")
```

### Logit-Normal

```python
FlowTrainingConfig(
    time_sampling="logit_normal",
    logit_normal_loc=0.0,
    logit_normal_scale=1.0,
)
```

### U-Shaped

```python
FlowTrainingConfig(time_sampling="u_shaped")
```

## Objective

The trainer uses the linear interpolation path (Lipman et al., 2023; Liu et al., 2023)

$$x_t = (1 - t)x_0 + tx_1$$

with target parameterization determined by `prediction_type`:

- `"velocity"`: $u_t = x_1 - x_0$
- `"x_start"`: $x_1$
- `"noise"`: $x_0$

When `model` exposes a `prediction_type` attribute (such as `FlowMatchingModel`), `FlowTrainer.compute_loss` verifies that `model.prediction_type == config.prediction_type` and raises `ValueError` on mismatch so training and integration cannot diverge silently.

### Masked Losses, Conditioning, and Minibatch Optimal Transport Coupling

`FlowTrainer` accepts optional batch keys alongside `"image"` or `"data"`:

- **`"loss_mask"`**: boolean or floating mask broadcastable to the sample shape; zero-masked rows receive zero marginal mass during OT coupling and contribute zero to the objective numerator, denominator, and gradients.
- **`"conditioning"`**: conditioning PyTree forwarded as `model(x_t, t, conditioning=...)`.
- **Minibatch OT coupling (`coupling="sinkhorn"`, `FlowTrainer.couple_source_noise`)**: solves a mean-cost-normalized, thresholded log-domain Sinkhorn coupling over active pairwise squared Euclidean costs to re-pair Gaussian source draws $x_0$ against active data samples $x_1$ prior to linear interpolation, straightening conditional flow trajectories while preserving standard-normal source marginals to `<= sinkhorn_threshold` (Tong et al., 2024; Pooladian et al., 2023; Cuturi, 2013). Public standalone entropic OT plans live in `calibrax.metrics.functional.sinkhorn_plan`.

## Shared Trainer Integration

`FlowTrainer` can also provide a step-aware objective for the shared `Trainer`:

```python
from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.callbacks import CallbackList

flow_trainer = FlowTrainer(FlowTrainingConfig(time_sampling="logit_normal"))
training_config = TrainingConfig(
    name="flow",
    batch_size=4,
    num_epochs=1,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-4),
)

trainer = Trainer(
    model=model,
    training_config=training_config,
    rng=jax.random.key(0),
    loss_fn=flow_trainer.create_loss_fn(),
    callbacks=CallbackList([]),
)
```

## Model Contract

The model is expected to implement:

```python
class FlowModel(nnx.Module):
    def __call__(self, x_t, t):
        ...
```

where `x_t` matches the sample shape and `t` is a `(batch,)` tensor of sampled
times.

## API Reference

::: artifex.generative_models.training.trainers.flow_trainer.FlowTrainer
    options:
      show_root_heading: true
      members_order: source

## References

- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR*.
- Liu, X., Gong, C., & Liu, Q. (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. *ICLR*.
- Pooladian, A.-A., Ben-Hamu, H., Domingo-Enrich, C., Amos, B., Lipman, Y., & Chen, R. T. Q. (2023). Multisample Flow Matching: Straightening Flows with Minibatch Couplings. *ICML*.
- Tong, A., Fatras, K., Malkin, N., Huguet, G., Zhang, Y., Rector-Brooks, J., Wolf, G., & Bengio, Y. (2024). Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport. *TMLR*.
- Cuturi, M. (2013). Sinkhorn Distances: Lightspeed Computation of Optimal Transport. *NeurIPS*.

## Related Documentation

- [Training Systems](index.md)
- [Shared Trainer](../api/training/trainer.md)
