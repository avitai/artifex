# Model Deployment

Artifex does not currently ship a generic deployment framework, service
scaffold, or deployment CLI. The retained deployment boundary is low-level and
family-owned: save state with substrax's `OrbaxCheckpointStore`,
rebuild the concrete model template from its typed config, and optionally use
`ProductionOptimizer` before wiring the model into your own application
service.

## What Exists Today

- low-level checkpoint persistence through `substrax.checkpoint.OrbaxCheckpointStore`
  (`store.save(...)` and `store.restore(...)`)
- family-owned model loading and generation as described in
  [../inference/overview.md](../inference/overview.md)
- experimental compiled-pipeline measurement through `OptimizationTarget` and
  `ProductionOptimizer`

## Export Checkpoint State

```python
import json
from pathlib import Path

from substrax.checkpoint import OrbaxCheckpointStore

export_dir = Path("./deployments/vae-v1")
with OrbaxCheckpointStore(export_dir) as store:
    checkpoint_path = store.save(
        final_step, {"model": nnx.state(model)}, extra={"family": "vae"}
    )
```

The record beside the items carries the step and the `family` the application
put in `extra`; `store.read_metadata(final_step)` reads it back without the
arrays.

## Restore The Concrete Model Template

Use the same family-owned template you trained, then restore Orbax state into
that template.

```python
from flax import nnx

from substrax.checkpoint import OrbaxCheckpointStore

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
)
from artifex.generative_models.models.vae import VAE

latent_dim = 32
vae_config = VAEConfig(
    name="mnist-vae",
    encoder=EncoderConfig(
        name="encoder",
        input_shape=(28, 28, 1),
        latent_dim=latent_dim,
        hidden_dims=(256, 128),
        activation="relu",
    ),
    decoder=DecoderConfig(
        name="decoder",
        latent_dim=latent_dim,
        output_shape=(28, 28, 1),
        hidden_dims=(128, 256),
        activation="relu",
        output_activation="sigmoid",
    ),
    encoder_type="dense",
)

model = VAE(vae_config, rngs=nnx.Rngs(0))
with OrbaxCheckpointStore("./deployments/vae-v1") as store:
    checkpoint = store.restore(
        store.latest_step(), templates={"model": nnx.state(model)}
    )
nnx.update(model, checkpoint.items["model"])
step = checkpoint.step
family = checkpoint.metadata.extra["family"]
```

## Experimental Production Optimization

```python
import jax.numpy as jnp

from artifex.generative_models.inference.optimization.production import (
    OptimizationTarget,
    ProductionOptimizer,
)

optimizer = ProductionOptimizer()
result = optimizer.optimize_for_production(
    model=restored_model,
    optimization_target=OptimizationTarget(latency_ms=50.0),
    sample_inputs=(jnp.zeros((1, 28, 28, 1)),),
)

assert result.optimization_techniques == ["jit_compilation"]
```

## Boundary

Bring your own HTTP server, queue, or worker orchestration around this
family-owned loading and inference surface. Artifex currently stops at
checkpointing plus the experimental optimizer; the application service layer
and surrounding application framework are owned by your deployment stack.
