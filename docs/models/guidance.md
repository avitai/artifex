# Guidance

Supported owners: `artifex.generative_models.core.sampling.guidance` for classifier-free
guidance, `artifex.generative_models.extensions.base.constraints` for guidance by a potential,
and `artifex.generative_models.models.diffusion.guidance` for classifier guidance as a potential.

## Public Imports

```python
from artifex.generative_models.core.configuration import PotentialGuidanceConfig
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.extensions import Potential, PotentialGuidanceExtension
from artifex.generative_models.models.diffusion import ClassifierPotential
```

## Classifier-free guidance

`ClassifierFreeGuidance(unconditional_conditioning, scale)` is the `guidance` argument of
`DiffusionModel.prediction` and `sample`, and of `FlowMatchingModel.velocity`, `integrate`
and `sample`. It runs the model once on the conditional and unconditional batch together and
returns `u + scale * (c - u)` (Ho and Salimans, 2022). Both fields are traced: a new scale or
a new unconditional input reuses the compiled sampler, and the scale may hold one value per
sample.

## Guidance by a potential

A potential is a callable `potential(z, *, t)` that returns one log-potential per sample. The
`potential_guidance` argument of `DiffusionModel.prediction` and `sample` (both samplers of
`DDPMModel` and `DDIMModel`) adds `w_t * grad log p` to the score, written for an epsilon
prediction as `eps - sigma_t * w_t * g` with `sigma_t = sqrt(1 - alpha_bar_t)` (Dhariwal and
Nichol, 2021). x0 and v predictions move by the amount that gives the same epsilon.

`PotentialGuidanceConfig.evaluated_at` picks where `g` comes from:

- `"state"`: the gradient of the potential at the noisy state, as in classifier guidance;
- `"clean_estimate"`: the gradient in the noisy state of the potential at the model's clean
  estimate, one vector-Jacobian product through the denoiser per step, as in diffusion
  posterior sampling (Chung et al., 2023).

The weight is a scalar or a `(num_timesteps,)` table. With `"clean_estimate"` and the table
`zeta * sqrt(alpha_t) / beta_t`, each ancestral step is the unguided step plus `zeta * g`, the
step of diffusion posterior sampling. Weights, tables and the arrays a potential module holds
(a measurement, labels) are traced, so changing them reuses the compiled sampler, and the
sampler runs under `nnx.vmap` over a batch of measurements.

```python
guidance = PotentialGuidanceExtension(
    PotentialGuidanceConfig(name="classifier"),
    potential=ClassifierPotential(classifier, labels),
    scale=2.0,
)
samples = model.sample(labels.shape[0], potential_guidance=guidance)
```

`ClassifierPotential(classifier, labels)` returns `log softmax(classifier(z, t))` at each
sample's label. The classifier is noise-aware: it takes the noisy samples and their timesteps.

## After the draw

`sample` ends with the extension's `post_process_sample`, inside the compiled draw. Given
`step_scale` (a scalar, held as an array like the weight, so a new value compiles nothing), it
takes one ascent step `step_scale * w_0 * clip(g)` on the finished samples; with the default
`None` it takes none. `filter_samples` marks the samples to keep,
true where the potential is finite and at least `min_potential`. A compiled draw keeps its batch
size, so the selection happens on the returned arrays:

```python
mask = guidance.filter_samples(samples, {"min_potential": -2.0})
kept = samples[mask]
```

## Related Pages

- [Model Implementations](index.md)
- [Diffusion API Reference](../api/models/diffusion.md)
- [Base Constraints and Potential Guidance](../extensions/base_constraints.md)
- [Diffusion with Labels](../user-guide/models/diffusion-labels.md)
- [Diffusion Guide](../user-guide/models/diffusion-guide.md)
