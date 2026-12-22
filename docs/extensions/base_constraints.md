# Base Constraints and Potential Guidance

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.base.constraints`

**Source:** `src/artifex/generative_models/extensions/base/constraints.py`

Bounds on a model output, and guidance of a sampler by the gradient of a potential.

Both constraints add a penalty for values outside `[lower, upper]`, with no penalty within
`tolerance` of it. `project()` clips to the bounds for `BoxConstraintExtension`, and to the bounds
widened by the tolerance for `FlatBottomConstraintExtension`. `value_key` names the output to
constrain and `mask_key` names a mask in the batch that leaves padding out.

A `Potential` is any callable `potential(z, *, t)` returning one log-potential per sample, shape
`(batch,)`. `PotentialGuidanceExtension(config, potential=..., scale=..., step_scale=None)` holds
it with a weight, a scalar or a `(num_timesteps,)` table stored as an array, so a new weight or a
new measurement held by the potential reuses the compiled sampler. `gradient()` is the gradient of each sample's
value in that sample, `clip()` applies `config.gradient_clip` per element or by global norm, and
`scale_at(t)` reads the weight at each sample's timestep. A diffusion model applies the extension
through the `potential_guidance` argument of `prediction` and `sample`, at the state or at the
clean estimate as `config.evaluated_at` says, and then calls `post_process_sample()` once on the
samples its loop returns: one clipped ascent step of size `step_scale`, a scalar stored as an array
like the weight (no step when it is `None`, the default). `filter_samples()` returns a boolean mask, one entry per sample, true where the potential is
finite and at least `context["min_potential"]`; a compiled draw cannot change the batch's size, so
the caller selects with the mask (`samples[mask]` outside `jit`). Both evaluate the potential at
timestep 0, the time of a finished sample.

## Top-Level Module Exports

- `flat_bottom_excess()`
- `flat_bottom_penalty()`
- `box_project()`
- `Potential`
- `BoxConstraintExtension`
- `FlatBottomConstraintExtension`
- `PotentialGuidanceExtension`

## Class APIs

### `BoxConstraintExtension`

- `loss_fn()`
- `validate()`
- `project()`

### `FlatBottomConstraintExtension`

- `loss_fn()`
- `validate()`
- `project()`

### `PotentialGuidanceExtension`

- `gradient()`
- `clip()`
- `scale_at()`
- `filter_samples()`
- `post_process_sample()`
