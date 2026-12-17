# Base Constraints and Potential Guidance

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.base.constraints`

**Source:** `src/artifex/generative_models/extensions/base/constraints.py`

Bounds on a model output, and guidance of a sampler by the gradient of a potential.

Both constraints add a penalty for values outside `[lower, upper]`, with no penalty within
`tolerance` of it. `project()` clips to the bounds for `BoxConstraintExtension`, and to the bounds
widened by the tolerance for `FlatBottomConstraintExtension`. `value_key` names the output to
constrain and `mask_key` names a mask in the batch that leaves padding out.

## Top-Level Module Exports

- `flat_bottom_excess()`
- `flat_bottom_penalty()`
- `box_project()`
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

- `potential_grad()`
- `modify_score()`
- `filter_samples()`
- `post_process_sample()`
