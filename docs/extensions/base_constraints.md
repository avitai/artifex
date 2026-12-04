# Base Constraints and Potential Guidance

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.base.constraints`

**Source:** `src/artifex/generative_models/extensions/base/constraints.py`

Domain-agnostic flat-bottom interval penalties, box projections, and
differentiable potential-gradient guidance extensions.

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
