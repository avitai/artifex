# Training Utils

**Status:** `Supported runtime training surface`

**Module:** `artifex.generative_models.training.utils`

**Source:** `src/artifex/generative_models/training/utils.py`

The built-in trainers share these helpers, and a custom training loop can use them too.

## Current Helpers

- `extract_batch_data(batch, keys=("image", "data"))`
- `require_matching_prediction_type(model, prediction_type)`
- `sample_logit_normal(key, shape, loc=0.0, scale=1.0)`
- `sample_u_shaped(key, shape)`

## Helpers Shared With The Models

Models and trainers both use the functions below, so they live in `core`:

- `artifex.generative_models.core.broadcasting.expand_dims_to_match(arr, target_ndim)` appends
  axes of size one, so a `(batch,)` array broadcasts against batched data.
- `artifex.generative_models.core.model_outputs.extract_model_prediction(output, keys=(...))` reads
  the prediction out of a model output.
- `artifex.generative_models.core.losses.reduce_masked_per_sample_loss(element_loss, loss_mask)`
  averages an element-wise loss per sample, then over the samples the mask keeps.
