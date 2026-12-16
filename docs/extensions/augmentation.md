# Augmentation

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.vision.augmentation`

**Source:** `src/artifex/generative_models/extensions/vision/augmentation.py`

Random flips, rotation, brightness and contrast for image batches. Call the extension, not
`augment()`, in a training step: the call returns the images unchanged in evaluation mode. Pass
`rngs=` in training mode; its `augment` stream is used, or `default` without one.

## Top-Level Module Exports

- `AdvancedImageAugmentation`

## Class APIs

### `AdvancedImageAugmentation`

- `augment()`
- `apply_horizontal_flip()`
- `apply_vertical_flip()`
- `apply_cutout()`
- `create_augmentation_sequence()`
