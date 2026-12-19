# Guidance

Supported owners: `artifex.generative_models.core.sampling.guidance` for classifier-free
guidance, `artifex.generative_models.models.diffusion.guidance` for the rest.

## Public Imports

```python
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.models.diffusion import (
    ClassifierGuidance,
    ConditionalDiffusionMixin,
    GuidedDiffusionModel,
    cosine_guidance_schedule,
    linear_guidance_schedule,
)
```

## Overview

`ClassifierFreeGuidance(unconditional_conditioning, scale)` is the `guidance` argument of
`DiffusionModel.prediction` and `sample`, and of `FlowMatchingModel.velocity`, `integrate`
and `sample`. It runs the model once on the conditional and unconditional batch together and
returns `u + scale * (c - u)` (Ho and Salimans, 2022). Both fields are traced: a new scale or
a new unconditional input reuses the compiled sampler, and the scale may hold one value per
sample.

`ClassifierGuidance` uses the gradient of a separate classifier, `GuidedDiffusionModel` wraps
it, `ConditionalDiffusionMixin` adds a conditioning input, and the schedule helpers vary a
scale over the steps.

Family-local closures and per-instance helper methods remain implementation
details rather than supported module-level API.

## Related Pages

- [Model Implementations](index.md)
- [Diffusion API Reference](../api/models/diffusion.md)
- [Diffusion with Labels](../user-guide/models/diffusion-labels.md)
- [Diffusion Guide](../user-guide/models/diffusion-guide.md)
