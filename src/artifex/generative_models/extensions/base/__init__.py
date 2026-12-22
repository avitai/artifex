"""Base extension interfaces for generative models."""

from artifex.generative_models.extensions.base.constraints import (
    box_project,
    BoxConstraintExtension,
    flat_bottom_excess,
    flat_bottom_penalty,
    FlatBottomConstraintExtension,
    Potential,
    PotentialGuidanceExtension,
)
from artifex.generative_models.extensions.base.extensions import (
    AugmentationExtension,
    CallbackExtension,
    ConstraintExtension,
    EvaluationExtension,
    Extension,
    LossExtension,
    ModalityExtension,
    ModelExtension,
    SamplingExtension,
)
from artifex.generative_models.extensions.base.losses import (
    add_extension_losses,
    extension_losses,
    model_extensions,
)


__all__ = [
    "Extension",
    "ModelExtension",
    "ConstraintExtension",
    "BoxConstraintExtension",
    "FlatBottomConstraintExtension",
    "Potential",
    "PotentialGuidanceExtension",
    "box_project",
    "flat_bottom_excess",
    "flat_bottom_penalty",
    "AugmentationExtension",
    "SamplingExtension",
    "LossExtension",
    "add_extension_losses",
    "extension_losses",
    "model_extensions",
    "EvaluationExtension",
    "CallbackExtension",
    "ModalityExtension",
]
