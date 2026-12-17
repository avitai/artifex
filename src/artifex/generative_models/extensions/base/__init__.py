"""Base extension interfaces for generative models."""

from artifex.generative_models.extensions.base.constraints import (
    box_project,
    BoxConstraintExtension,
    flat_bottom_excess,
    flat_bottom_penalty,
    FlatBottomConstraintExtension,
    PotentialGuidanceExtension,
)
from artifex.generative_models.extensions.base.extensions import (
    AugmentationExtension,
    CallbackExtension,
    ConstraintExtension,
    EvaluationExtension,
    Extension,
    ExtensionDict,
    LossExtension,
    ModalityExtension,
    ModelExtension,
    SamplingExtension,
)
from artifex.generative_models.extensions.base.losses import (
    add_extension_losses,
    extension_losses,
)


__all__ = [
    "Extension",
    "ExtensionDict",
    "ModelExtension",
    "ConstraintExtension",
    "BoxConstraintExtension",
    "FlatBottomConstraintExtension",
    "PotentialGuidanceExtension",
    "box_project",
    "flat_bottom_excess",
    "flat_bottom_penalty",
    "AugmentationExtension",
    "SamplingExtension",
    "LossExtension",
    "add_extension_losses",
    "extension_losses",
    "EvaluationExtension",
    "CallbackExtension",
    "ModalityExtension",
]
