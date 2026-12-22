"""Extensions: terms, constraints and callbacks added to a generative model.

This package exports the classes every extension builds on. The registry and the extension
families are imported from their own modules, such as ``extensions.registry`` and
``extensions.vision``.
"""

from artifex.generative_models.extensions.base import (
    add_extension_losses,
    AugmentationExtension,
    box_project,
    BoxConstraintExtension,
    CallbackExtension,
    ConstraintExtension,
    EvaluationExtension,
    Extension,
    extension_losses,
    flat_bottom_excess,
    flat_bottom_penalty,
    FlatBottomConstraintExtension,
    LossExtension,
    ModalityExtension,
    model_extensions,
    ModelExtension,
    Potential,
    PotentialGuidanceExtension,
    SamplingExtension,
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
