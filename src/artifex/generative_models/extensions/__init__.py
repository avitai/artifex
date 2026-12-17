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
    ExtensionDict,
    flat_bottom_excess,
    flat_bottom_penalty,
    FlatBottomConstraintExtension,
    LossExtension,
    ModalityExtension,
    ModelExtension,
    PotentialGuidanceExtension,
    SamplingExtension,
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
