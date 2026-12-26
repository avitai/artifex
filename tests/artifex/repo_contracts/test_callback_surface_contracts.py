"""Contracts for the callback surface artifex re-exports from substrax."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINING_GUIDE = REPO_ROOT / "docs" / "user-guide" / "training" / "training-guide.md"
SHARED_NAMES = (
    "BaseCallback",
    "CallbackList",
    "EarlyStoppingCallback",
    "EarlyStoppingConfig",
    "TrainerLike",
    "TrainingCallback",
)


@pytest.mark.parametrize("name", SHARED_NAMES)
def test_callback_package_re_exports_substrax(name: str) -> None:
    """The artifex callbacks package hands out substrax's objects, not copies."""
    artifex_callbacks = importlib.import_module("artifex.generative_models.training.callbacks")
    substrax_callbacks = importlib.import_module("substrax.callbacks")

    assert getattr(artifex_callbacks, name) is getattr(substrax_callbacks, name)


EXPECTED_CALLBACK_EXPORTS = {
    "BaseCallback",
    "CallbackList",
    "CheckpointConfig",
    "EarlyStoppingCallback",
    "EarlyStoppingConfig",
    "JAXProfiler",
    "LoggerCallback",
    "LoggerCallbackConfig",
    "MemoryProfileConfig",
    "MemoryProfiler",
    "ModelCheckpoint",
    "ProfilingConfig",
    "ProgressBarCallback",
    "ProgressBarConfig",
    "ScalarLogger",
    "SteppedTrainer",
    "TrainerLike",
    "TrainingCallback",
    "WandbLoggerCallback",
    "WandbLoggerConfig",
}


def test_callback_package_exports_match_expected_surface() -> None:
    """The artifex callbacks package exports its exact public surface."""
    artifex_callbacks = importlib.import_module("artifex.generative_models.training.callbacks")

    assert set(artifex_callbacks.__all__) == EXPECTED_CALLBACK_EXPORTS


def test_training_guide_teaches_the_shared_early_stopping_callback() -> None:
    """The guide constructs ``EarlyStoppingCallback`` from the artifex callbacks package."""
    text = TRAINING_GUIDE.read_text(encoding="utf-8")

    assert "EarlyStoppingCallback(" in text
    assert "substrax" in text
