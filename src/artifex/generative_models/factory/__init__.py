"""Canonical public factory surface for model creation."""

from artifex.generative_models.factory.core import (
    create_model,
    create_model_with_extensions,
    ModelFactory,
)


__all__ = ["ModelFactory", "create_model", "create_model_with_extensions"]
