"""Tests for the typed configuration of modalities."""

import dataclasses
from typing import Any

import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    BaseConfig,
    BaseModalityConfig,
    ModalityConfig,
)
from artifex.generative_models.modalities.base import (
    BaseModalityImplementation,
)


@pytest.fixture
def rngs():
    """Standard fixture for rngs."""
    return nnx.Rngs(params=0, dropout=1, sample=2)


@pytest.fixture
def valid_modality_config():
    """Valid ModalityConfig for testing."""
    return ModalityConfig(
        name="test_modality",
        modality_name="test",
        supported_models=("vae", "gan"),
        default_metrics=("accuracy", "fid"),
        preprocessing_steps=({"type": "normalize", "mean": 0.5, "std": 0.5},),
    )


@pytest.fixture
def base_modality_config():
    """BaseModalityConfig for current implementation."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class TestModalityConfig(BaseModalityConfig):
        name: str = "test"

    return TestModalityConfig()


class MockModality(BaseModalityImplementation):
    """Mock modality for testing."""

    def __init__(self, config, *, rngs: nnx.Rngs):
        """Initialize with either BaseModalityConfig or ModalityConfig."""
        if isinstance(config, ModalityConfig):

            @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
            class TempConfig(BaseModalityConfig):
                name: str = config.name

            super().__init__(TempConfig(), rngs=rngs)
        else:
            super().__init__(config, rngs=rngs)

    def get_extensions(self, config: BaseConfig) -> dict[str, Any]:
        """Get modality-specific extensions with typed config."""
        if not isinstance(config, BaseConfig):
            raise TypeError(f"config must be a BaseConfig, got {type(config).__name__}")
        return {}


class TestModalityAdaptersUnifiedConfig:
    """Test modality adapters with unified configuration requirements."""

    def test_modality_get_extensions_requires_typed_config(self, valid_modality_config, rngs):
        """Test that Modality.get_extensions should require typed configuration."""
        modality = MockModality(config=valid_modality_config, rngs=rngs)

        # Test with valid typed config
        extensions = modality.get_extensions(config=valid_modality_config)
        assert isinstance(extensions, dict)

    def test_legacy_modality_config_rejected(self, rngs):
        """Test that legacy modality config classes are rejected."""

        class LegacyModalityConfig:
            def __init__(self):
                self.name = "legacy"
                self.modality_name = "legacy_modality"

        legacy_config = LegacyModalityConfig()

        try:
            MockModality(config=legacy_config, rngs=rngs)
            pytest.fail("BaseModalityImplementation should reject non-typed configs")
        except (TypeError, AttributeError):
            pass

    def test_modality_implementation_requires_modality_configuration(self, rngs):
        """Test that BaseModalityImplementation requires ModalityConfig."""
        with pytest.raises(TypeError, match="config must be"):
            BaseModalityImplementation(config={"name": "test"}, rngs=rngs)
