"""Tests for the extensions registry system."""

import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    PotentialGuidanceConfig,
)
from artifex.generative_models.extensions.base import (
    BoxConstraintExtension,
    Extension,
    ModelExtension,
    PotentialGuidanceExtension,
)
from artifex.generative_models.extensions.registry import (
    ExtensionsRegistry,
    ExtensionType,
    get_extensions_registry,
)


class TestExtensionsRegistry:
    """Test the extensions registry functionality."""

    @pytest.fixture
    def rngs(self):
        """Create test rngs."""
        return nnx.Rngs(42)

    @pytest.fixture
    def registry(self):
        """Create a fresh registry for testing."""
        return ExtensionsRegistry()

    def test_registry_initialization(self, registry):
        """Test that registry initializes correctly."""
        # Should have core extensions registered
        extensions = registry.list_all_extensions()
        assert isinstance(extensions, dict)

    def test_get_extensions_for_modality(self, registry):
        """Test getting extensions by modality."""
        protein_extensions = registry.get_extensions_for_modality("protein")
        assert isinstance(protein_extensions, list)
        assert any("protein" in ext for ext in protein_extensions)

    def test_registry_exposes_shipped_extension_families(self, registry):
        """The shared registry should expose the shipped non-protein families too."""
        all_extensions = registry.list_all_extensions()

        expected_extension_names = {
            "protein_bond_length",
            "protein_bond_angle",
            "protein_backbone_constraint",
            "protein_dihedral_constraint",
            "protein_mixin",
            "box_constraint",
            "flat_bottom_constraint",
            "image_augmentation",
            "spectral_analysis",
            "temporal_analysis",
            "text_embeddings",
        }
        expected_modalities = {"protein", "geometric", "image", "audio", "text"}

        assert expected_extension_names <= set(all_extensions)
        assert expected_modalities <= set(registry.get_available_modalities())

    @pytest.mark.parametrize("modality", ["protein", "geometric", "image", "audio", "text"])
    def test_interval_constraints_serve_every_modality(self, registry, modality):
        """A bound on an output says nothing about what the output means."""
        names = registry.get_extensions_for_modality(modality)

        assert {"box_constraint", "flat_bottom_constraint"} <= set(names)

    def test_get_extensions_by_capability(self, registry):
        """Test getting extensions by capability."""
        # Test augmentation capability
        augmentation_extensions = registry.get_extensions_by_capability("augmentation")
        assert isinstance(augmentation_extensions, list)

    def test_every_shipped_extension_builds_with_its_default_config(self, registry, rngs):
        """Each registered extension builds from its name alone, with its own config type."""
        for name in registry.list_all_extensions():
            extension = registry.create_extension(name, rngs=rngs)

            assert isinstance(extension, Extension)
            assert extension.config.name == name

    def test_default_config_type_comes_from_the_registration(self, registry):
        """An extension registered with its config class needs no config to build."""
        registry.register_extension(
            "unit_box",
            BoxConstraintExtension,
            modalities=["image"],
            capabilities=["constraints"],
            extension_type=ExtensionType.CONSTRAINT,
            config_class=BoxConstraintConfig,
        )

        extension = registry.create_extension("unit_box")

        assert extension.config == BoxConstraintConfig(name="unit_box")

    def test_constructor_arguments_reach_the_extension(self, registry):
        """Arguments beyond the config, such as a potential, pass through."""

        def potential(z, *, t):
            del t
            return -0.5 * jnp.sum(z**2, axis=-1)

        registry.register_extension(
            "guidance",
            PotentialGuidanceExtension,
            modalities=["image"],
            capabilities=["guidance"],
            extension_type=ExtensionType.SAMPLING,
            config_class=PotentialGuidanceConfig,
        )

        extension = registry.create_extension("guidance", potential=potential)

        gradient = extension.gradient(jnp.array([[1.0, -2.0]]), t=jnp.zeros((1,), jnp.int32))
        assert jnp.array_equal(gradient, jnp.array([[-1.0, 2.0]]))

    def test_config_class_must_be_an_extension_config(self, registry):
        """A registration with an unrelated config class is refused."""
        with pytest.raises(TypeError, match="config_class"):
            registry.register_extension(
                "bad", BoxConstraintExtension, ["image"], ["constraints"], config_class=dict
            )

    def test_extension_info(self, registry):
        """Test getting extension information."""
        extensions = registry.list_all_extensions()

        if extensions:
            ext_name = list(extensions.keys())[0]
            info = registry.get_extension_info(ext_name)

            assert "modalities" in info
            assert "capabilities" in info
            assert "description" in info
            assert "registered_at" in info

    def test_validate_extension_compatibility(self, registry):
        """Test extension compatibility validation."""
        extensions = registry.list_all_extensions()

        if extensions:
            ext_names = list(extensions.keys())[:2]  # Test first 2 extensions
            compatibility = registry.validate_extension_compatibility(ext_names, "molecular")

            assert isinstance(compatibility, dict)
            assert len(compatibility) == len(ext_names)

    def test_search_extensions(self, registry):
        """Test extension search functionality."""
        # Search by modality
        results = registry.search_extensions(modality="molecular")
        assert isinstance(results, list)

        # Search by capability
        results = registry.search_extensions(capability="validation")
        assert isinstance(results, list)

    def test_get_available_modalities(self, registry):
        """Test getting available modalities."""
        modalities = registry.get_available_modalities()
        assert isinstance(modalities, list)
        assert all(isinstance(mod, str) for mod in modalities)

    def test_get_available_capabilities(self, registry):
        """Test getting available capabilities."""
        capabilities = registry.get_available_capabilities()
        assert isinstance(capabilities, list)
        assert all(isinstance(cap, str) for cap in capabilities)

    def test_global_registry(self):
        """Test the global registry instance."""
        registry1 = get_extensions_registry()
        registry2 = get_extensions_registry()

        # Should return the same instance
        assert registry1 is registry2
        assert isinstance(registry1, ExtensionsRegistry)

    def test_create_extension_pipeline(self, registry, rngs):
        """Test creating an extension pipeline."""
        extensions = registry.list_all_extensions()

        if extensions:
            # Create a simple pipeline config as list of tuples
            ext_name = list(extensions.keys())[0]
            pipeline_config = [(ext_name, None)]  # None for default config

            pipeline = registry.create_extension_pipeline(pipeline_config, rngs=rngs)

            assert isinstance(pipeline, list)
            assert len(pipeline) == 1
            assert isinstance(pipeline[0], nnx.Module)

    def test_invalid_extension_creation(self, registry, rngs):
        """Test error handling for invalid extension creation."""
        with pytest.raises(ValueError):
            registry.create_extension("nonexistent_extension", rngs=rngs)

    def test_invalid_extension_info(self, registry):
        """Test error handling for invalid extension info request."""
        with pytest.raises(ValueError):
            registry.get_extension_info("nonexistent_extension")


class TestExtensionType:
    """Test ExtensionType enum and type-based filtering."""

    @pytest.fixture
    def rngs(self):
        """Create test rngs."""
        return nnx.Rngs(42)

    @pytest.fixture
    def registry(self):
        """Create a fresh registry for testing."""
        return ExtensionsRegistry()

    def test_extension_types(self):
        """The registry knows eight kinds of extension."""
        assert [kind.value for kind in ExtensionType] == [
            "model",
            "constraint",
            "augmentation",
            "sampling",
            "loss",
            "evaluation",
            "callback",
            "modality",
        ]

    def test_register_extension_with_type(self, registry, rngs):
        """Test registering an extension with explicit type."""

        class TestModelExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            name="test_model_ext",
            extension_class=TestModelExtension,
            extension_type=ExtensionType.MODEL,
            modalities=["test"],
            capabilities=["test_capability"],
            description="Test model extension",
        )

        info = registry.get_extension_info("test_model_ext")
        assert info["extension_type"] == "model"

    def test_get_extensions_by_type(self, registry, rngs):
        """Test filtering extensions by type."""

        class TestModelExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        class TestConstraintExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            name="test_model",
            extension_class=TestModelExtension,
            extension_type=ExtensionType.MODEL,
            modalities=["test"],
            capabilities=["test"],
        )

        registry.register_extension(
            name="test_constraint",
            extension_class=TestConstraintExtension,
            extension_type=ExtensionType.CONSTRAINT,
            modalities=["test"],
            capabilities=["test"],
        )

        model_extensions = registry.get_extensions_by_type(ExtensionType.MODEL)
        constraint_extensions = registry.get_extensions_by_type(ExtensionType.CONSTRAINT)

        assert "test_model" in model_extensions
        assert "test_constraint" not in model_extensions
        assert "test_constraint" in constraint_extensions
        assert "test_model" not in constraint_extensions

    def test_search_extensions_with_type(self, registry, rngs):
        """Test searching extensions with type filter."""

        class TestAugExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            name="test_aug",
            extension_class=TestAugExtension,
            extension_type=ExtensionType.AUGMENTATION,
            modalities=["image"],
            capabilities=["augmentation"],
        )

        results = registry.search_extensions(
            modality="image",
            extension_type=ExtensionType.AUGMENTATION,
        )

        assert "test_aug" in results

    def test_get_available_extension_types(self, registry, rngs):
        """Test getting all available extension types."""

        class TestExt(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            name="test_ext1",
            extension_class=TestExt,
            extension_type=ExtensionType.MODEL,
            modalities=["test"],
            capabilities=["test"],
        )

        registry.register_extension(
            name="test_ext2",
            extension_class=TestExt,
            extension_type=ExtensionType.SAMPLING,
            modalities=["test"],
            capabilities=["test"],
        )

        types = registry.get_available_extension_types()

        assert isinstance(types, list)
        assert ExtensionType.MODEL in types
        assert ExtensionType.SAMPLING in types

    def test_extension_info_includes_type(self, registry, rngs):
        """Test that extension info includes type field."""

        class TestExt(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            name="typed_ext",
            extension_class=TestExt,
            extension_type=ExtensionType.LOSS,
            modalities=["test"],
            capabilities=["test"],
        )

        info = registry.get_extension_info("typed_ext")
        assert "extension_type" in info
        assert info["extension_type"] == "loss"

    def test_list_extensions_includes_type(self, registry, rngs):
        """Test that list_all_extensions includes type in metadata."""

        class TestExt(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            name="list_test_ext",
            extension_class=TestExt,
            extension_type=ExtensionType.LOSS,
            modalities=["test"],
            capabilities=["test"],
        )

        all_exts = registry.list_all_extensions()
        assert "list_test_ext" in all_exts
        assert "extension_type" in all_exts["list_test_ext"]
        assert all_exts["list_test_ext"]["extension_type"] == "loss"
