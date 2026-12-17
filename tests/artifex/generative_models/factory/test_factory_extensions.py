"""Tests for factory extension integration."""

import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    ExtensionConfig,
    PointCloudConfig,
    PointCloudNetworkConfig,
    VAEConfig,
)
from artifex.generative_models.extensions.base import Extension, LossExtension, ModelExtension
from artifex.generative_models.extensions.registry import ExtensionsRegistry
from artifex.generative_models.factory import core, create_model, create_model_with_extensions


POINT_CLOUD = PointCloudConfig(
    name="cloud",
    network=PointCloudNetworkConfig(
        name="network", hidden_dims=(8,), activation="relu", embed_dim=8, num_heads=2, num_layers=1
    ),
    num_points=4,
)


class LearnedLoss(LossExtension):
    """A loss term with a trained parameter."""

    def __init__(self, config: ExtensionConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Start the scale at zero."""
        super().__init__(config, rngs=rngs)
        self.scale = nnx.Param(jnp.zeros(()))


@pytest.fixture
def registry(monkeypatch) -> ExtensionsRegistry:
    """Give the factory a registry of its own, so that no other test sees the entries."""
    registry = ExtensionsRegistry()
    monkeypatch.setattr(core, "get_extensions_registry", lambda: registry)
    return registry


class TestFactoryExtensionIntegration:
    """Test extension integration with model factory."""

    @pytest.fixture
    def rngs(self):
        """Create test rngs."""
        return nnx.Rngs(42)

    @pytest.fixture
    def vae_config(self):
        """Create a simple VAE config."""
        encoder = EncoderConfig(
            name="test_encoder",
            input_shape=(32, 32, 3),
            latent_dim=16,
            hidden_dims=(64, 32),
            activation="relu",
        )
        decoder = DecoderConfig(
            name="test_decoder",
            latent_dim=16,
            output_shape=(32, 32, 3),
            hidden_dims=(32, 64),
            activation="relu",
        )
        return VAEConfig(
            name="test_vae",
            encoder=encoder,
            decoder=decoder,
            encoder_type="dense",
        )

    @pytest.fixture
    def extension_configs(self):
        """Create extension configs for testing."""
        return {
            "test_ext_1": ExtensionConfig(name="test_ext_1", weight=1.0, enabled=True),
            "test_ext_2": ExtensionConfig(name="test_ext_2", weight=0.5, enabled=True),
        }

    def test_create_model_with_extensions_returns_tuple(
        self, vae_config, extension_configs, rngs, registry
    ):
        """Test that create_model_with_extensions returns model and extensions."""

        # Create a mock extension class
        class MockExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        # Register mock extension in registry
        registry.register_extension(
            "test_ext_1",
            MockExtension,
            modalities=["image"],
            capabilities=["test"],
        )
        registry.register_extension(
            "test_ext_2",
            MockExtension,
            modalities=["image"],
            capabilities=["test"],
        )

        model, extensions = create_model_with_extensions(
            vae_config,
            extensions_config=extension_configs,
            rngs=rngs,
        )

        assert model is not None
        assert isinstance(extensions, dict)
        assert len(extensions) == 2
        assert "test_ext_1" in extensions
        assert "test_ext_2" in extensions

    def test_create_model_with_no_extensions(self, vae_config, rngs):
        """Test that create_model_with_extensions works without extensions."""
        model, extensions = create_model_with_extensions(
            vae_config,
            extensions_config=None,
            rngs=rngs,
        )

        assert model is not None
        assert isinstance(extensions, dict)
        assert len(extensions) == 0

    def test_create_model_with_empty_extensions(self, vae_config, rngs):
        """Test that create_model_with_extensions works with empty extensions dict."""
        model, extensions = create_model_with_extensions(
            vae_config,
            extensions_config={},
            rngs=rngs,
        )

        assert model is not None
        assert isinstance(extensions, dict)
        assert len(extensions) == 0

    def test_create_model_still_works(self, vae_config, rngs):
        """Test that original create_model still works without extensions."""
        model = create_model(vae_config, rngs=rngs)

        assert model is not None
        # Should return just the model, not a tuple
        assert not isinstance(model, tuple)

    def test_extensions_have_correct_config(self, vae_config, rngs, registry):
        """Test that created extensions have the correct configuration."""

        class MockExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                return {}

        registry.register_extension(
            "weighted_ext",
            MockExtension,
            modalities=["image"],
            capabilities=["test"],
        )

        ext_config = ExtensionConfig(name="weighted_ext", weight=0.75, enabled=False)
        extension_configs = {"weighted_ext": ext_config}

        model, extensions = create_model_with_extensions(
            vae_config,
            extensions_config=extension_configs,
            rngs=rngs,
        )

        assert "weighted_ext" in extensions
        assert extensions["weighted_ext"].weight == 0.75
        assert extensions["weighted_ext"].enabled is False

    def test_the_model_holds_the_loss_extensions(self, vae_config, rngs, registry):
        """The model and the caller get one object, whose parameters an optimizer sees."""
        registry.register_extension("learned", LearnedLoss, ["image"], ["test"])
        registry.register_extension("state", Extension, ["image"], ["test"])

        names = ("learned", "state")
        model, extensions = create_model_with_extensions(
            vae_config,
            extensions_config={name: ExtensionConfig(name=name) for name in names},
            rngs=rngs,
        )

        assert set(extensions) == set(names)
        assert set(model.extensions) == {"learned"}
        assert model.extensions["learned"] is extensions["learned"]
        assert "learned" in nnx.state(model, nnx.Param)["extensions"]

    def test_extensions_the_model_has_are_kept(self, rngs, registry):
        """An extension given to the model directly stays beside the configured one."""
        registry.register_extension("learned", LearnedLoss, ["geometric"], ["test"])
        own = LearnedLoss(ExtensionConfig(name="own"))

        model, extensions = create_model_with_extensions(
            POINT_CLOUD,
            extensions_config={"learned": ExtensionConfig(name="learned")},
            rngs=rngs,
            extensions={"own": own},
        )

        assert dict(model.extensions) == {"own": own, "learned": extensions["learned"]}

    def test_a_name_the_model_uses_is_refused(self, rngs, registry):
        """A configured extension does not replace one the model already has."""
        registry.register_extension("learned", LearnedLoss, ["geometric"], ["test"])

        with pytest.raises(ValueError, match="already has extensions named .*learned"):
            create_model_with_extensions(
                POINT_CLOUD,
                extensions_config={"learned": ExtensionConfig(name="learned")},
                rngs=rngs,
                extensions={"learned": LearnedLoss(ExtensionConfig(name="learned"))},
            )
