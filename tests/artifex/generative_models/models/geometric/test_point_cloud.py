"""Tests for the PointCloudModel."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    ExtensionConfig,
    PointCloudConfig,
    PointCloudNetworkConfig,
)
from artifex.generative_models.extensions.base import Extension, ModelExtension
from artifex.generative_models.models.geometric import PointCloudModel


@pytest.fixture
def point_cloud_config():
    """Create a configuration for testing PointCloudModel."""
    network_config = PointCloudNetworkConfig(
        name="test_point_cloud_network",
        hidden_dims=(64, 64),
        activation="relu",
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        dropout_rate=0.1,
    )
    return PointCloudConfig(
        name="test_point_cloud",
        num_points=128,
        network=network_config,
    )


@pytest.fixture
def point_cloud_model(point_cloud_config):
    """Create a PointCloudModel instance for testing."""
    rngs = nnx.Rngs(params=jax.random.key(0), dropout=jax.random.key(1))
    return PointCloudModel(point_cloud_config, rngs=rngs)


class TestPointCloudModel:
    """Tests for the PointCloudModel class."""

    def test_init(self, point_cloud_model, point_cloud_config):
        """Test that a PointCloudModel can be initialized."""
        assert isinstance(point_cloud_model, PointCloudModel)
        assert point_cloud_model.embed_dim == point_cloud_config.network.embed_dim
        assert point_cloud_model.num_points == point_cloud_config.num_points

    def test_call(self, point_cloud_model):
        """Test the forward pass of a PointCloudModel."""
        batch_size = 2
        input_dim = 3  # 3D coordinates

        # Create input point cloud
        x = jnp.ones((batch_size, point_cloud_model.num_points, input_dim))

        # Run forward pass
        outputs = point_cloud_model(x)

        # Check output shape matches input shape for coordinates
        assert outputs["positions"].shape == x.shape
        assert "embeddings" in outputs
        assert "extension_outputs" in outputs

    def test_generation_shapes(self, point_cloud_model):
        """Test shapes of generation outputs."""
        batch_size = 3

        # Call model's generation method
        generated = point_cloud_model.sample(
            n_samples=batch_size, rngs=nnx.Rngs(params=jax.random.key(2))
        )

        # Check shape
        assert generated.shape[0] == batch_size
        assert generated.shape[1] == point_cloud_model.num_points
        assert generated.shape[2] == 3  # 3D coordinates

    def test_with_deterministic(self, point_cloud_model):
        """Test model in eval mode."""
        batch_size = 2
        input_dim = 3

        # Create input point cloud
        x = jnp.ones((batch_size, point_cloud_model.num_points, input_dim))

        # Run in eval mode (for inference)
        point_cloud_model.eval()
        outputs1 = point_cloud_model(x)
        outputs2 = point_cloud_model(x)

        # Check shape
        assert outputs1["positions"].shape == x.shape

        # Deterministic runs should be identical
        assert jnp.allclose(outputs1["positions"], outputs2["positions"])

    def test_with_rngs(self, point_cloud_model):
        """Test model with explicit RNGs."""
        batch_size = 2
        input_dim = 3

        # Create input point cloud
        x = jnp.ones((batch_size, point_cloud_model.num_points, input_dim))

        # Run without rngs parameter (removed in refactoring)
        outputs = point_cloud_model(x)

        # Check shape
        assert outputs["positions"].shape == x.shape

    def test_generate_rejects_dead_temperature_knob(self, point_cloud_model):
        """The retained point-cloud surface should reject unsupported generation kwargs."""
        with pytest.raises(TypeError):
            point_cloud_model.generate(
                n_samples=2,
                rngs=nnx.Rngs(params=jax.random.key(3)),
                temperature=0.8,
            )

    def test_get_loss_fn_uses_generic_total_loss_contract(self, point_cloud_model):
        """Point-cloud runtime loss should stay on the generic reconstruction contract."""
        batch_size = 2
        target = jnp.zeros((batch_size, point_cloud_model.num_points, 3))
        point_cloud_model.eval()
        outputs = point_cloud_model(jnp.ones_like(target))

        losses = point_cloud_model.get_loss_fn()({"target": target}, outputs)

        assert set(losses) == {"total_loss", "mse_loss"}
        assert jnp.isfinite(losses["total_loss"])
        assert jnp.isfinite(losses["mse_loss"])
        assert jnp.allclose(losses["total_loss"], losses["mse_loss"])

    def test_only_model_extensions_run_in_the_forward_pass(self, point_cloud_config):
        """The model holds every extension and calls the model extensions."""

        class Called(ModelExtension):
            def __call__(self, *args, **kwargs):
                return {"called": jnp.array(True)}

        class Uncalled(Extension):
            def __call__(self, *args, **kwargs):
                raise AssertionError("not a model extension")

        model = PointCloudModel(
            point_cloud_config,
            extensions={
                "called": Called(ExtensionConfig(name="called")),
                "uncalled": Uncalled(ExtensionConfig(name="uncalled")),
            },
            rngs=nnx.Rngs(params=0, dropout=1),
        )

        outputs = model(jnp.ones((2, point_cloud_config.num_points, 3)))

        assert set(model.extensions) == {"called", "uncalled"}
        assert set(outputs["extension_outputs"]) == {"called"}
