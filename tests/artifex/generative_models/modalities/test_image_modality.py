"""Tests for image modality implementation.

Following Test-Driven Development principles:
- Tests define expected behavior
- Tests verify all functionality
- Tests cover edge cases
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
)
from artifex.generative_models.factory import ModelFactory
from artifex.generative_models.modalities.image import (
    AugmentationProcessor,
    compute_image_metrics,
    ImageModality,
    ImageModalityAdapter,
    ImageModalityConfig,
    ImageRepresentation,
    MultiScaleProcessor,
)
from artifex.generative_models.modalities.registry import (
    _MODALITY_REGISTRY,
    get_modality,
)


@pytest.fixture(autouse=True)
def setup_registry():
    """Ensure modality registry is properly setup for tests."""
    # Save original registry state
    original = _MODALITY_REGISTRY.copy()

    # Ensure ImageModality is registered
    if "image" not in _MODALITY_REGISTRY:
        from artifex.generative_models.modalities.image.base import ImageModality

        _MODALITY_REGISTRY["image"] = ImageModality

    yield

    # Restore original registry state
    _MODALITY_REGISTRY.clear()
    _MODALITY_REGISTRY.update(original)


class TestImageModalityConfig:
    """Test image modality configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ImageModalityConfig()

        assert config.representation == ImageRepresentation.RGB
        assert config.height == 64
        assert config.width == 64  # Should default to height
        assert config.channels == 3  # Should be auto-determined from RGB
        assert config.normalize is True
        assert config.augmentation is False
        assert config.resize_method == "bilinear"

    def test_grayscale_config(self):
        """Test grayscale configuration."""
        config = ImageModalityConfig(
            representation=ImageRepresentation.GRAYSCALE,
            height=128,
        )

        assert config.channels == 1
        assert config.width == 128  # Should default to height

    def test_rgba_config(self):
        """Test RGBA configuration."""
        config = ImageModalityConfig(
            representation=ImageRepresentation.RGBA,
            height=256,
            width=512,
        )

        assert config.channels == 4
        assert config.width == 512  # Should use specified width

    def test_config_is_frozen_and_supports_from_dict(self):
        """Image runtime config should use the frozen typed config standard."""
        config = ImageModalityConfig.from_dict(
            {
                "representation": "grayscale",
                "height": 128,
            }
        )

        assert config.representation == ImageRepresentation.GRAYSCALE
        assert config.width == 128
        assert config.channels == 1

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.height = 64

    @pytest.mark.parametrize("field", ["height", "width", "channels"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_sizes_must_be_positive(self, field, value):
        """A size of zero or less would produce empty images."""
        with pytest.raises(ValueError, match=f"{field} must be a positive integer >= 1"):
            ImageModalityConfig(**{field: value})

    def test_resize_method_must_be_known(self):
        """An unknown method is refused when the configuration is built."""
        with pytest.raises(ValueError, match="resize_method must be one of"):
            ImageModalityConfig(resize_method="bilinaer")


class TestMultiScaleProcessor:
    """Resizing follows the configured method."""

    @staticmethod
    def stripes(size: int) -> jax.Array:
        """Return an image with one bright column in every four, so its mean is a quarter."""
        columns = (jnp.arange(size) % 4 == 0).astype(jnp.float32)
        return jnp.broadcast_to(columns[None, :, None], (size, size, 3))

    @staticmethod
    def processor(method: str) -> MultiScaleProcessor:
        """Return a processor that resizes with ``method``."""
        config = ImageModalityConfig(height=64, width=64, resize_method=method)
        return MultiScaleProcessor(config, rngs=nnx.Rngs(0))

    def test_bilinear_shrinking_averages_the_pixels_it_covers(self):
        """Shrinking by four keeps the brightness, so no column is skipped."""
        resized = self.processor("bilinear").resize_image(self.stripes(64), (16, 16))

        assert resized.shape == (16, 16, 3)
        # The first and last columns reach past the border and weigh fewer pixels.
        interior = resized[:, 1:-1]
        assert_forward_error(
            interior, jnp.full_like(interior, 0.25), condition=1.0, what="mean brightness"
        )

    def test_nearest_resizing_copies_pixels(self):
        """Nearest enlarging by two repeats each pixel and makes no new value."""
        image = jax.random.normal(jax.random.key(0), (4, 4, 3))

        resized = self.processor("nearest").resize_image(image, (8, 8))

        assert jnp.array_equal(resized, image.repeat(2, axis=0).repeat(2, axis=1))

    @pytest.mark.parametrize("scale", [32, 33])
    def test_smaller_scales_are_centered_in_the_largest(self, scale):
        """Combining pads a smaller scale to the largest, also by an odd number of pixels."""
        config = ImageModalityConfig(height=64, width=64)
        processor = MultiScaleProcessor(config, scales=[scale, 64], rngs=nnx.Rngs(0))

        combined = processor.combine_scales(
            processor.create_multi_scale_pyramid(jnp.ones((2, 64, 64, 3)))
        )

        assert combined.shape == (2, 2, 64, 64, 3)
        start = (64 - scale) // 2
        covered = combined[:, 0, :, :, 0] > 0
        expected = (
            jnp.zeros((64, 64), bool).at[start : start + scale, start : start + scale].set(True)
        )
        assert jnp.array_equal(covered, jnp.broadcast_to(expected, covered.shape))


class TestImageModality:
    """Test ImageModality class."""

    def test_initialization(self):
        """Test ImageModality initialization."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig()

        modality = ImageModality(config=config, rngs=rngs)

        assert modality.name == "image"
        assert modality.config == config

    def test_initialization_without_config(self):
        """Test ImageModality initialization without config."""
        rngs = nnx.Rngs(42)

        modality = ImageModality(rngs=rngs)

        assert modality.config is not None
        assert isinstance(modality.config, ImageModalityConfig)

    def test_image_shape_property(self):
        """Test image_shape property."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig(height=128, width=256, channels=3)

        modality = ImageModality(config=config, rngs=rngs)

        assert modality.image_shape == (128, 256, 3)

    def test_get_adapter_method(self):
        """Test get_adapter method."""
        rngs = nnx.Rngs(42)
        modality = ImageModality(rngs=rngs)

        adapter = modality.get_adapter("vae")

        assert adapter is not None
        assert isinstance(adapter, ImageModalityAdapter)

    def test_get_extensions_method(self):
        """Test get_extensions method."""
        rngs = nnx.Rngs(42)
        modality = ImageModality(rngs=rngs)

        extensions = modality.get_extensions({}, rngs=rngs)

        assert isinstance(extensions, dict)
        assert len(extensions) == 0  # Currently no extensions for image

    def test_generate_method(self):
        """Test generate method."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig(height=32, width=32, channels=3)
        modality = ImageModality(config=config, rngs=rngs)

        # Generate random images
        images = modality.generate(n_samples=4, rngs=rngs)

        assert images.shape == (4, 32, 32, 3)
        assert images.dtype == jnp.float32

    def test_loss_fn_uses_canonical_total_loss(self):
        """Image modality loss should follow the shared total_loss contract."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig(height=16, width=16, channels=3)
        modality = ImageModality(config=config, rngs=rngs)

        batch = {"images": jnp.ones((2, 16, 16, 3))}
        model_outputs = {"images": jnp.zeros((2, 16, 16, 3))}

        losses = modality.loss_fn(batch, model_outputs)

        assert "total_loss" in losses
        assert "mse" in losses
        assert jnp.isfinite(losses["total_loss"])

    def test_process_method(self):
        """Test process method for multi-modal fusion."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig(height=32, width=32, channels=3)
        modality = ImageModality(config=config, rngs=rngs)

        # Test with single image
        image = jnp.ones((32, 32, 3))
        processed = modality.process(image)

        assert processed.shape == (32 * 32 * 3,)  # Flattened

        # Test with batch
        batch = jnp.ones((4, 32, 32, 3))
        processed_batch = modality.process(batch)

        assert processed_batch.shape == (4, 32 * 32 * 3)


class TestImageHelperSurface:
    """Test the retained lightweight image helper contract."""

    def test_compute_image_metrics_supports_modality_local_metrics(self):
        """The helper layer should keep its documented modality-local metrics."""
        rngs = nnx.Rngs(42)
        generated = jnp.zeros((2, 32, 32, 3), dtype=jnp.float32)
        reference = jnp.ones_like(generated) * 0.25

        metrics = compute_image_metrics(
            generated,
            reference,
            metrics=["mse", "psnr", "ssim"],
            rngs=rngs,
        )

        assert set(metrics) == {"mse", "psnr", "ssim"}
        assert all(jnp.isfinite(jnp.array(value)) for value in metrics.values())

    def test_compute_image_metrics_defaults_to_real_calibrax_metrics(self):
        """Default ImageEvaluationSuite metrics omit the hand-made perceptual_distance stand-in."""
        rngs = nnx.Rngs(42)
        generated = jnp.ones((2, 32, 32, 3), dtype=jnp.float32)
        reference = jnp.ones((2, 32, 32, 3), dtype=jnp.float32) * 0.75

        metrics = compute_image_metrics(generated, reference, rngs=rngs)

        assert set(metrics) == {"mse", "psnr", "ssim"}
        with jax.enable_x64(True):
            g64 = jnp.asarray(np.asarray(generated), dtype=jnp.float64)
            r64 = jnp.asarray(np.asarray(reference), dtype=jnp.float64)
            mse_fn = lambda x, y: jnp.mean((x - y) ** 2)
            psnr_fn = lambda x, y: 10.0 * jnp.log10(1.0 / jnp.mean((x - y) ** 2))
            k_mse = float(mixed_condition_number(mse_fn, g64, r64))
            k_psnr = float(mixed_condition_number(psnr_fn, g64, r64))
        assert_forward_error(
            np.asarray(metrics["mse"], dtype=np.float32),
            np.asarray(0.0625, dtype=np.float64),
            condition=k_mse,
            what="default image MSE",
        )
        assert_forward_error(
            np.asarray(metrics["psnr"], dtype=np.float32),
            np.asarray(10.0 * np.log10(16.0), dtype=np.float64),
            condition=k_psnr,
            what="default image PSNR",
        )

    @pytest.mark.parametrize("metric_name", ["fid", "is", "lpips", "perceptual_distance"])
    def test_compute_image_metrics_rejects_benchmark_owned_metrics(self, metric_name):
        """Benchmark metrics should stay outside the image modality helper layer."""
        rngs = nnx.Rngs(42)
        generated = jnp.zeros((2, 32, 32, 3), dtype=jnp.float32)
        reference = jnp.ones_like(generated) * 0.25

        with pytest.raises(ValueError, match=f"Unknown metric: {metric_name}"):
            compute_image_metrics(generated, reference, metrics=[metric_name], rngs=rngs)

    def test_augmentation_processor_surface_matches_retained_runtime(self):
        """Only the retained flip-and-brightness augmentation helpers should exist here."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig(height=32, width=32, channels=3, augmentation=True)
        processor = AugmentationProcessor(config=config, rngs=rngs)
        images = jnp.ones((2, 32, 32, 3), dtype=jnp.float32) * 0.5

        augmented = processor.augment_batch(images, rngs=rngs)

        assert augmented.shape == images.shape
        assert jnp.isfinite(augmented).all()
        assert hasattr(processor, "random_flip")
        assert hasattr(processor, "random_brightness")


class TestImageModalityAdapter:
    """Test ImageModalityAdapter class."""

    def test_initialization(self):
        """Test adapter initialization."""
        adapter = ImageModalityAdapter()

        assert adapter.name == "image_adapter"
        assert adapter.modality == "image"

    def test_adapt_method(self):
        """Test adapt method."""
        adapter = ImageModalityAdapter()

        # Create a mock model
        class MockModel:
            pass

        model = MockModel()
        encoder = EncoderConfig(
            name="encoder",
            input_shape=(64, 64, 3),
            latent_dim=128,
            hidden_dims=(32,),
            activation="relu",
        )
        decoder = DecoderConfig(
            name="decoder",
            latent_dim=128,
            output_shape=(64, 64, 3),
            hidden_dims=(32,),
            activation="relu",
        )
        config = VAEConfig(
            name="test",
            encoder=encoder,
            decoder=decoder,
            encoder_type="dense",
        )

        adapted_model = adapter.adapt(model, config)

        # Should return model unchanged for now
        assert adapted_model is model


class TestModalityRegistry:
    """Test modality registry with image modality."""

    def test_get_modality_with_rngs(self):
        """Test getting image modality from registry with rngs."""
        rngs = nnx.Rngs(42)

        modality = get_modality("image", rngs=rngs)

        assert isinstance(modality, ImageModality)
        assert modality.name == "image"

    def test_get_modality_with_config(self):
        """Test getting image modality with config."""
        rngs = nnx.Rngs(42)
        config = ImageModalityConfig(height=128, width=256)

        modality = get_modality("image", config=config, rngs=rngs)

        assert isinstance(modality, ImageModality)
        # Note: Current implementation doesn't pass config through,
        # but this test defines expected behavior


class TestFactoryWithModality:
    """Test factory integration with image modality."""

    def test_create_vae_with_image_modality(self):
        """Test creating VAE with image modality."""
        rngs = nnx.Rngs(params=0, dropout=1, sample=2)
        factory = ModelFactory()

        encoder = EncoderConfig(
            name="encoder",
            input_shape=(64, 64, 3),
            latent_dim=128,
            hidden_dims=(32, 64),
            activation="relu",
        )
        decoder = DecoderConfig(
            name="decoder",
            latent_dim=128,
            output_shape=(64, 64, 3),
            hidden_dims=(64, 32),
            activation="relu",
        )
        config = VAEConfig(
            name="test_vae",
            encoder=encoder,
            decoder=decoder,
            encoder_type="dense",
            kl_weight=1.0,
        )

        # Create model with image modality
        model = factory.create(config=config, modality="image", rngs=rngs)

        assert model is not None
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")
        assert hasattr(model, "latent_dim")
        assert model.latent_dim == 128

    def test_create_model_without_modality(self):
        """Test creating model without modality."""
        rngs = nnx.Rngs(params=0, dropout=1, sample=2)
        factory = ModelFactory()

        encoder = EncoderConfig(
            name="encoder",
            input_shape=(64, 64, 3),
            latent_dim=128,
            hidden_dims=(32, 64),
            activation="relu",
        )
        decoder = DecoderConfig(
            name="decoder",
            latent_dim=128,
            output_shape=(64, 64, 3),
            hidden_dims=(64, 32),
            activation="relu",
        )
        config = VAEConfig(
            name="test_vae",
            encoder=encoder,
            decoder=decoder,
            encoder_type="dense",
            kl_weight=1.0,
        )

        # Create model without modality
        model = factory.create(config=config, rngs=rngs)

        assert model is not None
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")


class TestEndToEndIntegration:
    """Test end-to-end integration scenarios."""

    def test_complete_workflow(self):
        """Test complete workflow from config to model generation."""
        # 1. Create configuration
        ImageModalityConfig(
            representation=ImageRepresentation.RGB,
            height=32,
            width=32,
            channels=3,
        )

        encoder = EncoderConfig(
            name="encoder",
            input_shape=(32, 32, 3),
            latent_dim=64,
            hidden_dims=(16, 32),
            activation="relu",
        )
        decoder = DecoderConfig(
            name="decoder",
            latent_dim=64,
            output_shape=(32, 32, 3),
            hidden_dims=(32, 16),
            activation="relu",
        )
        model_config = VAEConfig(
            name="test_integration",
            encoder=encoder,
            decoder=decoder,
            encoder_type="dense",
            kl_weight=1.0,
        )

        # 2. Create model with factory
        rngs = nnx.Rngs(params=0, dropout=1, sample=2)
        factory = ModelFactory()
        model = factory.create(config=model_config, modality="image", rngs=rngs)

        # 3. Test model functionality
        assert model is not None

        # Test encoding
        test_images = jax.random.normal(rngs.sample(), (4, 32, 32, 3))
        mean, log_var = model.encode(test_images)

        assert mean.shape == (4, 64)
        assert log_var.shape == (4, 64)

        # Test decoding
        z = model.reparameterize(mean, log_var, rngs=rngs)
        reconstructed = model.decode(z)

        assert reconstructed.shape == test_images.shape

    def test_modality_adapter_in_workflow(self):
        """Test that modality adapter is correctly applied in workflow."""
        rngs = nnx.Rngs(params=0, dropout=1, sample=2)

        # Get modality and adapter
        modality = get_modality("image", rngs=rngs)
        adapter = modality.get_adapter("vae")

        assert isinstance(adapter, ImageModalityAdapter)
        assert adapter.modality == "image"

        # Test adapter with config (using VAEConfig now)
        encoder = EncoderConfig(
            name="encoder",
            input_shape=(64, 64, 3),
            latent_dim=128,
            hidden_dims=(32,),
            activation="relu",
        )
        decoder = DecoderConfig(
            name="decoder",
            latent_dim=128,
            output_shape=(64, 64, 3),
            hidden_dims=(32,),
            activation="relu",
        )
        config = VAEConfig(
            name="test_adapter",
            encoder=encoder,
            decoder=decoder,
            encoder_type="dense",
        )

        # Mock model for testing
        class MockVAE:
            def __init__(self):
                self.adapted = False

        model = MockVAE()
        adapted = adapter.adapt(model, config)

        # Currently adapter returns model unchanged
        assert adapted is model
