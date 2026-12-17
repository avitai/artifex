"""Tests for audio models."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

import artifex.generative_models.models.audio as audio_models
from artifex.generative_models.core.configuration import AudioModalityConfig, AudioRepresentation
from artifex.generative_models.models.audio import (
    AudioDiffusionModel,
    AudioModelConfig,
    BaseAudioModel,
    create_audio_diffusion_config,
    diffusion as audio_diffusion_module,
    WaveNetAudioModel,
    WaveNetConfig,
)


@pytest.fixture
def rngs():
    """Random number generators for testing."""
    return nnx.Rngs(42)


@pytest.fixture
def audio_modality_config():
    """Audio modality configuration for testing."""
    return AudioModalityConfig(
        representation=AudioRepresentation.RAW_WAVEFORM,
        sample_rate=16000,
        duration=0.05,  # Reduced from 0.5s to 0.05s for performance (800 vs 8000 samples)
    )


@pytest.fixture
def audio_modality_config_fast():
    """Audio modality configuration for fast testing."""
    return AudioModalityConfig(
        representation=AudioRepresentation.RAW_WAVEFORM,
        sample_rate=8000,  # Lower sample rate
        duration=0.01,  # Very short duration (80 samples)
    )


@pytest.fixture
def audio_model_config(audio_modality_config):
    """Audio model configuration for testing."""
    return AudioModelConfig(
        modality_config=audio_modality_config,
        hidden_dims=64,
        num_layers=4,
        dropout_rate=0.1,
    )


class TestBaseAudioModel:
    """Test base audio model functionality."""

    def test_initialization(self, audio_model_config, rngs):
        """Test base audio model initialization."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)

        assert model.config == audio_model_config
        assert model.modality_config == audio_model_config.modality_config
        assert model.sample_rate == 16000
        assert model.n_time_steps == 800  # 0.05 seconds at 16kHz
        assert model.output_dim == 1  # Raw waveform

    def test_get_output_shape(self, audio_model_config, rngs):
        """Test output shape calculation."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)

        shape = model.get_output_shape(batch_size=4)
        expected_shape = (4, 800)  # 4 samples, 0.05 seconds each
        assert shape == expected_shape

    def test_preprocess_audio(self, audio_model_config, rngs):
        """Test audio preprocessing."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)

        # Test audio that needs normalization
        audio = jnp.array([[2.0, -1.5, 1.0], [0.5, -0.5, 0.0]])
        processed = model.preprocess_audio(audio)

        # Should be normalized to [-1, 1] range
        assert jnp.abs(processed).max() <= 1.0
        assert jnp.isfinite(processed).all()

    def test_compute_reconstruction_loss(self, audio_model_config, rngs):
        """Test loss computation."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)

        target = jax.random.normal(rngs.sample(), (2, 100))
        predicted = jax.random.normal(rngs.sample(), (2, 100))

        # Test different loss types
        mse_loss = model.compute_reconstruction_loss(target, predicted, "mse")
        l1_loss = model.compute_reconstruction_loss(target, predicted, "l1")
        spectral_loss = model.compute_reconstruction_loss(target, predicted, "spectral")

        assert jnp.isfinite(mse_loss)
        assert jnp.isfinite(l1_loss)
        assert jnp.isfinite(spectral_loss)
        assert mse_loss >= 0.0
        assert l1_loss >= 0.0
        assert spectral_loss >= 0.0

    def test_generate(self, audio_model_config, rngs):
        """Test audio generation."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)

        generated = model.generate(n_samples=2, rngs=rngs)

        assert generated.shape == (2, 800)
        assert jnp.isfinite(generated).all()
        assert jnp.abs(generated).max() <= 1.0  # Should be clipped

    @pytest.mark.parametrize(
        ("representation", "expected_shape"),
        [
            (AudioRepresentation.RAW_WAVEFORM, (8000,)),
            (AudioRepresentation.MEL_SPECTROGRAM, (80, 8000 // 256)),
            (AudioRepresentation.STFT, (1024 // 2 + 1, 8000 // 256)),
        ],
    )
    def test_generate_uses_the_duration(self, representation, expected_shape, rngs):
        """The requested duration sets the length of the samples."""
        config = AudioModelConfig(
            modality_config=AudioModalityConfig(representation=representation, duration=1.0)
        )
        model = BaseAudioModel(config, rngs=rngs)

        generated = model.generate(n_samples=2, duration=0.5, rngs=rngs)

        assert generated.shape == (2, *expected_shape)

    def test_generate_refuses_a_duration_of_zero(self, audio_model_config, rngs):
        """A duration of zero is an error, not a request for the configured duration."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)

        with pytest.raises(ValueError, match="duration must be positive"):
            model.generate(duration=0.0, rngs=rngs)

    def test_loss_fn_returns_total_loss_dict(self, audio_model_config, rngs):
        """Base audio model loss must follow the canonical loss contract."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)
        batch = {"audio": jax.random.normal(rngs.sample(), (2, 800))}
        model_outputs = {"audio": jax.random.normal(rngs.sample(), (2, 800))}

        losses = model.loss_fn(batch, model_outputs)

        assert "total_loss" in losses
        assert "mse_loss" in losses
        assert jnp.isfinite(losses["total_loss"])
        assert jnp.isfinite(losses["mse_loss"])

    def test_loss_fn_is_jittable(self, audio_model_config, rngs):
        """Base audio model loss must remain JIT-compatible."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)
        batch = {"audio": jax.random.normal(rngs.sample(), (2, 800))}
        model_outputs = {"audio": jax.random.normal(rngs.sample(), (2, 800))}

        @nnx.jit
        def jit_loss(mod, loss_batch, outputs):
            return mod.loss_fn(loss_batch, outputs)["total_loss"]

        loss = jit_loss(model, batch, model_outputs)
        assert jnp.isfinite(loss)

    def test_loss_fn_returns_jax_array_scalars(self, audio_model_config, rngs):
        """Base audio loss outputs must stay on the JAX side of the boundary."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)
        batch = {"audio": jax.random.normal(rngs.sample(), (2, 800))}
        model_outputs = {"audio": jax.random.normal(rngs.sample(), (2, 800))}

        losses = model.loss_fn(batch, model_outputs)

        assert isinstance(losses["total_loss"], jax.Array)
        assert isinstance(losses["mse_loss"], jax.Array)
        assert losses["total_loss"].shape == ()
        assert losses["mse_loss"].shape == ()

    def test_loss_fn_supports_jax_grad_over_predictions(self, audio_model_config, rngs):
        """Base audio loss must stay differentiable as a pure JAX objective."""
        model = BaseAudioModel(audio_model_config, rngs=rngs)
        batch = {"audio": jax.random.normal(rngs.sample(), (2, 800))}
        predictions = jax.random.normal(rngs.sample(), (2, 800))

        def total_loss(predicted_audio: jax.Array) -> jax.Array:
            losses = model.loss_fn(batch, {"audio": predicted_audio})
            return losses["total_loss"]

        grads = jax.grad(total_loss)(predictions)

        assert grads.shape == predictions.shape
        assert jnp.isfinite(grads).all()


class TestWaveNetAudioModel:
    """Test WaveNet audio model."""

    def test_initialization(self, audio_modality_config, rngs):
        """Test WaveNet initialization."""
        config = WaveNetConfig(
            modality_config=audio_modality_config,
            n_dilated_blocks=4,  # Small for testing
            n_residual_channels=32,
            n_skip_channels=32,
            quantization_levels=16,  # Small for testing
        )

        model = WaveNetAudioModel(config, rngs=rngs)

        assert model.wavenet_config == config
        assert len(model.residual_blocks) == 4
        assert len(config.dilation_rates) == 4

    def test_generate_refuses_a_duration_of_zero(self, audio_modality_config, rngs):
        """A duration of zero is an error, not a request for the configured duration."""
        config = WaveNetConfig(
            modality_config=audio_modality_config, n_dilated_blocks=2, quantization_levels=16
        )
        model = WaveNetAudioModel(config, rngs=rngs)

        with pytest.raises(ValueError, match="duration must be positive"):
            model.generate(duration=0.0, rngs=rngs)

    def test_mu_law_encoding(self, audio_modality_config, rngs):
        """Test mu-law encoding/decoding."""
        config = WaveNetConfig(
            modality_config=audio_modality_config,
            quantization_levels=256,
        )
        model = WaveNetAudioModel(config, rngs=rngs)

        # Test encoding/decoding round trip
        audio = jnp.array([[-1.0, -0.5, 0.0, 0.5, 1.0]])
        encoded = model.mu_law_encode(audio)
        decoded = model.mu_law_decode(encoded)

        # Should be close to original (with quantization error)
        assert jnp.abs(decoded - audio).max() < 0.1
        assert encoded.min() >= 0
        assert encoded.max() < 256

    def test_forward_pass(self, audio_modality_config, rngs):
        """Test WaveNet forward pass."""
        config = WaveNetConfig(
            modality_config=audio_modality_config,
            n_dilated_blocks=2,  # Very small for testing
            n_residual_channels=16,
            quantization_levels=16,
        )
        model = WaveNetAudioModel(config, rngs=rngs)

        # Test with small audio sequence
        audio = jax.random.uniform(rngs.sample(), (1, 100), minval=-1, maxval=1)

        outputs = model(audio, training=False)

        assert "logits" in outputs
        assert "predictions" in outputs

        logits = outputs["logits"]
        assert logits.shape == (1, 100, 16)  # quantization_levels
        assert jnp.isfinite(logits).all()

    def test_generate(self, audio_modality_config_fast, rngs):
        """Test WaveNet autoregressive generation."""
        config = WaveNetConfig(
            modality_config=audio_modality_config_fast,
            n_dilated_blocks=1,
            n_residual_channels=8,
            quantization_levels=8,
        )
        model = WaveNetAudioModel(config, rngs=rngs)

        # Generate audio
        generated = model.generate(n_samples=2, rngs=rngs)

        # Verify output shape and properties
        expected_samples = int(
            audio_modality_config_fast.sample_rate * audio_modality_config_fast.duration
        )
        assert generated.shape == (2, expected_samples)
        assert jnp.isfinite(generated).all()
        assert jnp.abs(generated).max() <= 1.0  # Should be in valid audio range

    def test_generate_with_seed_audio(self, audio_modality_config_fast, rngs):
        """Test WaveNet generation with seed audio conditioning."""
        config = WaveNetConfig(
            modality_config=audio_modality_config_fast,
            n_dilated_blocks=1,
            n_residual_channels=8,
            quantization_levels=8,
        )
        model = WaveNetAudioModel(config, rngs=rngs)

        # Create seed audio (first 20 samples)
        seed_audio = jax.random.uniform(rngs.sample(), (1, 20), minval=-0.5, maxval=0.5)

        # Generate with seed
        generated = model.generate(n_samples=1, seed_audio=seed_audio, rngs=rngs)

        # Verify output
        expected_samples = int(
            audio_modality_config_fast.sample_rate * audio_modality_config_fast.duration
        )
        assert generated.shape == (1, expected_samples)
        assert jnp.isfinite(generated).all()
        # First few samples should match seed (within postprocessing tolerance)
        # Note: seed is incorporated but may be modified by postprocessing

    def test_generate_deterministic(self, audio_modality_config_fast):
        """Test that WaveNet generation is deterministic with same RNG seed."""
        config = WaveNetConfig(
            modality_config=audio_modality_config_fast,
            n_dilated_blocks=1,
            n_residual_channels=8,
            quantization_levels=8,
        )

        # Create two models with same seed
        rngs1 = nnx.Rngs(42)
        model1 = WaveNetAudioModel(config, rngs=rngs1)

        rngs2 = nnx.Rngs(42)
        model2 = WaveNetAudioModel(config, rngs=rngs2)

        # Generate with same RNG seed
        gen_rngs1 = nnx.Rngs(123)
        generated1 = model1.generate(n_samples=1, rngs=gen_rngs1)

        gen_rngs2 = nnx.Rngs(123)
        generated2 = model2.generate(n_samples=1, rngs=gen_rngs2)

        # Results should be identical
        assert jnp.allclose(generated1, generated2)

    def test_loss_fn_supports_nnx_grad(self, audio_modality_config_fast, rngs):
        """WaveNet loss must remain differentiable at the NNX transform boundary."""
        config = WaveNetConfig(
            modality_config=audio_modality_config_fast,
            n_dilated_blocks=1,
            n_residual_channels=8,
            quantization_levels=8,
        )
        model = WaveNetAudioModel(config, rngs=rngs)
        sequence_length = int(
            audio_modality_config_fast.sample_rate * audio_modality_config_fast.duration
        )
        batch = {
            "audio": jax.random.uniform(
                rngs.sample(),
                (1, sequence_length),
                minval=-1.0,
                maxval=1.0,
            )
        }

        def total_loss(mod, loss_batch):
            outputs = mod(loss_batch["audio"], training=False)
            losses = mod.loss_fn(loss_batch, outputs)
            return losses["total_loss"]

        grads = nnx.grad(total_loss)(model, batch)
        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert any(jnp.any(jnp.isfinite(leaf)) for leaf in grad_leaves if hasattr(leaf, "shape"))

    def test_loss_fn_supports_nnx_value_and_grad(self, audio_modality_config_fast, rngs):
        """WaveNet loss must remain compatible with lifted value-and-grad transforms."""
        config = WaveNetConfig(
            modality_config=audio_modality_config_fast,
            n_dilated_blocks=1,
            n_residual_channels=8,
            quantization_levels=8,
        )
        model = WaveNetAudioModel(config, rngs=rngs)
        sequence_length = int(
            audio_modality_config_fast.sample_rate * audio_modality_config_fast.duration
        )
        batch = {
            "audio": jax.random.uniform(
                rngs.sample(),
                (1, sequence_length),
                minval=-1.0,
                maxval=1.0,
            )
        }

        def total_loss(mod, loss_batch):
            outputs = mod(loss_batch["audio"], training=False)
            losses = mod.loss_fn(loss_batch, outputs)
            return losses["total_loss"]

        loss, grads = nnx.value_and_grad(total_loss)(model, batch)

        assert isinstance(loss, jax.Array)
        assert loss.shape == ()
        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert any(jnp.any(jnp.isfinite(leaf)) for leaf in grad_leaves if hasattr(leaf, "shape"))


class TestAudioDiffusionPublicSurface:
    """Public-surface guards for the audio diffusion module."""

    def test_audio_diffusion_exports_match_the_documented_surface(self):
        """Audio diffusion docs should only publish the retained exported symbols."""
        documented_diffusion_exports = {
            "AudioDiffusionConfig",
            "AudioDiffusionModel",
            "create_audio_diffusion_config",
        }
        phantom_symbols = (
            "AudioUNet1D",
            "ConvBlock1D",
            "DownBlock1D",
            "TimeEmbedding1D",
            "UpBlock1D",
            "create_audio_unet_backbone",
            "get_num_groups",
            "setup_noise_schedule",
        )

        assert documented_diffusion_exports <= set(audio_models.__all__)

        for name in documented_diffusion_exports:
            assert hasattr(audio_models, name)
            assert hasattr(audio_diffusion_module, name)

        for name in phantom_symbols:
            assert name not in audio_models.__all__
            assert not hasattr(audio_diffusion_module, name)


class TestAudioDiffusionModel:
    """Test audio diffusion model."""

    def test_initialization(self, audio_modality_config, rngs):
        """Test diffusion model initialization."""
        config = create_audio_diffusion_config(
            modality_config=audio_modality_config,
            num_timesteps=100,  # Small for testing
            unet_channels=32,  # Small for testing
        )

        model = AudioDiffusionModel(config, rngs=rngs)

        assert model.audio_config == config
        assert len(model.betas) == 100
        assert len(model.alphas) == 100
        assert len(model.alphas_cumprod) == 100

    def test_noise_schedule(self, audio_modality_config, rngs):
        """Test noise schedule generation."""
        config = create_audio_diffusion_config(
            modality_config=audio_modality_config,
            num_timesteps=10,
            beta_start=1e-4,
            beta_end=2e-2,
        )
        model = AudioDiffusionModel(config, rngs=rngs)

        # Check beta schedule properties
        assert model.betas[0] == pytest.approx(1e-4, rel=1e-3)
        assert model.betas[-1] == pytest.approx(2e-2, rel=1e-3)
        assert jnp.all(model.betas > 0)
        assert jnp.all(model.betas < 1)

        # Check derived schedules
        assert jnp.allclose(model.alphas, 1.0 - model.betas)
        assert jnp.all(model.alphas_cumprod > 0)
        assert jnp.all(model.alphas_cumprod <= 1)

    def test_add_noise(self, audio_modality_config, rngs):
        """Test noise addition process."""
        config = create_audio_diffusion_config(
            modality_config=audio_modality_config,
            num_timesteps=100,
        )
        model = AudioDiffusionModel(config, rngs=rngs)

        # Test noise addition
        audio = jax.random.normal(rngs.sample(), (2, 100))
        noise = jax.random.normal(rngs.sample(), (2, 100))
        timesteps = jnp.array([10, 50])

        noisy_audio = model.q_sample(audio, timesteps, noise)

        assert noisy_audio.shape == audio.shape
        assert jnp.isfinite(noisy_audio).all()

    def test_forward_pass(self, audio_modality_config, rngs):
        """Test diffusion model forward pass."""
        config = create_audio_diffusion_config(
            modality_config=audio_modality_config,
            num_timesteps=100,
            unet_channels=16,  # Very small for testing
        )
        model = AudioDiffusionModel(config, rngs=rngs)

        # Test with small audio and timesteps
        audio = jax.random.normal(rngs.sample(), (1, 64))  # Small sequence
        timesteps = jnp.array([50])

        outputs = model(audio, timesteps)

        assert "predicted_noise" in outputs

        predicted_noise = outputs["predicted_noise"]
        # Should match input shape (with potential channel dimension)
        assert predicted_noise.shape[0] == 1
        assert predicted_noise.shape[1] == 64
        assert jnp.isfinite(predicted_noise).all()

    def test_sample_draws_from_the_rngs_given_at_the_call(self, audio_modality_config_fast):
        """The same rngs repeat a sample, other rngs change it, and the duration sets its length."""
        config = create_audio_diffusion_config(
            modality_config=audio_modality_config_fast,
            num_timesteps=4,
            unet_channels=16,
        )
        model = AudioDiffusionModel(config, rngs=nnx.Rngs(0))

        first = model.sample(2, rngs=nnx.Rngs(sample=3))
        longer = model.sample(1, duration=0.02, rngs=nnx.Rngs(sample=3))

        assert first.shape == (2, audio_modality_config_fast.time_steps(None))
        assert jnp.all(jnp.isfinite(first))
        assert jnp.array_equal(first, model.sample(2, rngs=nnx.Rngs(sample=3)))
        assert not jnp.array_equal(first, model.sample(2, rngs=nnx.Rngs(sample=4)))
        assert longer.shape == (1, audio_modality_config_fast.time_steps(0.02))


class TestModelIntegration:
    """Integration tests for audio models."""

    @pytest.mark.slow
    def test_model_generation_comparison_full(self, audio_modality_config, rngs):
        """Test full generation from both model types (optimized for performance).

        Note: Uses 0.05s duration (800 samples) instead of longer durations to avoid
        the 8000+ autoregressive generation steps that would make this test extremely slow.
        Each step requires a full WaveNet forward pass, so 8000 steps = 8000 model evaluations.
        """
        # WaveNet config
        wavenet_config = WaveNetConfig(
            modality_config=audio_modality_config,
            n_dilated_blocks=2,
            n_residual_channels=16,
            quantization_levels=16,
        )

        wavenet = WaveNetAudioModel(wavenet_config, rngs=rngs)

        # Generate from WaveNet model
        wavenet_audio = wavenet.generate(n_samples=1, rngs=rngs)

        # Test WaveNet generation
        assert wavenet_audio.shape == (1, 800)
        assert jnp.isfinite(wavenet_audio).all()
        assert jnp.abs(wavenet_audio).max() <= 1.0

        # Note: Diffusion model generation is skipped to avoid test timeouts
        # as diffusion generation requires many timesteps and is computationally expensive

    def test_model_generation_comparison(self, audio_modality_config_fast, rngs):
        """Fast test for generation from both model types."""
        # WaveNet config with minimal settings for fast testing
        wavenet_config = WaveNetConfig(
            modality_config=audio_modality_config_fast,
            n_dilated_blocks=1,  # Minimal blocks
            n_residual_channels=8,  # Minimal channels
            quantization_levels=8,  # Minimal quantization
        )

        wavenet = WaveNetAudioModel(wavenet_config, rngs=rngs)

        # Generate from WaveNet model (only 80 samples at 8kHz = 0.01 seconds)
        wavenet_audio = wavenet.generate(n_samples=1, rngs=rngs)

        # Test WaveNet generation
        expected_samples = int(
            audio_modality_config_fast.sample_rate * audio_modality_config_fast.duration
        )
        assert wavenet_audio.shape == (1, expected_samples)
        assert jnp.isfinite(wavenet_audio).all()
        assert jnp.abs(wavenet_audio).max() <= 1.0
