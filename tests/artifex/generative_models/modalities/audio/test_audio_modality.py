"""Tests for audio modality implementation."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from datarax.core.index_words import to_words
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import AudioModalityConfig, AudioRepresentation
from artifex.generative_models.modalities.audio import (
    AudioMetrics,
    AudioModality,
    compute_audio_metrics,
    create_audio_dataset,
    create_audio_modality,
    SpectrogramProcessor,
)


@pytest.fixture
def rngs():
    """Random number generators for testing."""
    return nnx.Rngs(42)


@pytest.fixture
def audio_config():
    """Default audio configuration for testing."""
    return AudioModalityConfig(
        representation=AudioRepresentation.RAW_WAVEFORM,
        sample_rate=16000,
        duration=1.0,  # Short duration for tests
    )


class TestAudioModalityConfig:
    """Test audio modality configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = AudioModalityConfig()

        assert config.representation == AudioRepresentation.RAW_WAVEFORM
        assert config.sample_rate == 16000
        assert config.n_mel_channels == 80
        assert config.hop_length == 256
        assert config.n_fft == 1024
        assert config.duration == 2.0
        assert config.normalize is True

    def test_custom_config(self):
        """Test custom configuration values."""
        config = AudioModalityConfig(
            representation=AudioRepresentation.MEL_SPECTROGRAM,
            sample_rate=22050,
            duration=3.0,
            normalize=False,
        )

        assert config.representation == AudioRepresentation.MEL_SPECTROGRAM
        assert config.sample_rate == 22050
        assert config.duration == 3.0
        assert config.normalize is False

    def test_config_is_frozen_and_supports_from_dict(self):
        """Audio runtime config should use the frozen typed config standard."""
        config = AudioModalityConfig.from_dict(
            {
                "representation": "stft",
                "sample_rate": 22050,
                "duration": 1.5,
            }
        )

        assert config.representation == AudioRepresentation.STFT
        assert config.sample_rate == 22050
        assert config.duration == 1.5

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.sample_rate = 44100

    @pytest.mark.parametrize("field", ["sample_rate", "n_mel_channels", "hop_length", "n_fft"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_sizes_must_be_positive(self, field, value):
        """A size of zero or less would produce empty audio or fail inside the transform."""
        with pytest.raises(ValueError, match=f"{field} must be a positive integer >= 1"):
            AudioModalityConfig(**{field: value})

    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_duration_must_be_positive(self, value):
        """A non-positive duration would produce empty audio."""
        with pytest.raises(ValueError, match="duration must be positive"):
            AudioModalityConfig(duration=value)


class TestAudioModality:
    """Test audio modality base class."""

    def test_initialization(self, audio_config, rngs):
        """Test audio modality initialization."""
        modality = AudioModality(config=audio_config, rngs=rngs)

        assert modality.config == audio_config
        assert modality.n_time_steps == 16000  # 1 second at 16kHz
        assert modality.n_time_frames == 16000 // 256  # hop_length = 256

    def test_output_shape_waveform(self, rngs):
        """Test output shape for waveform representation."""
        config = AudioModalityConfig(
            representation=AudioRepresentation.RAW_WAVEFORM,
            duration=1.0,
        )
        modality = AudioModality(config=config, rngs=rngs)

        expected_shape = (16000,)  # 1 second at 16kHz
        assert modality.output_shape == expected_shape

    def test_output_shape_mel_spectrogram(self, rngs):
        """Test output shape for mel-spectrogram representation."""
        config = AudioModalityConfig(
            representation=AudioRepresentation.MEL_SPECTROGRAM,
            duration=1.0,
            n_mel_channels=80,
            hop_length=256,
        )
        modality = AudioModality(config=config, rngs=rngs)

        n_frames = 16000 // 256  # duration * sample_rate / hop_length
        expected_shape = (80, n_frames)
        assert modality.output_shape == expected_shape

    def test_generate_waveform(self, audio_config, rngs):
        """Test generation of waveform audio."""
        modality = AudioModality(config=audio_config, rngs=rngs)

        generated = modality.generate(n_samples=2, rngs=rngs)

        assert generated.shape == (2, 16000)  # 2 samples, 1 second each
        assert jnp.isfinite(generated).all()
        assert jnp.abs(generated).max() <= 1.0  # Should be normalized

    def test_generate_mel_spectrogram(self, rngs):
        """Test generation of mel-spectrogram audio."""
        config = AudioModalityConfig(
            representation=AudioRepresentation.MEL_SPECTROGRAM,
            duration=1.0,
        )
        modality = AudioModality(config=config, rngs=rngs)

        generated = modality.generate(n_samples=2, rngs=rngs)

        n_frames = 16000 // 256
        assert generated.shape == (2, 80, n_frames)
        assert jnp.isfinite(generated).all()

    def test_generate_custom_duration(self, audio_config, rngs):
        """Test generation with custom duration."""
        modality = AudioModality(config=audio_config, rngs=rngs)

        generated = modality.generate(n_samples=1, duration=0.5, rngs=rngs)

        assert generated.shape == (1, 8000)  # 0.5 seconds at 16kHz

    @pytest.mark.parametrize(
        ("representation", "expected_shape"),
        [
            (AudioRepresentation.RAW_WAVEFORM, (8000,)),
            (AudioRepresentation.MEL_SPECTROGRAM, (80, 8000 // 256)),
            (AudioRepresentation.STFT, (1024 // 2 + 1, 8000 // 256)),
        ],
    )
    def test_generate_uses_the_duration_in_every_representation(
        self, representation, expected_shape, rngs
    ):
        """The requested duration sets the length of waveforms and spectrograms."""
        config = AudioModalityConfig(representation=representation, duration=1.0)
        modality = AudioModality(config=config, rngs=rngs)

        generated = modality.generate(n_samples=2, duration=0.5, rngs=rngs)

        assert generated.shape == (2, *expected_shape)

    def test_generate_refuses_a_duration_of_zero(self, audio_config, rngs):
        """A duration of zero is an error, not a request for the configured duration."""
        modality = AudioModality(config=audio_config, rngs=rngs)

        with pytest.raises(ValueError, match="duration must be positive"):
            modality.generate(duration=0.0, rngs=rngs)

    def test_loss_fn(self, audio_config, rngs):
        """Test loss function computation."""
        modality = AudioModality(config=audio_config, rngs=rngs)

        # Create mock batch and model outputs
        batch_size = 4
        audio_length = 16000

        batch = {"audio": jax.random.normal(rngs.sample(), (batch_size, audio_length))}

        model_outputs = {"audio": jax.random.normal(rngs.sample(), (batch_size, audio_length))}

        losses = modality.loss_fn(batch, model_outputs)

        assert "total_loss" in losses
        assert "mse" in losses
        assert jnp.isscalar(losses["total_loss"])
        assert jnp.isfinite(losses["total_loss"])
        assert losses["total_loss"] >= 0.0

    def test_loss_fn_is_jittable(self, audio_config, rngs):
        """Audio modality loss must stay compatible with JAX/NNX transforms."""
        modality = AudioModality(config=audio_config, rngs=rngs)
        batch = {"audio": jax.random.normal(rngs.sample(), (2, 16000))}
        model_outputs = {"audio": jax.random.normal(rngs.sample(), (2, 16000))}

        @nnx.jit
        def jit_loss(mod, loss_batch, outputs):
            return mod.loss_fn(loss_batch, outputs)["total_loss"]

        loss = jit_loss(modality, batch, model_outputs)
        assert jnp.isfinite(loss)


class TestCreateAudioModality:
    """Test audio modality factory function."""

    def test_create_with_defaults(self, rngs):
        """Test creating audio modality with default parameters."""
        modality = create_audio_modality(rngs=rngs)

        assert isinstance(modality, AudioModality)
        assert modality.config.representation == AudioRepresentation.RAW_WAVEFORM
        assert modality.config.sample_rate == 16000
        assert modality.config.duration == 2.0

    def test_create_with_string_representation(self, rngs):
        """Test creating with string representation."""
        modality = create_audio_modality(representation="mel_spectrogram", rngs=rngs)

        assert modality.config.representation == AudioRepresentation.MEL_SPECTROGRAM

    def test_create_with_custom_params(self, rngs):
        """Test creating with custom parameters."""
        modality = create_audio_modality(
            representation=AudioRepresentation.STFT,
            sample_rate=22050,
            duration=3.0,
            normalize=False,
            rngs=rngs,
        )

        assert modality.config.representation == AudioRepresentation.STFT
        assert modality.config.sample_rate == 22050
        assert modality.config.duration == 3.0
        assert modality.config.normalize is False


class TestSyntheticAudioDataset:
    """Test synthetic audio dataset via MemorySource factory."""

    def test_dataset_creation(self, rngs):
        """Test synthetic dataset creation."""
        dataset = create_audio_dataset(
            "synthetic",
            rngs=rngs,
            n_samples=10,
            sample_rate=16000,
            duration=1.0,
            audio_types=("sine", "noise"),
        )

        assert len(dataset) == 10

    def test_dataset_item_access(self, rngs):
        """Test accessing dataset items."""
        dataset = create_audio_dataset(
            "synthetic",
            rngs=rngs,
            n_samples=5,
            sample_rate=16000,
            duration=1.0,
        )

        item = dataset[0]

        assert isinstance(item, dict)
        assert "audio" in item
        assert item["audio"].shape == (16000,)  # 1 second at 16kHz

    def test_dataset_batch(self, rngs):
        """Test dataset batching."""
        dataset = create_audio_dataset(
            "synthetic",
            rngs=rngs,
            n_samples=5,
            sample_rate=16000,
            duration=1.0,
        )

        batch = dataset.get_batch(to_words(np.arange(3)))

        assert "audio" in batch
        assert batch["audio"].shape == (3, 16000)  # Batch of 3 samples
        assert jnp.isfinite(batch["audio"]).all()


class TestAudioMetrics:
    """Test audio evaluation metrics."""

    def test_compute_audio_metrics(self, audio_config):
        """Test audio metrics computation without reference returns sample diversity only."""
        sr = audio_config.sample_rate
        t = jnp.arange(sr, dtype=jnp.float32) / sr
        generated = jnp.stack(
            [
                jnp.sin(2.0 * jnp.pi * 440.0 * t),
                jnp.sin(2.0 * jnp.pi * 660.0 * t),
            ],
            axis=0,
        )

        metrics = compute_audio_metrics(generated_audio=generated, config=audio_config)

        assert isinstance(metrics, dict)
        assert set(metrics.keys()) == {"sample_diversity"}
        for metric_name, value in metrics.items():
            assert jnp.isfinite(value), f"Metric {metric_name} is not finite: {value}"

    def test_undefined_audio_metrics_return_nan_on_silence(self, audio_config):
        """Undefined spectral convergence ratios return NaN and quiet references stay exact."""
        metrics = AudioMetrics(audio_config)
        n_samples = audio_config.sample_rate
        silence = jnp.zeros((n_samples,), dtype=jnp.float32)
        t = jnp.arange(n_samples, dtype=jnp.float32) / audio_config.sample_rate
        tone = jnp.sin(2.0 * jnp.pi * 1000.0 * t)

        assert np.isnan(metrics.spectral_convergence(silence, silence))
        assert np.isnan(metrics.spectral_convergence(tone, silence))

        # Exact positive-energy control: |||FFT(tone)| - |FFT(2*tone)||| / |||FFT(tone)||| == 1.0.
        with jax.enable_x64(True):
            tone64 = jnp.asarray(np.asarray(tone), dtype=jnp.float64)
            sc_fn = lambda g, r: (
                jnp.linalg.norm(jnp.abs(jnp.fft.fft(r)) - jnp.abs(jnp.fft.fft(g)))
                / jnp.linalg.norm(jnp.abs(jnp.fft.fft(r)))
            )
            kappa = float(mixed_condition_number(sc_fn, 2.0 * tone64, tone64))
        assert_forward_error(
            np.asarray(metrics.spectral_convergence(2.0 * tone, tone), dtype=np.float32),
            np.asarray(1.0, dtype=np.float64),
            condition=kappa,
            what="spectral_convergence for 2x amplitude tone",
        )
        # Quiet-reference control: for a silent prediction the numerator and denominator are the
        # same norm, so the exact quotient is 1.0 at every nonzero amplitude (adding a fixed 1e-8
        # denominator guard lowers it below 1.0, e.g. 0.99999911 at 1e-6 and 0.99911690 at 1e-9).
        for amplitude in (1e-6, 1e-9):
            quiet_tone = jnp.float32(amplitude) * tone
            assert metrics.spectral_convergence(silence, quiet_tone) == 1.0


class TestSpectrogramProcessor:
    """Test retained spectrogram reconstruction helpers."""

    @pytest.mark.parametrize(
        ("representation", "n_mel_channels"),
        [
            (AudioRepresentation.STFT, 80),
            (AudioRepresentation.MEL_SPECTROGRAM, 32),
        ],
    )
    def test_from_representation_reconstructs_finite_waveform(
        self,
        representation,
        n_mel_channels,
        rngs,
    ):
        """Retained spectral processor helpers should round-trip to finite waveforms."""
        config = AudioModalityConfig(
            representation=representation,
            sample_rate=16000,
            duration=2048 / 16000,
            n_fft=256,
            hop_length=64,
            n_mel_channels=n_mel_channels,
        )
        processor = SpectrogramProcessor(config)

        t = jnp.linspace(0.0, config.duration, 2048)
        waveform = jnp.sin(2 * jnp.pi * 440.0 * t)[None, :]

        features = processor.to_representation(waveform)
        reconstructed = processor.from_representation(features)

        assert reconstructed.shape == waveform.shape
        assert jnp.isfinite(reconstructed).all()

    @pytest.fixture
    def stft_processor(self):
        """A processor whose frames overlap by three quarters."""
        return SpectrogramProcessor(
            config=AudioModalityConfig(
                representation=AudioRepresentation.STFT,
                sample_rate=16000,
                duration=2048 / 16000,
                n_fft=256,
                hop_length=64,
            )
        )

    def test_the_inverse_transform_returns_the_signal(self, stft_processor):
        """With the phase known, the overlap-add restores the amplitude as well as the shape."""
        waveform = jax.random.normal(jax.random.key(1), (3, 2048))

        restored = stft_processor._istft(stft_processor._stft(waveform))

        # Two FFTs of 256 points, each with an error that grows with its log2(256) passes.
        assert_forward_error(restored, waveform, condition=2 * 8, what="the round trip")

    def test_a_sine_keeps_its_amplitude(self, stft_processor):
        """The estimate from magnitudes alone has the energy the magnitudes hold."""
        time = jnp.arange(2048) / 16000
        waveform = 0.5 * jnp.sin(2 * jnp.pi * 500.0 * time)[None, :]

        estimate = stft_processor.from_representation(stft_processor.to_representation(waveform))

        middle = slice(256, -256)
        ratio = jnp.std(estimate[:, middle]) / jnp.std(waveform[:, middle])
        # The unnormalised overlap-add of a Hann window at this hop scales by 1.5.
        assert 0.75 < ratio < 1.25

    def test_the_starting_phase_comes_from_the_caller(self, stft_processor):
        """No key gives one answer; two keys give two."""
        features = stft_processor.to_representation(jax.random.normal(jax.random.key(1), (1, 2048)))

        def estimate(seed):
            return stft_processor.from_representation(features, rngs=nnx.Rngs(sample=seed))

        assert jnp.array_equal(
            stft_processor.from_representation(features),
            stft_processor.from_representation(features),
        )
        assert jnp.array_equal(estimate(0), estimate(0))
        assert not jnp.array_equal(estimate(0), estimate(1))

    def test_metrics_with_reference(self, audio_config):
        """Test metrics computation with reference harmonic audio."""
        sr = audio_config.sample_rate
        t = jnp.arange(sr, dtype=jnp.float32) / sr
        reference = jnp.stack(
            [
                jnp.sin(2.0 * jnp.pi * 440.0 * t),
                jnp.sin(2.0 * jnp.pi * 660.0 * t),
            ],
            axis=0,
        )
        generated = 2.0 * reference

        metrics = compute_audio_metrics(
            generated_audio=generated, reference_audio=reference, config=audio_config
        )

        assert set(metrics.keys()) == {
            "spectral_convergence",
            "log_spectral_distance",
            "sample_diversity",
        }
        with jax.enable_x64(True):
            gen64 = jnp.asarray(np.asarray(generated), dtype=jnp.float64)
            ref64 = jnp.asarray(np.asarray(reference), dtype=jnp.float64)

            def _batch_sc(g: jax.Array, r: jax.Array) -> jax.Array:
                g_mag = jnp.abs(jnp.fft.fft(g, axis=-1))
                r_mag = jnp.abs(jnp.fft.fft(r, axis=-1))
                return jnp.mean(
                    jnp.linalg.norm(r_mag - g_mag, axis=-1) / jnp.linalg.norm(r_mag, axis=-1)
                )

            kappa_sc = float(mixed_condition_number(_batch_sc, gen64, ref64))
        assert_forward_error(
            np.asarray(metrics["spectral_convergence"], dtype=np.float32),
            np.asarray(1.0, dtype=np.float64),
            condition=kappa_sc,
            what="spectral_convergence for 2x reference tones",
        )
        for metric_name, value in metrics.items():
            assert jnp.isfinite(value), f"Metric {metric_name} is not finite: {value}"
