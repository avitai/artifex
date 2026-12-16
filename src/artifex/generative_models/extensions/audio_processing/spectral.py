"""Spectral features of audio signals.

Every method takes one signal ``[length]`` or a batch ``[batch, length]`` and works on the last
axis, so it runs under ``jit``, ``grad`` and ``vmap``.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.scipy.fft import dct
from scipy.signal import get_window

from artifex.generative_models.core.configuration import AudioSpectralConfig
from artifex.generative_models.core.spectrogram import magnitude_spectrogram, mel_filter_bank
from artifex.generative_models.extensions.audio_processing.waveform import waveform_from
from artifex.generative_models.extensions.base import ModelExtension


def _weighted_mean(values: jax.Array, weights: jax.Array) -> jax.Array:
    """Average over the frequency axis; zero where every weight is zero (silence)."""
    total = jnp.sum(weights, axis=-2)
    has_weight = total > 0
    weighted = jnp.sum(weights * values, axis=-2)
    return jnp.where(has_weight, weighted / jnp.where(has_weight, total, 1.0), 0.0)


class SpectralAnalysis(ModelExtension):
    """Spectral feature extraction for audio."""

    config: AudioSpectralConfig

    def __init__(self, config: AudioSpectralConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize spectral analysis module.

        Args:
            config: Sizes, window and mel band of the analysis.
            rngs: Random number generators (the analysis draws nothing).

        Raises:
            TypeError: If ``config`` is not an ``AudioSpectralConfig``.
        """
        if not isinstance(config, AudioSpectralConfig):
            raise TypeError(f"config must be AudioSpectralConfig, got {type(config).__name__}")
        super().__init__(config, rngs=rngs)

        self.sample_rate = config.sample_rate
        self.n_fft = config.n_fft
        self.hop_length = config.hop_length
        self.window_type = config.window_type
        self.n_mels = config.n_mels
        get_window(config.window_type, config.n_fft)  # refuses a name the transform would not know
        self.mel_filters = mel_filter_bank(
            config.n_fft // 2 + 1,
            config.n_mels,
            config.f_min,
            config.sample_rate / 2 if config.f_max is None else config.f_max,
            config.sample_rate,
        )

    @property
    def _frequencies(self) -> jax.Array:
        """Frequency of each spectrum bin in hertz, as a column beside the time axis."""
        frequencies = np.fft.rfftfreq(self.n_fft, 1 / self.sample_rate)[:, None]
        return jnp.asarray(frequencies, dtype=jnp.float32)

    def compute_stft(self, audio: jax.Array) -> jax.Array:
        """Compute the magnitude of the short-time Fourier transform.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Magnitude spectrogram [freq_bins, time_frames] or [batch, freq_bins, time_frames]
        """
        return magnitude_spectrogram(audio, self.n_fft, self.hop_length, self.window_type)

    def compute_spectrogram(self, audio: jax.Array) -> jax.Array:
        """Compute power spectrogram.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Power spectrogram [freq_bins, time_frames] or [batch, freq_bins, time_frames]
        """
        return self.compute_stft(audio) ** 2

    def compute_mel_spectrogram(self, audio: jax.Array) -> jax.Array:
        """Compute mel-scaled spectrogram.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Mel spectrogram [n_mels, time_frames] or [batch, n_mels, time_frames]
        """
        return self.mel_filters @ self.compute_spectrogram(audio)

    def compute_log_mel_spectrogram(self, audio: jax.Array, eps: float = 1e-8) -> jax.Array:
        """Compute log mel spectrogram.

        Args:
            audio: Audio signal [length] or [batch, length]
            eps: Power added before the logarithm, the floor of the result

        Returns:
            Log mel spectrogram [n_mels, time_frames] or [batch, n_mels, time_frames]
        """
        return jnp.log(self.compute_mel_spectrogram(audio) + eps)

    def compute_mfcc(self, audio: jax.Array, n_mfcc: int = 13) -> jax.Array:
        """Compute Mel-Frequency Cepstral Coefficients.

        Args:
            audio: Audio signal [length] or [batch, length]
            n_mfcc: Number of MFCC coefficients

        Returns:
            MFCC features [n_mfcc, time_frames] or [batch, n_mfcc, time_frames]
        """
        cepstrum = dct(self.compute_log_mel_spectrogram(audio), type=2, axis=-2, norm="ortho")
        return cepstrum[..., :n_mfcc, :]

    def compute_spectral_centroid(self, audio: jax.Array) -> jax.Array:
        """Compute spectral centroid (brightness measure).

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Spectral centroid [time_frames] or [batch, time_frames], zero for a silent frame
        """
        return _weighted_mean(self._frequencies, self.compute_stft(audio))

    def compute_spectral_bandwidth(self, audio: jax.Array) -> jax.Array:
        """Compute spectral bandwidth.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Spectral bandwidth [time_frames] or [batch, time_frames], zero for a silent frame
        """
        magnitude = self.compute_stft(audio)
        centroid = _weighted_mean(self._frequencies, magnitude)
        deviation = self._frequencies - centroid[..., None, :]
        return jnp.sqrt(_weighted_mean(deviation**2, magnitude))

    def compute_spectral_rolloff(
        self, audio: jax.Array, rolloff_percent: float = 0.85
    ) -> jax.Array:
        """Compute spectral rolloff frequency.

        Args:
            audio: Audio signal [length] or [batch, length]
            rolloff_percent: Share of the summed magnitude below the returned frequency

        Returns:
            Spectral rolloff [time_frames] or [batch, time_frames]
        """
        cumulative = jnp.cumsum(self.compute_stft(audio), axis=-2)
        threshold = rolloff_percent * cumulative[..., -1:, :]
        rolloff_bin = jnp.argmax(cumulative >= threshold, axis=-2)
        return self._frequencies[rolloff_bin, 0]

    def inverse_mel_spectrogram(self, mel_spec: jax.Array) -> jax.Array:
        """Convert mel spectrogram back to linear spectrogram.

        Args:
            mel_spec: Mel spectrogram [n_mels, time_frames] or [batch, n_mels, time_frames]

        Returns:
            Linear spectrogram [freq_bins, time_frames] or [batch, freq_bins, time_frames]
        """
        return jnp.linalg.pinv(self.mel_filters) @ mel_spec

    def extract_spectral_features(self, audio: jax.Array) -> dict[str, jax.Array]:
        """Extract complete spectral features.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Dictionary of spectral features
        """
        return {
            "spectrogram": self.compute_spectrogram(audio),
            "mel_spectrogram": self.compute_mel_spectrogram(audio),
            "log_mel_spectrogram": self.compute_log_mel_spectrogram(audio),
            "mfcc": self.compute_mfcc(audio),
            "spectral_centroid": self.compute_spectral_centroid(audio),
            "spectral_bandwidth": self.compute_spectral_bandwidth(audio),
            "spectral_rolloff": self.compute_spectral_rolloff(audio),
        }

    def __call__(self, inputs: Any, model_outputs: Any, **kwargs: Any) -> dict[str, Any]:
        """Extract the features of the waveform a model produced.

        Args:
            inputs: Original inputs to the model.
            model_outputs: The waveform, or a dictionary holding it as ``audio``, ``waveform`` or
                ``generated_audio``.
            **kwargs: Additional keyword arguments.

        Returns:
            The features under ``spectral_features``; empty when the extension is disabled.
        """
        del inputs, kwargs
        if not self.enabled:
            return {}
        return {"spectral_features": self.extract_spectral_features(waveform_from(model_outputs))}
