"""Audio representation processing for different formats.

This module handles conversion between different audio representations including
raw waveforms, mel-spectrograms, and STFT representations.
"""

from abc import abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.scipy.signal import istft, stft
from scipy.signal import get_window
from substrax.rng import SAMPLE_STREAM, stream_key

from artifex.generative_models.core.configuration.modality_config import (
    AudioModalityConfig,
    AudioRepresentation,
)
from artifex.generative_models.core.spectrogram import mel_filter_bank


_GRIFFIN_LIM_ITERATIONS = 10


class AudioProcessor(nnx.Module):
    """Base class for audio representation processing."""

    def __init__(self, config: AudioModalityConfig) -> None:
        """Initialize audio processor.

        Args:
            config: Audio modality configuration
        """
        super().__init__()
        self.config = config

    @abstractmethod
    def to_representation(self, audio: jnp.ndarray) -> jnp.ndarray:
        """Convert raw waveform to target representation.

        Args:
            audio: Raw waveform of shape (..., n_samples)

        Returns:
            Audio in target representation format
        """
        raise NotImplementedError("Subclasses must implement to_representation")

    @abstractmethod
    def from_representation(
        self, features: jax.Array, *, rngs: nnx.Rngs | None = None
    ) -> jax.Array:
        """Convert from representation back to raw waveform.

        Args:
            features: Audio features in representation format
            rngs: Random keys for processors whose inverse is an estimate

        Returns:
            Raw waveform audio
        """
        raise NotImplementedError("Subclasses must implement from_representation")


class WaveformProcessor(AudioProcessor):
    """Processor for raw waveform representation (identity transform)."""

    def to_representation(self, audio: jnp.ndarray) -> jnp.ndarray:
        """Identity transform for raw waveforms.

        Args:
            audio: Raw waveform

        Returns:
            Same waveform, optionally normalized
        """
        if self.config.normalize:
            # Normalize each waveform independently to [-1, 1]
            max_val = jnp.max(jnp.abs(audio), axis=-1, keepdims=True)
            safe_max = jnp.where(max_val > 0, max_val, 1.0)
            return jnp.where(max_val > 0, audio / safe_max, audio)
        return audio

    def from_representation(
        self, features: jax.Array, *, rngs: nnx.Rngs | None = None
    ) -> jax.Array:
        """Identity transform for raw waveforms.

        Args:
            features: Raw waveform features
            rngs: Unused

        Returns:
            Same waveform
        """
        return features


class SpectrogramProcessor(AudioProcessor):
    """Processor for spectrogram representations (STFT and Mel-spectrogram)."""

    def __init__(self, config: AudioModalityConfig) -> None:
        """Initialize spectrogram processor.

        Args:
            config: Audio modality configuration
        """
        super().__init__(config)

        # Precompute mel filter bank if needed
        if config.representation == AudioRepresentation.MEL_SPECTROGRAM:
            self.mel_filters = mel_filter_bank(
                config.n_fft // 2 + 1,
                config.n_mel_channels,
                0.0,
                config.sample_rate / 2,
                config.sample_rate,
            )
        else:
            self.mel_filters = None

    @property
    def _framing(self) -> dict[str, Any]:
        """The frame settings the transform and its inverse share."""
        return {
            "nperseg": self.config.n_fft,
            "noverlap": self.config.n_fft - self.config.hop_length,
        }

    @property
    def _window_sum(self) -> float:
        """Sum of the window, by which ``jax.scipy.signal`` divides the transform."""
        return float(np.sum(get_window("hann", self.config.n_fft)))

    def _stft(self, audio: jax.Array) -> jax.Array:
        """Compute the complex transform, the signal reflected past both ends."""
        _, _, spectrum = stft(audio, boundary="even", padded=False, **self._framing)
        return spectrum * self._window_sum

    def _istft(self, spectrum: jax.Array) -> jax.Array:
        """Invert :meth:`_stft`, in the least-squares sense if no signal has this transform."""
        _, audio = istft(spectrum / self._window_sum, **self._framing)
        return audio

    def _griffin_lim(self, magnitude: jax.Array, *, rngs: nnx.Rngs | None) -> jax.Array:
        """Estimate a signal whose transform has this magnitude (Griffin and Lim, 1984).

        Args:
            magnitude: Magnitudes of shape ``(..., n_fft // 2 + 1, n_frames)``.
            rngs: Source of a random starting phase; the phase starts at zero without it.

        Returns:
            Waveform of shape ``(..., (n_frames - 1) * hop_length)``.
        """
        if rngs is None:
            spectrum = magnitude.astype(jnp.complex64)
        else:
            key = stream_key(rngs, SAMPLE_STREAM)
            phase = jax.random.uniform(key, magnitude.shape, maxval=2 * jnp.pi)
            spectrum = magnitude * jnp.exp(1j * phase)

        def iterate(current: jax.Array, _: None) -> tuple[jax.Array, None]:
            consistent = self._stft(self._istft(current))
            return magnitude * jnp.exp(1j * jnp.angle(consistent)), None

        spectrum, _ = jax.lax.scan(iterate, spectrum, length=_GRIFFIN_LIM_ITERATIONS)
        return self._istft(spectrum)

    def to_representation(self, audio: jnp.ndarray) -> jnp.ndarray:
        """Convert waveform to spectrogram representation.

        Args:
            audio: Raw waveform of shape (..., n_samples)

        Returns:
            Spectrogram representation
        """
        # Compute STFT magnitude
        stft_magnitude = jnp.abs(self._stft(audio))

        if self.config.representation == AudioRepresentation.MEL_SPECTROGRAM:
            mel_filters = self.mel_filters
            if mel_filters is None:
                raise ValueError("mel spectrogram representation requires mel filters")
            # Apply mel filters
            mel_spec = mel_filters @ stft_magnitude

            # Convert to log scale
            log_mel = jnp.log(mel_spec + 1e-8)
            return log_mel
        else:
            # Return log STFT magnitude
            return jnp.log(stft_magnitude + 1e-8)

    def from_representation(
        self, features: jax.Array, *, rngs: nnx.Rngs | None = None
    ) -> jax.Array:
        """Convert spectrogram back to waveform.

        Args:
            features: Spectrogram features
            rngs: Source of a random starting phase for the estimate, drawn from the ``sample``
                stream; the phase starts at zero without it

        Returns:
            Reconstructed waveform
        """
        if self.config.representation == AudioRepresentation.MEL_SPECTROGRAM:
            # Convert from log mel to linear mel
            mel_spec = jnp.exp(features)
            mel_filters = self.mel_filters
            if mel_filters is None:
                raise ValueError("mel spectrogram representation requires mel filters")

            # The least-squares spectrum can be negative where the bands overlap; a magnitude cannot
            stft_magnitude = jnp.maximum(jnp.linalg.pinv(mel_filters) @ mel_spec, 0.0)
        else:
            # Convert from log STFT to linear STFT
            stft_magnitude = jnp.exp(features)

        # Reconstruct waveform using Griffin-Lim
        return self._griffin_lim(stft_magnitude, rngs=rngs)


def create_audio_processor(config: AudioModalityConfig) -> AudioProcessor:
    """Factory function to create appropriate audio processor.

    Args:
        config: Audio modality configuration

    Returns:
        Appropriate audio processor instance
    """
    if config.representation == AudioRepresentation.RAW_WAVEFORM:
        return WaveformProcessor(config)
    else:
        return SpectrogramProcessor(config)
