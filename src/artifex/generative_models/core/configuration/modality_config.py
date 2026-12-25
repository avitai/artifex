"""Modality configuration using frozen dataclasses.

This module provides the typed runtime configuration for modality-specific
settings.
"""

import dataclasses
from enum import Enum
from typing import Any

from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import BaseConfig, ConfigDocument
from artifex.generative_models.core.configuration.validation import validate_positive_float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class BaseModalityConfig(ConfigDocument):
    """Shared runtime configuration foundation for modality implementations.

    This lightweight config base backs modality-processing components such as
    audio/image/timeseries/tabular modality adapters. It intentionally stays
    smaller than the higher-level ``ModalityConfig`` runtime document below.
    """

    name: str = "base"
    normalize: bool = True
    augmentation: bool = False
    batch_size: int = 32
    validate_config: bool = True

    def __post_init__(self) -> None:
        """Validate shared modality settings and delegate to subclass hooks."""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.validate_config:
            self.validate()

    def validate(self) -> None:
        """Validate modality-specific settings in subclasses."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ModalityConfig(BaseConfig):
    """Configuration for modality-specific settings.

    This dataclass provides a type-safe, immutable configuration for
    modality-specific settings in generative models.

    Attributes:
        modality_name: Name of the modality (e.g., "image", "text", "audio")
        supported_models: Tuple of supported model types for this modality
        preprocessing_steps: Tuple of preprocessing step configurations
        default_metrics: Tuple of default evaluation metrics
        extensions: Additional modality-specific configuration options
    """

    modality_name: str

    # Modality configuration
    supported_models: tuple[str, ...] = ()
    preprocessing_steps: tuple[dict[str, Any], ...] = ()
    default_metrics: tuple[str, ...] = ()
    extensions: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration after initialization.

        Raises:
            ValueError: If any validation fails
        """
        super(ModalityConfig, self).__post_init__()

        if not self.modality_name or not self.modality_name.strip():
            raise ValueError("modality_name cannot be empty")


class AudioRepresentation(Enum):
    """Audio representation formats supported by the modality."""

    RAW_WAVEFORM = "raw_waveform"
    MEL_SPECTROGRAM = "mel_spectrogram"
    STFT = "stft"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class AudioModalityConfig(ConfigDocument):
    """Configuration for audio modality processing.

    Args:
        representation: Audio representation format to use
        sample_rate: Audio sample rate in Hz
        n_mel_channels: Number of mel-spectrogram channels (for MEL_SPECTROGRAM)
        hop_length: Hop length for STFT/mel-spectrogram
        n_fft: FFT size for spectral representations
        duration: Default audio duration in seconds
        normalize: Whether to normalize audio values
    """

    representation: AudioRepresentation = AudioRepresentation.RAW_WAVEFORM
    sample_rate: int = 16000
    n_mel_channels: int = 80
    hop_length: int = 256
    n_fft: int = 1024
    duration: float = 2.0
    normalize: bool = True

    def __post_init__(self) -> None:
        """Check that the sizes and the duration are positive."""
        super(AudioModalityConfig, self).__post_init__()
        object.__setattr__(
            self, "sample_rate", validate_positive_int(self.sample_rate, "sample_rate")
        )
        object.__setattr__(
            self, "n_mel_channels", validate_positive_int(self.n_mel_channels, "n_mel_channels")
        )
        object.__setattr__(self, "hop_length", validate_positive_int(self.hop_length, "hop_length"))
        object.__setattr__(self, "n_fft", validate_positive_int(self.n_fft, "n_fft"))
        validate_positive_float(self.duration, "duration")

    def time_steps(self, duration: float | None = None) -> int:
        """Return the number of waveform samples in a clip.

        Args:
            duration: Length of the clip in seconds, which must be positive. ``None`` uses the
                configured duration.

        Returns:
            Number of samples at the configured sample rate
        """
        if duration is None:
            duration = self.duration
        validate_positive_float(duration, "duration")
        return int(self.sample_rate * duration)

    def sample_shape(self, duration: float | None = None) -> tuple[int, ...]:
        """Return the shape of one clip in the configured representation.

        Args:
            duration: Length of the clip in seconds, which must be positive. ``None`` uses the
                configured duration.

        Returns:
            ``(time_steps,)`` for a waveform, ``(channels, frames)`` for a spectrogram
        """
        time_steps = self.time_steps(duration)
        if self.representation == AudioRepresentation.RAW_WAVEFORM:
            return (time_steps,)
        frames = time_steps // self.hop_length
        if self.representation == AudioRepresentation.MEL_SPECTROGRAM:
            return (self.n_mel_channels, frames)
        return (self.n_fft // 2 + 1, frames)
