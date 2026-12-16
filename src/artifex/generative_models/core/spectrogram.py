"""The magnitude spectrogram and the mel filter bank the audio modules share."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.signal import stft


def magnitude_spectrogram(
    audio: jax.Array, n_fft: int, hop_length: int, window_type: str = "hann"
) -> jax.Array:
    """Compute the magnitude of the short-time Fourier transform.

    This is ``jax.scipy.signal.stft``: a periodic window, frames centred on every ``hop_length``
    samples with zeros past both ends, and magnitudes divided by the window's sum, so a sine of
    amplitude one in the middle of a bin has magnitude one half.

    Args:
        audio: Signals of shape ``[..., length]``, at least ``n_fft`` samples long.
        n_fft: Samples in each frame.
        hop_length: Samples between neighbouring frames, at most ``n_fft``.
        window_type: Name of a window ``scipy.signal.get_window`` knows.

    Returns:
        Magnitudes of shape ``[..., n_fft // 2 + 1, frames]``.
    """
    _, _, spectrum = stft(audio, window=window_type, nperseg=n_fft, noverlap=n_fft - hop_length)
    return jnp.abs(spectrum)


def mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
) -> jax.Array:
    """Build the matrix that maps a spectrum to mel bands.

    Each filter is a triangle in hertz. Its corners are evenly spaced on the HTK mel scale
    ``2595 log10(1 + f / 700)``, and it is evaluated at the exact frequency of every FFT bin. This
    is ``mel_filter_bank`` in Hugging Face transformers' ``audio_utils.py`` with its default
    ``mel_scale="htk"`` and ``norm=None``, transposed.

    Args:
        num_frequency_bins: Bins of the one-sided spectrum, ``n_fft // 2 + 1``.
        num_mel_filters: Number of mel bands.
        min_frequency: Lower edge of the first band, in hertz.
        max_frequency: Upper edge of the last band, in hertz.
        sampling_rate: Samples per second of the signal.

    Returns:
        Weights of shape ``(num_mel_filters, num_frequency_bins)``.

    Raises:
        ValueError: If the band is empty or reaches outside the spectrum.
    """
    if not 0 <= min_frequency < max_frequency <= sampling_rate / 2:
        raise ValueError(
            "the mel band needs 0 <= min_frequency < max_frequency <= sampling_rate / 2, got "
            f"min_frequency={min_frequency}, max_frequency={max_frequency}, "
            f"sampling_rate={sampling_rate}"
        )
    low, high = 2595.0 * np.log10(1.0 + np.array([min_frequency, max_frequency]) / 700.0)
    corners = 700.0 * (10.0 ** (np.linspace(low, high, num_mel_filters + 2) / 2595.0) - 1.0)
    frequencies = np.linspace(0.0, sampling_rate / 2, num_frequency_bins)

    distances = corners[:, None] - frequencies
    widths = np.diff(corners)[:, None]
    rising = -distances[:-2] / widths[:-1]
    falling = distances[2:] / widths[1:]
    filters = np.maximum(0.0, np.minimum(rising, falling))

    if not filters.any(axis=1).all():
        warnings.warn(
            f"some of the {num_mel_filters} mel filters are all zero: {num_frequency_bins} "
            "frequency bins are too few to separate them",
            stacklevel=2,
        )
    return jnp.asarray(filters, dtype=jnp.float32)
