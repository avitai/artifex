"""Tests for the spectrogram and the mel filter bank the audio modules share."""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import stft
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.spectrogram import magnitude_spectrogram, mel_filter_bank


@pytest.mark.parametrize("window_type", ["hann", "hamming", "boxcar"])
def test_magnitudes_match_the_float64_transform(window_type: str) -> None:
    """The magnitudes equal scipy's float64 transform with the same periodic window."""
    rate, n_fft, hop = 8000, 256, 64
    audio = np.sin(2 * np.pi * 440.0 * np.arange(1024) / rate).astype(np.float32)

    magnitude = magnitude_spectrogram(jnp.stack([audio, 2 * audio]), n_fft, hop, window_type)

    _, _, reference = stft(
        audio.astype(np.float64), window=window_type, nperseg=n_fft, noverlap=n_fft - hop
    )
    # An FFT's rounding error grows with the number of its passes, log2(n_fft).
    assert_forward_error(
        magnitude,
        np.abs(np.stack([reference, 2 * reference])),
        condition=math.log2(n_fft),
        what="the STFT magnitude",
    )


def _mel(frequency: float) -> float:
    return 2595.0 * math.log10(1.0 + frequency / 700.0)


def _hertz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _reference(
    num_bins: int, num_filters: int, low: float, high: float, sample_rate: int
) -> np.ndarray:
    """Each weight from the definition: a triangle in hertz, its corners evenly spaced in mel."""
    step = (_mel(high) - _mel(low)) / (num_filters + 1)
    corners = [_hertz(_mel(low) + i * step) for i in range(num_filters + 2)]
    bank = np.zeros((num_filters, num_bins))
    for row in range(num_filters):
        left, center, right = corners[row : row + 3]
        for column in range(num_bins):
            frequency = column * sample_rate / (2 * (num_bins - 1))
            if left < frequency <= center:
                bank[row, column] = (frequency - left) / (center - left)
            elif center < frequency < right:
                bank[row, column] = (right - frequency) / (right - center)
    return bank


@pytest.mark.parametrize(
    ("num_bins", "num_filters", "low", "high", "sample_rate"),
    [(1025, 128, 0.0, 11025.0, 22050), (257, 20, 300.0, 4000.0, 16000)],
)
def test_weights_are_triangles_between_mel_spaced_corners(
    num_bins: int, num_filters: int, low: float, high: float, sample_rate: int
) -> None:
    """Every weight equals the definition's, computed one at a time in float64."""
    bank = mel_filter_bank(num_bins, num_filters, low, high, sample_rate)

    assert bank.shape == (num_filters, num_bins)
    assert bank.dtype == np.float32
    assert_forward_error(
        bank,
        _reference(num_bins, num_filters, low, high, sample_rate),
        condition=1.0,
        what="the filter bank",
    )


def test_a_filter_between_two_bins_is_reported() -> None:
    """A band narrower than the bin spacing has no weight, which the caller should know."""
    with pytest.warns(UserWarning, match="all zero"):
        mel_filter_bank(9, 64, 0.0, 8000.0, 16000)


@pytest.mark.parametrize(("low", "high"), [(-1.0, 100.0), (200.0, 100.0), (0.0, 8001.0)])
def test_a_band_outside_the_spectrum_is_refused(low: float, high: float) -> None:
    """The corners must increase from at least zero to at most half the sample rate."""
    with pytest.raises(ValueError, match="frequency"):
        mel_filter_bank(257, 8, low, high, 16000)
