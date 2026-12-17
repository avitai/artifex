"""Values and direction of the framed audio metrics, against float64 references."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.metrics.functional.audio import (
    mel_cepstral_distortion as calibrax_mel_cepstral_distortion,
    spectral_convergence as calibrax_spectral_convergence,
)
from flax import nnx
from scipy.fft import dct
from scipy.signal import stft
from substrax.testing.accuracy import assert_forward_error

from artifex.benchmarks.metrics.audio import MelCepstralMetric, SpectralMetric
from artifex.generative_models.core.configuration import EvaluationConfig
from artifex.generative_models.core.spectrogram import mel_filter_bank


@pytest.fixture
def rngs() -> nnx.Rngs:
    """Create deterministic test RNGs."""
    return nnx.Rngs(321)


@pytest.fixture
def audio_pair() -> tuple[jnp.ndarray, jnp.ndarray]:
    """Noise whose second half is louder in one signal, so every band and frame holds power."""
    real_key, generated_key = jax.random.split(jax.random.key(0))
    ramp = jnp.where(jnp.arange(8192) < 4096, 1.0, 3.0)
    real = jax.random.normal(real_key, (2, 8192))
    return real, ramp * jax.random.normal(generated_key, (2, 8192))


def _float64_stft(signal: jnp.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    _, _, spectrum = stft(
        np.asarray(signal, dtype=np.float64), nperseg=n_fft, noverlap=n_fft - hop_length
    )
    return spectrum


def _metric_config(metric_name: str, params: dict) -> EvaluationConfig:
    return EvaluationConfig(
        name=f"{metric_name}_calibrax_semantics",
        metrics=(metric_name,),
        metric_params={metric_name: params},
        eval_batch_size=2,
    )


def test_spectral_metric_preserves_artifex_batched_stft_semantics(
    rngs: nnx.Rngs, audio_pair: tuple[jnp.ndarray, jnp.ndarray]
) -> None:
    """The metric is the float64 ratio over frames, not calibrax's ratio over one whole FFT."""
    metric = SpectralMetric(
        rngs=rngs,
        config=_metric_config("spectral", {"n_fft": 512, "hop_length": 128}),
    )
    real, generated = audio_pair

    result = metric.compute(real, generated)
    direct_calibrax = float(
        jnp.mean(
            jnp.array(
                [calibrax_spectral_convergence(gen, ref) for ref, gen in zip(real, generated)]
            )
        )
    )

    assert set(result) == {"spectral_convergence"}
    reference, changed = (np.abs(_float64_stft(signal, 512, 128)) for signal in audio_pair)
    norms = [np.linalg.norm(m, axis=(-2, -1)) for m in (reference - changed, reference)]
    assert_forward_error(
        jnp.array(result["spectral_convergence"]),
        np.mean(norms[0] / norms[1]),
        # The FFT's passes, and the subtraction of magnitudes as large as the larger signal's.
        condition=np.log2(512) * np.max(norms[1] / norms[0] + 1),
        what="the spectral convergence",
    )
    assert not metric.higher_is_better
    assert result["spectral_convergence"] != pytest.approx(direct_calibrax)


def test_mcd_metric_preserves_artifex_mfcc_pipeline_semantics(
    rngs: nnx.Rngs, audio_pair: tuple[jnp.ndarray, jnp.ndarray]
) -> None:
    """The metric is the float64 distance of mel cepstra over every frame."""
    metric = MelCepstralMetric(
        rngs=rngs,
        config=_metric_config("mcd", {"n_mels": 16, "n_fft": 512}),
    )
    real, generated = audio_pair

    result = metric.compute(real, generated)
    direct_calibrax = float(
        jnp.mean(
            jnp.array(
                [
                    calibrax_mel_cepstral_distortion(gen, ref, num_mels=16)
                    for ref, gen in zip(real, generated)
                ]
            )
        )
    )

    assert set(result) == {"mel_cepstral_distortion"}
    floor = 1e-8
    bank = np.asarray(mel_filter_bank(257, 16, 0.0, 8000.0, 16000), dtype=np.float64)
    magnitudes = [np.abs(_float64_stft(signal, 512, 128)) for signal in audio_pair]
    powers = [bank @ magnitude**2 + floor for magnitude in magnitudes]
    cepstra = [dct(np.log(p), axis=-2, norm="ortho")[..., 1:14, :] for p in powers]
    distances = np.linalg.norm(cepstra[0] - cepstra[1], axis=-2)
    expected = 10.0 / np.log(10.0) * np.sqrt(2.0) * np.mean(distances)
    # The logarithm divides the FFT's error, relative to the largest magnitude M, by the band's
    # power p: 2 sqrt(p) M u / p. The smallest band bounds it.
    amplification = max(2 * m.max() / np.sqrt(p.min()) for m, p in zip(magnitudes, powers))
    assert_forward_error(
        jnp.array(result["mel_cepstral_distortion"]),
        expected,
        condition=np.log2(512) * amplification,
        what="the mel cepstral distortion",
    )
    assert result["mel_cepstral_distortion"] != pytest.approx(direct_calibrax)


def test_mcd_ignores_a_constant_gain(rngs: nnx.Rngs) -> None:
    """Loudness moves coefficient 0 alone, so a gain adds only the log's floor and rounding."""
    metric = MelCepstralMetric(rngs=rngs, config=_metric_config("mcd", {"n_mels": 16}))
    signal = jax.random.normal(jax.random.key(0), (2, 8192))

    louder = metric.compute(signal, 10.0 * signal)["mel_cepstral_distortion"]
    other = metric.compute(signal, signal[::-1])["mel_cepstral_distortion"]

    # Coefficient 0 moves by sqrt(16) ln(100), which would add 113 dB.
    assert louder < other / 10


def test_audio_metrics_return_zero_for_identical_artifex_inputs(
    rngs: nnx.Rngs, audio_pair: tuple[jnp.ndarray, jnp.ndarray]
) -> None:
    """Artifex public metrics keep exact zero for identical batched inputs."""
    real, _ = audio_pair
    spectral = SpectralMetric(
        rngs=rngs,
        config=_metric_config("spectral", {"n_fft": 512, "hop_length": 128}),
    )
    mcd = MelCepstralMetric(
        rngs=rngs,
        config=_metric_config("mcd", {"n_mels": 16, "n_fft": 512}),
    )

    assert spectral.compute(real, real)["spectral_convergence"] == pytest.approx(0.0)
    assert mcd.compute(real, real)["mel_cepstral_distortion"] == pytest.approx(0.0)
