"""Audio-specific metrics for generative model evaluation."""

import jax.numpy as jnp
from flax import nnx

from artifex.benchmarks.metrics.core import _init_metric_from_config, MetricBase
from artifex.generative_models.core.configuration import AudioSpectralConfig, EvaluationConfig
from artifex.generative_models.core.spectrogram import magnitude_spectrogram
from artifex.generative_models.extensions.audio_processing import SpectralAnalysis


# Coefficients 1 to 13: coefficient 0 is the frame's energy, which the distortion leaves out
# (Skerry-Ryan et al., 2018, section 4.2).
_CEPSTRAL_COEFFICIENTS = 13


class SpectralMetric(MetricBase):
    """Spectral convergence metric for audio quality assessment."""

    def __init__(self, *, config: EvaluationConfig, rngs: nnx.Rngs):
        """Initialize spectral metric.

        Args:
            config: Evaluation configuration (must be EvaluationConfig)
            rngs: NNX Rngs for stochastic operations
        """
        spectral_params = _init_metric_from_config(
            self,
            config=config,
            rngs=rngs,
            metric_key="spectral",
            modality="audio",
            higher_is_better=False,
        )

        # Spectral parameters from config
        self.n_fft = spectral_params.get("n_fft", 1024)
        self.hop_length = spectral_params.get("hop_length", 256)

    def validate_inputs(self, real_data, generated_data) -> None:
        """Validate input data for spectral computation.

        Raises:
            ValueError: If inputs are invalid
        """
        if not isinstance(real_data, jnp.ndarray) or not isinstance(generated_data, jnp.ndarray):
            raise ValueError("Both inputs must be jax arrays")
        if real_data.shape != generated_data.shape:
            raise ValueError("Input shapes must match")
        if real_data.ndim != 2:
            raise ValueError("Audio data must be 2D (batch, time)")

    def compute(self, real_data, generated_data, **kwargs) -> dict[str, float]:
        """Compute spectral convergence between real and generated audio."""
        real_mag = magnitude_spectrogram(real_data, self.n_fft, self.hop_length)
        gen_mag = magnitude_spectrogram(generated_data, self.n_fft, self.hop_length)

        # Compute spectral convergence
        numerator = jnp.asarray(jnp.linalg.norm(real_mag - gen_mag, ord="fro", axis=(-2, -1)))
        denominator = jnp.asarray(jnp.linalg.norm(real_mag, ord="fro", axis=(-2, -1)))

        # Avoid division by zero
        spectral_convergence = jnp.asarray(
            jnp.where(denominator > 1e-8, numerator / denominator, jnp.ones_like(numerator))
        )

        # Average across batch
        avg_spectral_convergence = float(jnp.mean(jnp.asarray(spectral_convergence)))

        return {"spectral_convergence": avg_spectral_convergence}


class MelCepstralMetric(MetricBase):
    """Mel-Cepstral Distortion metric for audio quality assessment."""

    def __init__(self, *, config: EvaluationConfig, rngs: nnx.Rngs):
        """Initialize mel-cepstral metric.

        Args:
            config: Evaluation configuration (must be EvaluationConfig)
            rngs: NNX Rngs for stochastic operations
        """
        mcd_params = _init_metric_from_config(
            self,
            config=config,
            rngs=rngs,
            metric_key="mcd",
            modality="audio",
            higher_is_better=False,
        )

        # MCD parameters from config
        self.n_mels = mcd_params.get("n_mels", 80)
        self.sr = mcd_params.get("sr", 16000)
        self.n_fft = mcd_params.get("n_fft", 1024)
        self._analysis = SpectralAnalysis(
            AudioSpectralConfig(
                name="mel_cepstrum",
                n_fft=self.n_fft,
                hop_length=mcd_params.get("hop_length", self.n_fft // 4),
                n_mels=self.n_mels,
                sample_rate=self.sr,
            ),
            rngs=rngs,
        )

    def validate_inputs(self, real_data, generated_data) -> None:
        """Validate input data for mel-cepstral computation.

        Raises:
            ValueError: If inputs are invalid
        """
        if not isinstance(real_data, jnp.ndarray) or not isinstance(generated_data, jnp.ndarray):
            raise ValueError("Both inputs must be jax arrays")
        if real_data.shape != generated_data.shape:
            raise ValueError("Input shapes must match")
        if real_data.ndim != 2:
            raise ValueError("Audio data must be 2D (batch, time)")

    def compute(self, real_data, generated_data, **kwargs) -> dict[str, float]:
        """Compute mel-cepstral distortion between real and generated audio."""
        real_mfcc, generated_mfcc = (
            self._analysis.compute_mfcc(signal, n_mfcc=1 + _CEPSTRAL_COEFFICIENTS)[:, 1:]
            for signal in (real_data, generated_data)
        )
        return {"mel_cepstral_distortion": self._compute_mcd(real_mfcc, generated_mfcc)}

    def _compute_mcd(self, real_mfcc, gen_mfcc):
        """Compute mel-cepstral distortion."""
        # Compute frame-wise euclidean distance
        diff = real_mfcc - gen_mfcc
        frame_distances = jnp.sqrt(jnp.sum(diff**2, axis=1))

        # Average across frames and batch
        mcd = jnp.mean(frame_distances)

        # Scale by constant factor (common in MCD computation)
        mcd = (10.0 / jnp.log(10.0)) * jnp.sqrt(2.0) * mcd

        return float(mcd)


# Factory functions for convenient metric creation
def create_spectral_metric(
    *,
    rngs: nnx.Rngs,
    n_fft: int = 1024,
    hop_length: int = 256,
    batch_size: int = 32,
    config_name: str = "spectral_metric",
) -> SpectralMetric:
    """Create Spectral metric with typed configuration.

    Args:
        rngs: NNX Rngs for stochastic operations
        n_fft: FFT window size
        hop_length: Hop length for STFT
        batch_size: Evaluation batch size
        config_name: Name for the configuration

    Returns:
        Configured SpectralMetric instance
    """
    config = EvaluationConfig(
        name=config_name,
        metrics=("spectral",),
        metric_params={
            "spectral": {
                "n_fft": n_fft,
                "hop_length": hop_length,
                "higher_is_better": False,
            }
        },
        eval_batch_size=batch_size,
    )

    return SpectralMetric(config=config, rngs=rngs)


def create_mcd_metric(
    *,
    rngs: nnx.Rngs,
    n_mels: int = 80,
    sr: int = 16000,
    n_fft: int = 1024,
    batch_size: int = 32,
    config_name: str = "mcd_metric",
) -> MelCepstralMetric:
    """Create MCD metric with typed configuration.

    Args:
        rngs: NNX Rngs for stochastic operations
        n_mels: Number of mel bands
        sr: Sample rate
        n_fft: FFT window size
        batch_size: Evaluation batch size
        config_name: Name for the configuration

    Returns:
        Configured MelCepstralMetric instance
    """
    config = EvaluationConfig(
        name=config_name,
        metrics=("mcd",),
        metric_params={
            "mcd": {
                "n_mels": n_mels,
                "sr": sr,
                "n_fft": n_fft,
                "higher_is_better": False,
            }
        },
        eval_batch_size=batch_size,
    )

    return MelCepstralMetric(config=config, rngs=rngs)
