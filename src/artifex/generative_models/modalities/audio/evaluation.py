"""Audio evaluation metrics and assessment tools."""

import jax
import jax.numpy as jnp

from artifex.generative_models.core.configuration.modality_config import AudioModalityConfig


class AudioMetrics:
    """Container for audio evaluation metrics."""

    def __init__(self, config: AudioModalityConfig):
        """Initialize audio metrics.

        Args:
            config: Audio modality configuration
        """
        self.config = config

    def spectral_convergence(self, generated: jax.Array, reference: jax.Array) -> float:
        """Compute spectral convergence metric.

        Args:
            generated: Generated audio
            reference: Reference audio

        Returns:
            Spectral convergence score
        """
        # Simple implementation using FFT
        gen_fft = jnp.fft.fft(generated)
        ref_fft = jnp.fft.fft(reference)

        gen_mag = jnp.abs(gen_fft)
        ref_mag = jnp.abs(ref_fft)

        # Compute normalized difference (use 2-norm for vectors); undefined when reference is silent
        numerator = jnp.linalg.norm(ref_mag - gen_mag)
        denominator = jnp.linalg.norm(ref_mag)
        has_ref = denominator > 0.0
        safe_denom = jnp.where(has_ref, denominator, jnp.ones_like(denominator))
        return float(jnp.where(has_ref, numerator / safe_denom, jnp.nan))

    def log_spectral_distance(self, generated: jax.Array, reference: jax.Array) -> float:
        """Compute log spectral distance.

        Args:
            generated: Generated audio
            reference: Reference audio

        Returns:
            Log spectral distance
        """
        gen_fft = jnp.fft.fft(generated)
        ref_fft = jnp.fft.fft(reference)

        gen_mag = jnp.abs(gen_fft) + 1e-8
        ref_mag = jnp.abs(ref_fft) + 1e-8

        log_diff = jnp.log(gen_mag) - jnp.log(ref_mag)
        return float(jnp.mean(log_diff**2))


class AudioEvaluationSuite:
    """Complete audio evaluation suite."""

    def __init__(self, config: AudioModalityConfig):
        """Initialize evaluation suite.

        Args:
            config: Audio modality configuration
        """
        self.config = config
        self.metrics = AudioMetrics(config)

    def evaluate_generation_quality(
        self, generated_audio: jax.Array, reference_audio: jax.Array | None = None
    ) -> dict[str, float]:
        """Evaluate generation quality with multiple metrics.

        Args:
            generated_audio: Generated audio samples
            reference_audio: Reference audio for comparison (optional)

        Returns:
            Dictionary of evaluation metrics
        """
        results: dict[str, float] = {}

        # Reference-based metrics
        if reference_audio is not None:
            if generated_audio.shape != reference_audio.shape:
                # Handle shape mismatch by padding/truncating
                min_len = min(generated_audio.shape[-1], reference_audio.shape[-1])
                gen_truncated = generated_audio[..., :min_len]
                ref_truncated = reference_audio[..., :min_len]
            else:
                gen_truncated = generated_audio
                ref_truncated = reference_audio

            if gen_truncated.ndim > 1:
                # Average over samples
                spectral_scores = []
                log_spectral_scores = []

                for i in range(gen_truncated.shape[0]):
                    gen_sample = gen_truncated[i]
                    ref_sample = ref_truncated[i] if ref_truncated.ndim > 1 else ref_truncated

                    spectral_scores.append(
                        self.metrics.spectral_convergence(gen_sample, ref_sample)
                    )
                    log_spectral_scores.append(
                        self.metrics.log_spectral_distance(gen_sample, ref_sample)
                    )

                results["spectral_convergence"] = float(jnp.mean(jnp.array(spectral_scores)))
                results["log_spectral_distance"] = float(jnp.mean(jnp.array(log_spectral_scores)))
            else:
                results["spectral_convergence"] = self.metrics.spectral_convergence(
                    gen_truncated, ref_truncated
                )
                results["log_spectral_distance"] = self.metrics.log_spectral_distance(
                    gen_truncated, ref_truncated
                )

        return results

    def evaluate_diversity(self, generated_samples: jax.Array) -> dict[str, float]:
        """Evaluate diversity of generated samples.

        Args:
            generated_samples: Batch of generated audio samples

        Returns:
            Diversity metrics
        """
        if generated_samples.ndim < 2:
            return {"sample_diversity": 0.0}

        n_samples = generated_samples.shape[0]
        if n_samples < 2:
            return {"sample_diversity": 0.0}

        # Compute pairwise spectral distances
        distances = []

        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                sample_i = generated_samples[i]
                sample_j = generated_samples[j]

                # Use spectral convergence as distance measure
                distance = self.metrics.spectral_convergence(sample_i, sample_j)
                distances.append(distance)

        diversity = float(jnp.mean(jnp.array(distances)))

        return {"sample_diversity": diversity}


def compute_audio_metrics(
    generated_audio: jax.Array,
    reference_audio: jax.Array | None = None,
    config: AudioModalityConfig | None = None,
) -> dict[str, float]:
    """Convenience function to compute audio metrics.

    Args:
        generated_audio: Generated audio samples
        reference_audio: Reference audio for comparison
        config: Audio modality configuration

    Returns:
        Dictionary of audio metrics
    """
    if config is None:
        config = AudioModalityConfig()

    evaluator = AudioEvaluationSuite(config)

    # Combine quality and diversity metrics
    quality_metrics = evaluator.evaluate_generation_quality(generated_audio, reference_audio)

    diversity_metrics = evaluator.evaluate_diversity(generated_audio)

    return {**quality_metrics, **diversity_metrics}
