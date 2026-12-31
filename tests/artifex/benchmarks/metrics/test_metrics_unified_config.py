"""Test metrics with unified configuration system.

Following TDD principles - write tests first, then implement.
"""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.metrics.plugins.image import (
    load_lpips_backbone,
    LPIPSMetric as CalibraxLPIPSMetric,
)
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import EvaluationConfig


class TestImageMetricsUnifiedConfig:
    """Test image metrics with new unified configuration system."""

    @pytest.fixture
    def rngs(self):
        """Create test RNGs."""
        return nnx.Rngs(42)

    @pytest.fixture
    def test_images(self):
        """Create test image data."""
        batch_size = 4
        real_images = jnp.ones((batch_size, 32, 32, 3))
        generated_images = jnp.ones((batch_size, 32, 32, 3)) * 0.9
        return real_images, generated_images

    def test_fid_metric_requires_evaluation_config(self, rngs):
        """Test that FID metric requires EvaluationConfig."""
        from artifex.benchmarks.metrics.image import FIDMetric

        # Should only accept EvaluationConfig, not dict
        config = EvaluationConfig(
            name="fid_metric",
            metrics=("fid",),
            metric_params={
                "fid": {
                    "mock_inception": True,
                    "demo_mode": True,
                    "higher_is_better": False,
                }
            },
            eval_batch_size=64,
        )

        # This should work
        metric = FIDMetric(rngs=rngs, config=config)
        assert metric.config == config
        assert metric.eval_batch_size == 64

        # This should NOT work anymore - no backward compatibility
        with pytest.raises(TypeError, match="config must be an EvaluationConfig"):
            FIDMetric(rngs=rngs, config={"name": "fid"})

    def test_fid_metric_computation(self, rngs, test_images):
        """Test FID metric computation with typed config."""
        from artifex.benchmarks.metrics.image import FIDMetric

        config = EvaluationConfig(
            name="fid_test",
            metrics=("fid",),
            metric_params={
                "fid": {
                    "mock_inception": True,
                    "demo_mode": True,
                    "higher_is_better": False,
                }
            },
            eval_batch_size=32,
        )

        metric = FIDMetric(rngs=rngs, config=config)
        real_images, generated_images = test_images

        result = metric.compute(real_images, generated_images)

        assert "fid_score" in result
        assert isinstance(result["fid_score"], float)
        assert result["fid_score"] >= 0

    def test_fid_metric_supported_mode_requires_feature_extractor(self, rngs, test_images):
        """Test FID supported mode requires an explicit feature extractor."""
        from artifex.benchmarks.metrics.image import FIDMetric

        missing_config = EvaluationConfig(
            name="fid_missing_extractor",
            metrics=("fid",),
            metric_params={"fid": {"higher_is_better": False}},
        )
        with pytest.raises(ValueError, match="feature_extractor"):
            FIDMetric(rngs=rngs, config=missing_config)

        def feature_extractor(images):
            flat = images.reshape((images.shape[0], -1))
            return flat[:, :16]

        config = EvaluationConfig(
            name="fid_supported",
            metrics=("fid",),
            metric_params={
                "fid": {
                    "feature_extractor": feature_extractor,
                    "higher_is_better": False,
                }
            },
        )
        metric = FIDMetric(rngs=rngs, config=config)
        real_images, generated_images = test_images
        result = metric.compute(real_images, generated_images)

        assert "fid_score" in result
        assert isinstance(result["fid_score"], float)

    def test_lpips_metric_requires_evaluation_config(self, rngs):
        """Test that LPIPS metric requires EvaluationConfig and works without demo mode."""
        from artifex.benchmarks.metrics.image import LPIPSMetric

        config = EvaluationConfig(
            name="lpips_metric",
            metrics=("lpips",),
            metric_params={
                "lpips": {
                    "backbone": "squeeze",
                    "higher_is_better": False,
                }
            },
            eval_batch_size=16,
        )

        metric = LPIPSMetric(rngs=rngs, config=config)
        assert metric.config == config

        # No dict configs allowed
        with pytest.raises(TypeError):
            LPIPSMetric(rngs=rngs, config={"name": "lpips"})

    def test_lpips_metric_delegates_to_calibrax_and_matches_lpips_v01_reference(self, rngs):
        """LPIPSMetric delegates to calibrax LPIPSMetric.compute_from_images and matches lpips 0.1.4."""
        from artifex.benchmarks.metrics.image import LPIPSMetric

        seed = 20260146
        img_a_np = (
            np.random.default_rng(seed).uniform(-1.0, 1.0, size=(1, 66, 66, 3)).astype(np.float32)
        )
        img_b_np = (
            np.random.default_rng(seed + 1)
            .uniform(-1.0, 1.0, size=(1, 66, 66, 3))
            .astype(np.float32)
        )
        assert (
            hashlib.sha256(img_a_np.tobytes() + img_b_np.tobytes()).hexdigest()
            == "f2dc4de1f6804c90b70e0df61f1c3c869425bf26b4ad26a155111016ed01c4c0"
        )
        # External float64 reference value recorded from lpips 0.1.4 (squeeze v0.1).
        lpips_v01_expected = np.asarray([0.11530113719514162], dtype=np.float64)

        img_a = jnp.asarray(img_a_np, dtype=jnp.float32)
        img_b = jnp.asarray(img_b_np, dtype=jnp.float32)

        config = EvaluationConfig(
            name="lpips_ref",
            metrics=("lpips",),
            metric_params={"lpips": {"backbone": "squeeze", "higher_is_better": False}},
            eval_batch_size=4,
        )
        metric = LPIPSMetric(rngs=rngs, config=config)
        calibrax_metric = CalibraxLPIPSMetric(backbone="squeeze", load_backbone=True)

        per_sample = metric.compute_distance(img_a, img_b)
        calibrax_per_sample = calibrax_metric.compute_from_images(img_a, img_b, normalize=False)
        np.testing.assert_array_equal(np.asarray(per_sample), np.asarray(calibrax_per_sample))

        with jax.enable_x64(True):
            metric64 = CalibraxLPIPSMetric(
                backbone="squeeze",
                feature_extractor=load_lpips_backbone(
                    "squeeze", pretrained=True, dtype=jnp.float64
                ),
            )
            cond = float(
                mixed_condition_number(
                    lambda x, y: metric64.compute_from_images(x, y, normalize=False),
                    jnp.asarray(img_a_np, dtype=jnp.float64),
                    jnp.asarray(img_b_np, dtype=jnp.float64),
                )
            )
        assert_forward_error(
            per_sample,
            lpips_v01_expected,
            condition=cond,
            what="artifex LPIPSMetric vs float64 lpips 0.1.4 (squeeze)",
        )

        result = metric.compute(img_a, img_b)
        assert set(result) == {"lpips_distance"}
        assert result["lpips_distance"] == float(jnp.mean(calibrax_per_sample))
        assert metric.compute(img_a, img_a)["lpips_distance"] == 0.0

        # [0, 1] inputs with normalize=True match [-1, 1] inputs.
        norm_config = EvaluationConfig(
            name="lpips_norm",
            metrics=("lpips",),
            metric_params={
                "lpips": {"backbone": "squeeze", "normalize": True, "higher_is_better": False}
            },
            eval_batch_size=4,
        )
        norm_metric = LPIPSMetric(rngs=rngs, config=norm_config)
        img_a_01 = (img_a + jnp.float32(1.0)) * jnp.float32(0.5)
        img_b_01 = (img_b + jnp.float32(1.0)) * jnp.float32(0.5)
        assert_forward_error(
            norm_metric.compute_distance(img_a_01, img_b_01),
            lpips_v01_expected,
            condition=cond,
            what="artifex LPIPSMetric normalize=True vs float64 lpips 0.1.4",
        )

    @pytest.mark.parametrize(
        "bad_params",
        [
            {"mock_implementation": True, "demo_mode": True, "higher_is_better": False},
            {"normalise": True, "higher_is_better": False},
            {"backbone_name": "squeeze", "higher_is_better": False},
        ],
    )
    def test_lpips_metric_rejects_unknown_lpips_params_keys(self, rngs, bad_params):
        """Any unknown or misspelled lpips_params key (including mock_implementation) is rejected."""
        from artifex.benchmarks.metrics.image import LPIPSMetric

        config = EvaluationConfig(
            name="lpips_unknown_key",
            metrics=("lpips",),
            metric_params={"lpips": bad_params},
            eval_batch_size=4,
        )
        expected_key = sorted(set(bad_params) - {"higher_is_better"})[0]
        with pytest.raises(ValueError, match=expected_key):
            LPIPSMetric(rngs=rngs, config=config)

    def test_metric_factory_functions(self, rngs, test_images):
        """Test metric factory functions."""
        from artifex.benchmarks.metrics.image import create_fid_metric, create_lpips_metric

        # Factory functions should return properly configured metrics
        fid_metric = create_fid_metric(rngs=rngs, mock_inception=True, batch_size=128)

        assert isinstance(fid_metric.config, EvaluationConfig)
        assert fid_metric.config.eval_batch_size == 128
        assert "fid" in fid_metric.config.metrics

        lpips_metric = create_lpips_metric(rngs=rngs, backbone="squeeze", batch_size=64)

        assert isinstance(lpips_metric.config, EvaluationConfig)
        assert lpips_metric.config.eval_batch_size == 64
        assert "lpips" in lpips_metric.config.metrics

    def test_ssim_metric_with_config(self, rngs, test_images):
        """Test SSIM metric with evaluation config."""
        from artifex.benchmarks.metrics.image import SSIMMetric

        config = EvaluationConfig(
            name="ssim_metric",
            metrics=("ssim",),
            metric_params={
                "ssim": {
                    "higher_is_better": True,
                    "window_size": 11,
                }
            },
            eval_batch_size=32,
        )

        metric = SSIMMetric(rngs=rngs, config=config)
        real_images, generated_images = test_images

        result = metric.compute(real_images, generated_images)

        assert "ssim_score" in result
        assert 0 <= result["ssim_score"] <= 1

    def test_is_metric_with_config(self, rngs, test_images):
        """Test Inception Score metric with evaluation config."""
        from artifex.benchmarks.metrics.image import ISMetric

        config = EvaluationConfig(
            name="is_metric",
            metrics=("inception_score",),
            metric_params={
                "inception_score": {
                    "mock_inception": True,
                    "demo_mode": True,
                    "splits": 10,
                    "higher_is_better": True,
                }
            },
            eval_batch_size=32,
        )

        metric = ISMetric(rngs=rngs, config=config)
        real_images, generated_images = test_images

        with pytest.raises(ValueError, match="splits"):
            metric.compute(real_images, generated_images)

        metric = ISMetric(
            rngs=rngs,
            config=EvaluationConfig(
                name="is_metric",
                metrics=("inception_score",),
                metric_params={
                    "inception_score": {"mock_inception": True, "demo_mode": True, "splits": 2}
                },
            ),
        )
        result = metric.compute(real_images, generated_images)

        assert set(result) == {"inception_score", "inception_score_std"}
        assert result["inception_score"] >= 1.0
        assert result["inception_score_std"] >= 0.0

    def test_is_metric_supported_mode_requires_classifier(self, rngs, test_images):
        """Test Inception Score supported mode requires an explicit classifier."""
        from artifex.benchmarks.metrics.image import ISMetric

        missing_config = EvaluationConfig(
            name="is_missing_classifier",
            metrics=("inception_score",),
            metric_params={"inception_score": {"higher_is_better": True}},
        )
        with pytest.raises(ValueError, match="classifier"):
            ISMetric(rngs=rngs, config=missing_config)

        def classifier(images):
            batch_size = images.shape[0]
            logits = jnp.linspace(-1.0, 1.0, 10)
            return jnp.tile(logits[None, :], (batch_size, 1))

        config = EvaluationConfig(
            name="is_supported",
            metrics=("inception_score",),
            metric_params={
                "inception_score": {
                    "classifier": classifier,
                    "splits": 2,
                    "higher_is_better": True,
                }
            },
        )
        metric = ISMetric(rngs=rngs, config=config)
        real_images, generated_images = test_images
        result = metric.compute(real_images, generated_images)

        assert "inception_score" in result
        assert result["inception_score"] > 0

    def test_config_factory_creates_named_config(self, rngs):
        """Test that metric factory creates properly named config."""
        from artifex.benchmarks.metrics.image import create_fid_metric

        # Create a metric with a unique name
        metric = create_fid_metric(rngs=rngs, config_name="test_fid_config", mock_inception=True)

        # Verify the config was created with the correct name
        assert metric.config.name == "test_fid_config"
        assert "fid" in metric.config.metrics

    def test_metric_base_integration(self, rngs):
        """Test that metrics properly integrate with MetricBase."""
        from artifex.benchmarks.metrics.core import MetricBase
        from artifex.benchmarks.metrics.image import FIDMetric

        config = EvaluationConfig(
            name="fid_base_test",
            metrics=("fid",),
            metric_params={"fid": {"mock_inception": True, "demo_mode": True}},
        )

        metric = FIDMetric(rngs=rngs, config=config)

        # Should be instance of MetricBase
        assert isinstance(metric, MetricBase)

        # Should have required attributes from base
        assert hasattr(metric, "compute")
        assert hasattr(metric, "validate_inputs")


class TestTextMetricsUnifiedConfig:
    """Test text metrics with unified configuration."""

    @pytest.fixture
    def rngs(self):
        return nnx.Rngs(42)

    @pytest.fixture
    def test_texts(self):
        """Create test text data."""
        real_texts = ["This is a test.", "Another test sentence."]
        generated_texts = ["This is test.", "Another sentence test."]
        return real_texts, generated_texts

    def test_bleu_metric_requires_config(self, rngs):
        """Test BLEU metric with unified config."""
        from artifex.benchmarks.metrics.text import BLEUMetric

        config = EvaluationConfig(
            name="bleu_metric",
            metrics=("bleu",),
            metric_params={
                "bleu": {
                    "max_n": 4,
                    "smooth": True,
                }
            },
        )

        metric = BLEUMetric(rngs=rngs, config=config)
        assert metric.config == config

        # No dict allowed
        with pytest.raises(TypeError):
            BLEUMetric(rngs=rngs, config={"name": "bleu"})


class TestAudioMetricsUnifiedConfig:
    """Test audio metrics with unified configuration."""

    @pytest.fixture
    def rngs(self):
        return nnx.Rngs(42)

    def test_spectral_metric_requires_config(self, rngs):
        """Test spectral metric with unified config."""
        from artifex.benchmarks.metrics.audio import SpectralMetric

        config = EvaluationConfig(
            name="spectral_metric",
            metrics=("spectral_distance",),
            metric_params={
                "spectral_distance": {
                    "sample_rate": 16000,
                    "n_fft": 2048,
                }
            },
        )

        metric = SpectralMetric(rngs=rngs, config=config)
        assert isinstance(metric.config, EvaluationConfig)
