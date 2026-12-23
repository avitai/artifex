"""Image metrics for generative models.

This module provides metrics for evaluating the quality of generated images,
including FID, IS (Inception Score), LPIPS, and SSIM metrics for image generation.
"""

import logging
from collections.abc import Callable, Sequence
from typing import cast

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from calibrax.core.models import MetricDirection
from calibrax.metrics import MetricProperties, MetricSignature, MetricTier, register_metric
from calibrax.metrics.functional.generative import (
    frechet_feature_distance,
    inception_score_per_split,
)
from calibrax.metrics.functional.image import ssim as calibrax_ssim
from calibrax.metrics.plugins.image import LPIPSMetric as CalibraxLPIPSMetric

from artifex.benchmarks.metrics.core import _init_metric_from_config, MetricBase
from artifex.benchmarks.runtime_guards import demo_mode_from_mapping, require_demo_mode
from artifex.generative_models.core.configuration import EvaluationConfig


logger = logging.getLogger(__name__)


def _demo_perceptual_distances(images1: jax.Array, images2: jax.Array) -> jax.Array:
    """Per-sample demo-mode stand-in for perceptual distance: edge-weighted MSE.

    This is not LPIPS. It exists so the demo suites run without a learned backbone;
    outside demo mode ``LPIPSMetric`` delegates per-layer features to calibrax's
    ``LPIPSMetric`` plugin.

    Args:
        images1: First set of images ``[batch_size, height, width, channels]``.
        images2: Second set of images ``[batch_size, height, width, channels]``.

    Returns:
        Per-sample demo perceptual distances ``[batch_size]``.
    """
    mse = jnp.mean((images1 - images2) ** 2, axis=(1, 2, 3))

    def gradient_magnitude(image: jax.Array) -> jax.Array:
        grad_x = image[:, 1:, :-1] - image[:, :-1, :-1]
        grad_y = image[:, :-1, 1:] - image[:, :-1, :-1]
        grad_mag = jnp.sqrt(grad_x**2 + grad_y**2)
        return jnp.pad(grad_mag, ((0, 0), (0, 1), (0, 1), (0, 0)))

    edges1 = gradient_magnitude(images1)
    edges2 = gradient_magnitude(images2)
    edge_diff = jnp.mean(jnp.abs(edges1 - edges2), axis=(1, 2, 3))
    weighted_mse = mse * (1.0 + edge_diff)
    return 0.1 * jnp.sqrt(weighted_mse)


def _demo_perceptual_distance(images1: jax.Array, images2: jax.Array) -> jax.Array:
    """Batch mean of :func:`_demo_perceptual_distances`."""
    return jnp.mean(_demo_perceptual_distances(images1, images2))


_BACKBONE_PROPERTIES = MetricProperties(is_differentiable=False, is_jit_compatible=False)


@register_metric(
    "fid_from_backbone",
    tier=MetricTier.FROZEN_BACKBONE,
    domain="image",
    direction=MetricDirection.LOWER,
    description="Fréchet distance between the features a caller-supplied backbone extracts",
    signature=MetricSignature.CUSTOM,
    properties=_BACKBONE_PROPERTIES,
)
def fid_from_backbone(
    real: jax.Array,
    generated: jax.Array,
    *,
    feature_extractor: Callable[[jax.Array], jax.Array],
) -> float:
    """Fréchet Inception Distance with the backbone the caller supplies.

    Args:
        real: Real images ``[batch, height, width, channels]``.
        generated: Generated images with the same layout.
        feature_extractor: Backbone mapping an image batch to ``[batch, features]``.

    Returns:
        Fréchet distance between the two feature distributions; lower is better.
    """
    real_features = jnp.asarray(feature_extractor(real))
    generated_features = jnp.asarray(feature_extractor(generated))
    return float(frechet_feature_distance(real_features, generated_features))


def _inception_scores(
    generated: jax.Array,
    *,
    classifier: Callable[[jax.Array], jax.Array],
    splits: int,
) -> jax.Array:
    """Per-split inception scores from the softmax of the classifier's logits."""
    probabilities = nnx.softmax(jnp.asarray(classifier(generated)), axis=-1)
    return inception_score_per_split(probabilities, splits=splits)


@register_metric(
    "inception_score_from_backbone",
    tier=MetricTier.FROZEN_BACKBONE,
    domain="image",
    direction=MetricDirection.HIGHER,
    description="Inception score from the logits a caller-supplied classifier returns",
    signature=MetricSignature.CUSTOM,
    properties=_BACKBONE_PROPERTIES,
)
def inception_score_from_backbone(
    generated: jax.Array,
    *,
    classifier: Callable[[jax.Array], jax.Array],
    splits: int = 10,
) -> float:
    """Inception score with the classifier the caller supplies.

    Args:
        generated: Generated images ``[batch, height, width, channels]``.
        classifier: Backbone mapping an image batch to class logits ``[batch, classes]``.
        splits: Number of equal chunks the score is averaged over.

    Returns:
        Mean inception score over the splits; higher is better.
    """
    return float(jnp.mean(_inception_scores(generated, classifier=classifier, splits=splits)))


def _resolved_metric_rngs(rngs: nnx.Rngs | None) -> nnx.Rngs:
    """Provide a deterministic fallback RNG container for retained mock paths."""
    if rngs is not None:
        return rngs
    return nnx.Rngs(params=jax.random.PRNGKey(0))


class FIDMetric(MetricBase):
    """Fréchet Inception Distance (FID) metric for image quality evaluation.

    FID measures the distance between the feature distributions of real and
    generated images, as extracted by a pre-trained Inception model. Lower
    FID values indicate higher quality and more realistic generated images.

    Reference:
        Heusel et al. "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash
        Equilibrium"
        https://arxiv.org/abs/1706.08500
    """

    def __init__(self, *, rngs: nnx.Rngs, config: EvaluationConfig):
        """Initialize FID metric.

        Args:
            rngs: NNX Rngs for stochastic operations
            config: Evaluation configuration (must be EvaluationConfig)
        """
        self.metric_name = "fid_score"
        self.feature_extractor: Callable[[jax.Array], jax.Array]
        self.fid_params = _init_metric_from_config(
            self,
            config=config,
            rngs=rngs,
            metric_key="fid",
            modality="image",
            higher_is_better=False,
        )
        self.mock_inception = self.fid_params.get("mock_inception", False)
        self.demo_mode = demo_mode_from_mapping(self.fid_params)

        if self.mock_inception:
            require_demo_mode(
                enabled=self.demo_mode,
                component="FIDMetric",
                detail=(
                    "The retained mock Inception feature extractor is demo-only and not the "
                    "shipped benchmark dependency path."
                ),
            )

        self._initialize_feature_extractor()

    def _initialize_feature_extractor(self) -> None:
        """Initialize the configured feature extractor."""
        if self.mock_inception:
            mock_model = MockInceptionModel(rngs=_resolved_metric_rngs(self.rngs))
            self.feature_extractor = mock_model.extract_features
            logger.info("Using retained mock Inception model in explicit demo mode")
            return

        feature_extractor = self.fid_params.get("feature_extractor")
        if not callable(feature_extractor):
            raise ValueError(
                "FIDMetric requires an explicit callable feature_extractor in supported mode. "
                "Pass mock_inception=True only for the retained demo workflow."
            )
        self.feature_extractor = cast(Callable[[jax.Array], jax.Array], feature_extractor)

    def compute(
        self, real_data: jax.Array, generated_data: jax.Array, **kwargs
    ) -> dict[str, float]:
        """Compute the FID score.

        Args:
            real_data: Real images [batch_size, height, width, channels]
            generated_data: Generated images [batch_size, height, width, channels]
            **kwargs: Additional parameters

        Returns:
            dictionary with FID score
        """
        return {
            "fid_score": fid_from_backbone(
                real_data, generated_data, feature_extractor=self.feature_extractor
            )
        }

    def validate_inputs(self, real_data: jax.Array, generated_data: jax.Array) -> None:
        """Validate input data compatibility.

        Args:
            real_data: Real images
            generated_data: Generated images

        Raises:
            ValueError: If inputs are invalid
        """
        if not isinstance(real_data, jax.Array) or not isinstance(generated_data, jax.Array):
            raise ValueError("Both inputs must be jax.Array")
        if len(real_data.shape) != 4 or len(generated_data.shape) != 4:
            raise ValueError("Images must be 4D (batch, height, width, channels)")


class MockInceptionModel:
    """Mock Inception model for testing FID metric.

    This class provides a simple mock of the Inception model that returns
    random features, for use when TensorFlow is not available or for testing.
    """

    def __init__(self, feature_dim: int = 2048, *, rngs: nnx.Rngs):
        """Initialize mock Inception model.

        Args:
            feature_dim: Dimension of feature vectors
            rngs: NNX Rngs for stochastic operations
        """
        self.feature_dim = feature_dim
        self.rngs = rngs
        # One key for the life of the model: the same images map to the same features.
        self.key = self._draw_key(rngs)

    @staticmethod
    def _draw_key(rngs: nnx.Rngs) -> jax.Array:
        """Take one key from the inception stream, else params, else a fixed seed."""
        if hasattr(rngs, "inception"):
            return rngs.inception()
        if hasattr(rngs, "params"):
            return rngs.params()
        return jax.random.key(42)

    def extract_features(self, images: jax.Array) -> jax.Array:
        """Extract mock features from images.

        Args:
            images: Images to extract features from [batch_size, height, width, channels]

        Returns:
            Mock features [batch_size, feature_dim]
        """
        batch_size = images.shape[0]
        features = jax.random.normal(self.key, (batch_size, self.feature_dim))

        # Make features somewhat dependent on image content for better testing
        image_means = jnp.mean(images, axis=(1, 2, 3))
        image_stds = jnp.std(images, axis=(1, 2, 3))

        # Scale features by image statistics
        scaled_features = features * image_stds[:, None] + image_means[:, None]

        return jnp.array(scaled_features)

    def predict(self, images: jax.Array) -> jax.Array:
        """Return deterministic mock class logits for generated images."""
        batch_size = images.shape[0]
        logits = jax.random.normal(self.key, (batch_size, 1000))
        image_means = jnp.mean(images, axis=(1, 2, 3))
        return logits * (1.0 + 0.1 * image_means[:, None])


class LPIPSMetric(MetricBase):
    """Learned Perceptual Image Patch Similarity (LPIPS) metric.

    LPIPS measures perceptual similarity between images using deep features,
    which correlates better with human perception than pixel-based metrics.
    Lower LPIPS values indicate more perceptually similar images.

    Reference:
        Zhang et al. "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric"
        https://arxiv.org/abs/1801.03924
    """

    def __init__(self, *, rngs: nnx.Rngs, config: EvaluationConfig):
        """Initialize LPIPS metric.

        Args:
            rngs: NNX Rngs for stochastic operations
            config: Evaluation configuration (must be EvaluationConfig)
        """
        self.metric_name = "lpips_distance"
        lpips_params = _init_metric_from_config(
            self,
            config=config,
            rngs=rngs,
            metric_key="lpips",
            modality="image",
            higher_is_better=False,
        )
        calibrax_metric = lpips_params.pop("calibrax_lpips", None)
        self.lpips_params = lpips_params
        self.mock_implementation = self.lpips_params.get("mock_implementation", False)
        self.demo_mode = demo_mode_from_mapping(self.lpips_params)

        if self.mock_implementation:
            require_demo_mode(
                enabled=self.demo_mode,
                component="LPIPSMetric",
                detail=(
                    "The retained LPIPS path uses a placeholder perceptual distance backend and "
                    "is demo-only."
                ),
            )

        self._initialize_lpips_model(calibrax_metric=calibrax_metric)

    def _initialize_lpips_model(
        self,
        *,
        calibrax_metric: CalibraxLPIPSMetric | None = None,
    ) -> None:
        """Initialize LPIPS model or calibrax plugin delegation."""
        self.feature_extractor: Callable[[jax.Array], Sequence[jax.Array]] | None = None
        if self.mock_implementation:
            self._calibrax_lpips: CalibraxLPIPSMetric | None = None
            logger.info("Using retained mock LPIPS implementation in explicit demo mode")
            return

        feature_extractor = self.lpips_params.get("feature_extractor")
        if not callable(feature_extractor):
            raise RuntimeError(
                "LPIPSMetric requires a callable feature_extractor in "
                "config.metric_params['lpips'] (or mock_implementation=True in demo mode)."
            )
        self.feature_extractor = cast(
            Callable[[jax.Array], Sequence[jax.Array]],
            feature_extractor,
        )
        if isinstance(calibrax_metric, CalibraxLPIPSMetric):
            self._calibrax_lpips = calibrax_metric
            return
        feature_channels = tuple(
            self.lpips_params.get("feature_channels", (64, 128, 256, 512, 512))
        )
        self._calibrax_lpips = CalibraxLPIPSMetric(
            feature_channels=feature_channels,
            rngs=_resolved_metric_rngs(self.rngs),
        )

    def compute(
        self, real_data: jax.Array, generated_data: jax.Array, **kwargs
    ) -> dict[str, float]:
        """Compute LPIPS score between two sets of images.

        Args:
            real_data: Real images [batch_size, height, width, channels]
            generated_data: Generated images [batch_size, height, width, channels]
            **kwargs: Additional parameters

        Returns:
            dictionary with LPIPS score
        """
        if self.mock_implementation:
            lpips_score = float(_demo_perceptual_distance(real_data, generated_data))
            return {"lpips_distance": lpips_score}

        if self.feature_extractor is None or self._calibrax_lpips is None:
            raise RuntimeError(
                "LPIPSMetric requires a callable feature_extractor in "
                "config.metric_params['lpips'] outside explicit demo mode."
            )
        features_a = self.feature_extractor(real_data)
        features_b = self.feature_extractor(generated_data)
        self._calibrax_lpips.reset()
        self._calibrax_lpips.update(features_a=features_a, features_b=features_b)
        result = self._calibrax_lpips.compute()
        return {"lpips_distance": float(result["lpips"])}

    def compute_distance(self, images1: jax.Array, images2: jax.Array) -> jax.Array:
        """Compute per-sample LPIPS distance between two image batches.

        Args:
            images1: First set of images [batch_size, H, W, C]
            images2: Second set of images [batch_size, H, W, C]

        Returns:
            Per-sample LPIPS distances [batch_size]

        Raises:
            RuntimeError: If neither demo mode nor a feature extractor is configured.
        """
        if self.mock_implementation:
            return _demo_perceptual_distances(images1, images2)

        if self.feature_extractor is None or self._calibrax_lpips is None:
            raise RuntimeError(
                "LPIPSMetric requires a callable feature_extractor in "
                "config.metric_params['lpips'] outside explicit demo mode."
            )
        features_a = self.feature_extractor(images1)
        features_b = self.feature_extractor(images2)
        total: jax.Array | None = None
        for feat_a, feat_b, linear in zip(
            features_a, features_b, self._calibrax_lpips._layer_weights, strict=True
        ):
            diff = jnp.asarray(feat_a) - jnp.asarray(feat_b)
            weighted = linear(diff)
            reduce_axes = tuple(range(1, weighted.ndim))
            term = jnp.mean(weighted**2, axis=reduce_axes)
            total = term if total is None else total + term
        if total is None:
            return jnp.zeros((images1.shape[0],), dtype=images1.dtype)
        return total

    def validate_inputs(self, real_data: jax.Array, generated_data: jax.Array) -> None:
        """Validate input data compatibility.

        Args:
            real_data: Real images
            generated_data: Generated images

        Raises:
            ValueError: If inputs are invalid
        """
        if not isinstance(real_data, jax.Array) or not isinstance(generated_data, jax.Array):
            raise ValueError("Both inputs must be jax.Array")
        if real_data.shape != generated_data.shape:
            raise ValueError("Input shapes must match")
        if len(real_data.shape) != 4 or real_data.shape[-1] != 3:
            raise ValueError("Images must be 4D with 3 channels")


class SSIMMetric(MetricBase):
    """Structural Similarity Index Measure (SSIM) metric.

    SSIM measures the similarity between two images based on luminance,
    contrast, and structure. Higher SSIM values indicate more similar images.

    Reference:
        Wang et al. "Image quality assessment: from error visibility to structural similarity"
        https://ieeexplore.ieee.org/document/1284395
    """

    def __init__(self, *, rngs: nnx.Rngs, config: EvaluationConfig):
        """Initialize SSIM metric.

        Args:
            rngs: NNX Rngs for stochastic operations
            config: Evaluation configuration (must be EvaluationConfig)
        """
        self.metric_name = "ssim_score"

        # SSIM parameters from config
        ssim_params = _init_metric_from_config(
            self,
            config=config,
            rngs=rngs,
            metric_key="ssim",
            modality="image",
            higher_is_better=True,
        )
        self.K1 = ssim_params.get("K1", 0.01)
        self.K2 = ssim_params.get("K2", 0.03)
        self.window_size = ssim_params.get("window_size", 11)
        self.sigma = ssim_params.get("sigma", 1.5)

    def compute(
        self, real_data: jax.Array, generated_data: jax.Array, **kwargs
    ) -> dict[str, float]:
        """Compute SSIM score between two sets of images.

        Delegates per-image SSIM computation to calibrax.

        Args:
            real_data: Real images [batch_size, height, width, channels]
            generated_data: Generated images [batch_size, height, width, channels]
            **kwargs: Additional parameters

        Returns:
            dictionary with SSIM score
        """

        def _ssim_single(img1: jax.Array, img2: jax.Array) -> jax.Array:
            return calibrax_ssim(
                img1,
                img2,
                filter_size=self.window_size,
                k1=self.K1,
                k2=self.K2,
                filter_sigma=self.sigma,
            )

        ssim_per_image = jax.vmap(_ssim_single)(real_data, generated_data)
        ssim_score = float(jnp.mean(ssim_per_image))
        return {"ssim_score": ssim_score}

    def validate_inputs(self, real_data: jax.Array, generated_data: jax.Array) -> None:
        """Validate input data compatibility.

        Args:
            real_data: Real images
            generated_data: Generated images

        Raises:
            ValueError: If inputs are invalid
        """
        if not isinstance(real_data, jax.Array) or not isinstance(generated_data, jax.Array):
            raise ValueError("Both inputs must be jax.Array")
        if real_data.shape != generated_data.shape:
            raise ValueError("Input shapes must match")
        if len(real_data.shape) != 4:
            raise ValueError("Images must be 4D (batch, height, width, channels)")


class ISMetric(MetricBase):
    """Inception Score (IS) metric for image quality evaluation.

    Inception Score measures the quality and diversity of generated images
    by computing the KL divergence between the conditional and marginal
    label distributions of a pre-trained Inception model.
    Higher IS values indicate better quality and diversity.

    Reference:
        Salimans et al. "Improved Techniques for Training GANs"
        https://arxiv.org/abs/1606.03498
    """

    def __init__(self, *, rngs: nnx.Rngs, config: EvaluationConfig):
        """Initialize IS metric.

        Args:
            rngs: NNX Rngs for stochastic operations
            config: Evaluation configuration (must be EvaluationConfig)
        """
        self.metric_name = "inception_score"

        # IS parameters from config
        is_params = _init_metric_from_config(
            self,
            config=config,
            rngs=rngs,
            metric_key="inception_score",
            modality="image",
            higher_is_better=True,
        )
        self.mock_inception = is_params.get("mock_inception", False)
        self.demo_mode = demo_mode_from_mapping(is_params)
        self.splits = is_params.get("splits", 10)
        self.classifier: Callable[[jax.Array], jax.Array]

        if self.mock_inception:
            require_demo_mode(
                enabled=self.demo_mode,
                component="ISMetric",
                detail=(
                    "The retained mock Inception classifier is demo-only and not the shipped "
                    "benchmark dependency path."
                ),
            )

        self._initialize_classifier(is_params)

    def _initialize_classifier(self, is_params: dict[str, object]) -> None:
        """Initialize the configured classifier."""
        if self.mock_inception:
            mock_model = MockInceptionModel(rngs=_resolved_metric_rngs(self.rngs))
            self.classifier = mock_model.predict
            logger.info("Using retained mock Inception classifier in explicit demo mode")
            return

        classifier = is_params.get("classifier")
        if not callable(classifier):
            raise ValueError(
                "ISMetric requires an explicit callable classifier in supported mode. "
                "Pass mock_inception=True only for the retained demo workflow."
            )
        self.classifier = cast(Callable[[jax.Array], jax.Array], classifier)

    def compute(
        self, real_data: jax.Array, generated_data: jax.Array, **kwargs
    ) -> dict[str, float]:
        """Compute the Inception Score of the generated images.

        Args:
            real_data: Real images; unused, the score reads generated images only
            generated_data: Generated images [batch_size, height, width, channels]
            **kwargs: Additional parameters

        Returns:
            dictionary with the mean score and its spread over the splits
        """
        scores = _inception_scores(generated_data, classifier=self.classifier, splits=self.splits)
        return {
            "inception_score": float(jnp.mean(scores)),
            "inception_score_std": float(jnp.std(scores)),
        }

    def validate_inputs(self, real_data: jax.Array, generated_data: jax.Array) -> None:
        """Validate input data compatibility.

        Args:
            real_data: Real images
            generated_data: Generated images

        Raises:
            ValueError: If inputs are invalid
        """
        if not isinstance(generated_data, jax.Array):
            raise ValueError("Generated data must be jax.Array")
        if len(generated_data.shape) != 4:
            raise ValueError("Images must be 4D (batch, height, width, channels)")


# Factory functions for creating metrics with unified configuration
def create_fid_metric(
    rngs: nnx.Rngs,
    mock_inception: bool = False,
    feature_extractor: Callable[[jax.Array], jax.Array] | None = None,
    batch_size: int = 32,
    config_name: str = "fid_metric",
) -> FIDMetric:
    """Create FID metric with unified configuration.

    Args:
        rngs: NNX Rngs for stochastic operations
        mock_inception: Whether to use mock inception model
        feature_extractor: Callable feature extractor for supported mode
        batch_size: Evaluation batch size
        config_name: Name for the configuration

    Returns:
        Configured FID metric
    """
    fid_params: dict[str, object] = {
        "mock_inception": mock_inception,
        "higher_is_better": False,
    }
    if feature_extractor is not None:
        fid_params["feature_extractor"] = feature_extractor

    config = EvaluationConfig(
        name=config_name,
        metrics=("fid",),
        metric_params={"fid": fid_params},
        eval_batch_size=batch_size,
    )

    return FIDMetric(rngs=rngs, config=config)


def create_lpips_metric(
    rngs: nnx.Rngs,
    mock_implementation: bool = False,
    batch_size: int = 32,
    config_name: str = "lpips_metric",
) -> LPIPSMetric:
    """Create LPIPS metric with unified configuration.

    Args:
        rngs: NNX Rngs for stochastic operations
        mock_implementation: Whether to use mock implementation
        batch_size: Evaluation batch size
        config_name: Name for the configuration

    Returns:
        Configured LPIPS metric
    """
    config = EvaluationConfig(
        name=config_name,
        metrics=("lpips",),
        metric_params={
            "lpips": {
                "mock_implementation": mock_implementation,
                "higher_is_better": False,
            }
        },
        eval_batch_size=batch_size,
    )

    return LPIPSMetric(rngs=rngs, config=config)


def create_ssim_metric(
    rngs: nnx.Rngs,
    window_size: int = 11,
    batch_size: int = 32,
    config_name: str = "ssim_metric",
) -> SSIMMetric:
    """Create SSIM metric with unified configuration.

    Args:
        rngs: NNX Rngs for stochastic operations
        window_size: Window size for SSIM computation
        batch_size: Evaluation batch size
        config_name: Name for the configuration

    Returns:
        Configured SSIM metric
    """
    config = EvaluationConfig(
        name=config_name,
        metrics=("ssim",),
        metric_params={
            "ssim": {
                "window_size": window_size,
                "higher_is_better": True,
            }
        },
        eval_batch_size=batch_size,
    )

    return SSIMMetric(rngs=rngs, config=config)


def create_is_metric(
    rngs: nnx.Rngs,
    mock_inception: bool = False,
    classifier: Callable[[jax.Array], jax.Array] | None = None,
    splits: int = 10,
    batch_size: int = 32,
    config_name: str = "is_metric",
) -> ISMetric:
    """Create Inception Score metric with unified configuration.

    Args:
        rngs: NNX Rngs for stochastic operations
        mock_inception: Whether to use mock inception model
        classifier: Callable classifier for supported mode
        splits: Number of splits for IS calculation
        batch_size: Evaluation batch size
        config_name: Name for the configuration

    Returns:
        Configured IS metric
    """
    is_params: dict[str, object] = {
        "mock_inception": mock_inception,
        "splits": splits,
        "higher_is_better": True,
    }
    if classifier is not None:
        is_params["classifier"] = classifier

    config = EvaluationConfig(
        name=config_name,
        metrics=("inception_score",),
        metric_params={"inception_score": is_params},
        eval_batch_size=batch_size,
    )

    return ISMetric(rngs=rngs, config=config)
