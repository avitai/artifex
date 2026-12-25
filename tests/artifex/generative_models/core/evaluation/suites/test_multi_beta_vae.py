"""Tests for the Multi-β VAE controllable generation benchmark suite."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from artifex.benchmarks import create_benchmark_suite
from artifex.benchmarks.core import metric_values
from artifex.benchmarks.datasets.celeba import CELEBA_ATTRIBUTES, CelebADataset
from artifex.benchmarks.metrics.disentanglement import (
    DisentanglementMetric,
    MutualInformationGapMetric,
    SeparationMetric,
)
from artifex.benchmarks.metrics.image import (
    FIDMetric,
    LPIPSMetric,
    SSIMMetric,
)
from artifex.benchmarks.suites.multi_beta_vae_suite import (
    MultiBetaVAEBenchmark,
    MultiBetaVAEBenchmarkSuite,
)
from artifex.generative_models.core.configuration import EvaluationConfig


def _columns(samples: int) -> dict[str, np.ndarray]:
    """Return CelebA columns: 8-bit RGB images of 8 x 6 pixels and the 40 attributes."""
    generator = np.random.default_rng(0)
    columns: dict[str, np.ndarray] = {
        name: generator.integers(0, 2, samples).astype(bool) for name in CELEBA_ATTRIBUTES
    }
    columns["image"] = generator.integers(0, 256, (samples, 8, 6, 3), dtype=np.uint8)
    return columns


class MockMultiBetaVAE(nnx.Module):
    """Mock Multi-β VAE model for testing."""

    def __init__(self, model_name="MockVAE", *, rngs: nnx.Rngs):
        """Initialize the mock model."""
        super().__init__()
        self.model_name = model_name
        self.rngs = rngs

    def __call__(self, images, *, rngs=None):
        """Forward pass through the model."""
        return self.encode_decode(images, rngs=rngs)

    def encode_decode(self, images, *, rngs=None):
        """Encode images to latent space and decode back to image space."""
        batch_size = images.shape[0]
        latent_dim = 32

        # Mock latent codes
        if rngs is not None:
            if hasattr(rngs, "encode"):
                key = rngs.encode()
            elif hasattr(rngs, "params"):
                key = rngs.params()
            else:
                key = jax.random.key(0)
        else:
            key = jax.random.key(0)
        latent_codes = jax.random.normal(key, (batch_size, latent_dim))

        # Mock reconstructions (slightly noisy versions of originals)
        if rngs is not None:
            if hasattr(rngs, "decode"):
                noise_key = rngs.decode()
            elif hasattr(rngs, "params"):
                noise_key = rngs.params()
            else:
                noise_key = jax.random.key(1)
        else:
            noise_key = jax.random.key(1)
        noise = jax.random.normal(noise_key, images.shape) * 0.1
        reconstructions = jnp.clip(images + noise, 0.0, 1.0)

        # Mock generated images
        if rngs is not None:
            if hasattr(rngs, "generate"):
                gen_key = rngs.generate()
            elif hasattr(rngs, "params"):
                gen_key = rngs.params()
            else:
                gen_key = jax.random.key(2)
        else:
            gen_key = jax.random.key(2)
        generated_images = jax.random.uniform(gen_key, images.shape)

        return {
            "reconstructions": reconstructions,
            "latent_codes": latent_codes,
            "generated_images": generated_images,
            "reconstruction_loss": 0.1,
        }


@pytest.fixture
def rngs():
    """Create random number generator keys."""
    seed = 42
    key = jax.random.key(seed)
    return nnx.Rngs(dropout=key, params=key)


@pytest.fixture
def mock_dataset():
    """Create a small CelebA dataset."""
    return CelebADataset.from_columns(_columns(20), image_size=32)


@pytest.fixture
def mock_model(rngs):
    """Create a mock Multi-β VAE model."""
    return MockMultiBetaVAE(rngs=rngs)


class TestCelebADataset:
    """The dataset resizes the images and keeps the evaluated attributes."""

    def test_the_columns_become_arrays(self) -> None:
        columns = _columns(10)
        dataset = CelebADataset.from_columns(columns, image_size=32)

        assert len(dataset) == 10
        batch = dataset.get_batch(batch_size=4, start_idx=3)
        assert set(batch) == {"images", "attributes"}
        assert batch["images"].shape == (4, 32, 32, 3)
        assert 0.0 <= float(batch["images"].min()) <= float(batch["images"].max()) <= 1.0
        for column, name in enumerate(dataset.attribute_names):
            np.testing.assert_array_equal(batch["attributes"][:, column], columns[name][3:7])

    def test_a_sample_is_a_row_of_a_batch(self) -> None:
        dataset = CelebADataset.from_columns(_columns(3), image_size=16)
        sample, batch = dataset[1], dataset.get_batch(3)
        for name, value in sample.items():
            np.testing.assert_array_equal(value, batch[name][1])

    def test_the_last_batch_is_short_and_a_start_past_the_end_is_refused(self) -> None:
        dataset = CelebADataset.from_columns(_columns(5), image_size=8)
        assert len(dataset.get_batch(batch_size=4, start_idx=3)["images"]) == 2
        with pytest.raises(IndexError, match="start_idx 5"):
            dataset.get_batch(batch_size=4, start_idx=5)

    def test_a_missing_attribute_is_refused(self) -> None:
        columns = _columns(2)
        del columns["Smiling"]
        with pytest.raises(KeyError, match="Smiling"):
            CelebADataset.from_columns(columns, image_size=8)

    def test_attributes_of_another_length_are_refused(self) -> None:
        with pytest.raises(ValueError, match="attributes must have shape"):
            CelebADataset(np.zeros((2, 8, 8, 3)), np.zeros((3, 1)), ("Smiling",))


def test_disentanglement_metrics(rngs):
    """Test disentanglement metrics computation."""
    batch_size = 10
    latent_dim = 20
    num_factors = 5

    # Create mock data
    # Use params key if specific keys are not available
    if hasattr(rngs, "latent"):
        latent_key = rngs.latent()
    elif hasattr(rngs, "params"):
        latent_key = rngs.params()
    else:
        latent_key = jax.random.key(42)

    if hasattr(rngs, "factors"):
        factors_key = rngs.factors()
    elif hasattr(rngs, "params"):
        factors_key = rngs.params()
    else:
        factors_key = jax.random.key(43)

    latent_codes = jax.random.normal(latent_key, (batch_size, latent_dim))
    factors = jax.random.uniform(factors_key, (batch_size, num_factors))

    # Test MIG metric
    mig_config = EvaluationConfig(
        name="mig_test",
        metrics=("mig",),
        metric_params={"mig": {"higher_is_better": True}},
        eval_batch_size=32,
    )
    mig_metric = MutualInformationGapMetric(config=mig_config, rngs=rngs)
    mig_result = mig_metric.compute(factors, latent_codes)
    assert isinstance(mig_result, dict)
    assert "mig_score" in mig_result
    assert 0 <= mig_result["mig_score"] <= 1

    # Test SAP metric
    sap_config = EvaluationConfig(
        name="sap_test",
        metrics=("sap",),
        metric_params={"sap": {"higher_is_better": True}},
        eval_batch_size=32,
    )
    sap_metric = SeparationMetric(config=sap_config, rngs=rngs)
    sap_result = sap_metric.compute(factors, latent_codes)
    assert isinstance(sap_result, dict)
    assert "sap_score" in sap_result

    # Test DCI metric
    dci_config = EvaluationConfig(
        name="dci_test",
        metrics=("dci",),
        metric_params={
            "dci": {
                "higher_is_better": True,
                "weights": {
                    "disentanglement": 0.4,
                    "completeness": 0.4,
                    "informativeness": 0.2,
                },
            }
        },
        eval_batch_size=32,
    )
    dci_metric = DisentanglementMetric(config=dci_config, rngs=rngs)
    dci_results = dci_metric.compute(factors, latent_codes)
    assert isinstance(dci_results, dict)
    assert "dci_score" in dci_results
    assert "disentanglement" in dci_results
    assert "completeness" in dci_results
    assert "informativeness" in dci_results


def test_image_metrics(rngs):
    """Test image quality metrics computation."""
    batch_size = 5
    image_size = 32

    # Create mock images
    if hasattr(rngs, "images1"):
        images1_key = rngs.images1()
    elif hasattr(rngs, "params"):
        images1_key = rngs.params()
    else:
        images1_key = jax.random.key(44)

    if hasattr(rngs, "images2"):
        images2_key = rngs.images2()
    elif hasattr(rngs, "params"):
        images2_key = rngs.params()
    else:
        images2_key = jax.random.key(45)

    images1 = jax.random.uniform(images1_key, (batch_size, image_size, image_size, 3))
    images2 = jax.random.uniform(images2_key, (batch_size, image_size, image_size, 3))

    # Test FID metric
    fid_config = EvaluationConfig(
        name="fid_test",
        metrics=("fid",),
        metric_params={
            "fid": {"mock_inception": True, "demo_mode": True, "higher_is_better": False}
        },
        eval_batch_size=16,
    )
    fid_metric = FIDMetric(config=fid_config, rngs=rngs)
    fid_result = fid_metric.compute(images1, images2)
    assert isinstance(fid_result, dict)
    assert "fid_score" in fid_result

    # Test LPIPS metric
    lpips_config = EvaluationConfig(
        name="lpips_test",
        metrics=("lpips",),
        metric_params={
            "lpips": {"mock_implementation": True, "demo_mode": True, "higher_is_better": False}
        },
        eval_batch_size=32,
    )
    lpips_metric = LPIPSMetric(config=lpips_config, rngs=rngs)
    lpips_result = lpips_metric.compute(images1, images2)
    assert isinstance(lpips_result, dict)
    assert "lpips_distance" in lpips_result

    # Test SSIM metric
    ssim_config = EvaluationConfig(
        name="ssim_test",
        metrics=("ssim",),
        metric_params={"ssim": {"higher_is_better": True}},
        eval_batch_size=32,
    )
    ssim_metric = SSIMMetric(config=ssim_config, rngs=rngs)
    ssim_result = ssim_metric.compute(images1, images2)
    assert isinstance(ssim_result, dict)
    assert "ssim_score" in ssim_result
    # SSIM is mathematically bounded to [-1, 1], not [0, 1].
    # For dissimilar random images with large Gaussian filter windows,
    # SSIM can be slightly negative.
    assert -1 <= ssim_result["ssim_score"] <= 1


def test_multi_beta_vae_benchmark(mock_dataset, mock_model, rngs):
    """Test the Multi-β VAE benchmark."""
    benchmark = MultiBetaVAEBenchmark(
        dataset=mock_dataset,
        num_samples=10,
        batch_size=5,
        demo_mode=True,
        rngs=rngs,
    )

    # Run benchmark
    result = benchmark.run(mock_model, rngs=rngs)

    # Check result structure
    assert result.name == "multi_beta_vae_controllable_generation"
    assert result.tags["model_name"] == "MockVAE"
    assert isinstance(result.metrics, dict)
    assert isinstance(result.metadata, dict)

    # Check metrics
    metrics = metric_values(result)
    assert "mig_score" in metrics or "dci_score" in metrics
    assert "fid_score" in metrics
    assert "lpips_distance" in metrics
    assert "ssim_score" in metrics


def test_multi_beta_vae_benchmark_suite(mock_dataset, mock_model, rngs, caplog):
    """Test the Multi-β VAE benchmark suite."""
    # Create benchmark suite
    benchmark_suite = MultiBetaVAEBenchmarkSuite(
        dataset=mock_dataset,
        benchmark_config={
            "num_samples": 10,
            "batch_size": 5,
        },
        demo_mode=True,
        rngs=rngs,
    )

    # Check suite initialization
    assert len(benchmark_suite.benchmarks) == 1
    assert benchmark_suite.dataset is mock_dataset

    # Run all benchmarks
    with caplog.at_level("INFO"):
        results = benchmark_suite.run_all(mock_model, rngs=rngs)

    # Check results
    assert len(results) == 1
    benchmark_name = list(results.keys())[0]
    assert benchmark_name == "multi_beta_vae_controllable_generation"

    # Check result structure
    result = results[benchmark_name]
    assert result.name == "multi_beta_vae_controllable_generation"
    assert result.tags["model_name"] == "MockVAE"
    assert isinstance(result.metrics, dict)

    # Check metrics
    metrics = metric_values(result)
    assert len(metrics) > 0

    # The summary judges every image metric against its target
    for label in ("MIG Score", "FID Score", "LPIPS Score", "SSIM Score"):
        assert any(label in line and line.endswith(("PASS", "FAIL")) for line in caplog.messages), (
            label
        )


def test_the_benchmark_evaluates_the_whole_dataset_by_default(mock_dataset, mock_model, rngs):
    """Without ``num_samples`` every sample is evaluated."""
    benchmark = MultiBetaVAEBenchmark(mock_dataset, batch_size=8, demo_mode=True, rngs=rngs)
    result = benchmark.run(mock_model, rngs=rngs)
    assert result.metadata["num_samples"] == result.metadata["dataset_size"] == len(mock_dataset)


def test_the_suite_factory_needs_a_dataset(mock_dataset, rngs):
    """The factory passes the dataset and the demo switch on."""
    with pytest.raises(ValueError, match="needs a 'dataset'"):
        create_benchmark_suite("multi_beta_vae", rngs=rngs)
    config = {"dataset": mock_dataset, "demo_mode": True}
    assert create_benchmark_suite("multi_beta_vae", config, rngs=rngs).dataset is mock_dataset
