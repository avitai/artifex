"""Contracts for the public generative loss surface."""

import importlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_core_losses_public_surface_matches_expected_primitives() -> None:
    """Loss modules expose the exact primitive set, without duplicate suite facades."""
    losses_module = importlib.import_module("artifex.generative_models.core.losses")

    assert sorted(losses_module.__all__) == [
        "ArcFaceLoss",
        "ContrastiveLoss",
        "CosFaceLoss",
        "MeshLoss",
        "MetricLearningLoss",
        "NTXentLoss",
        "PerceptualLoss",
        "ProxyAnchorLoss",
        "ProxyNCALoss",
        "TripletMarginLoss",
        "binary_cross_entropy",
        "chamfer_distance",
        "contextual_loss",
        "create_vgg_perceptual_loss",
        "dice_loss",
        "earth_mover_distance",
        "energy_distance",
        "feature_reconstruction_loss",
        "focal_loss",
        "gaussian_kl_divergence",
        "get_mesh_loss",
        "get_point_cloud_loss",
        "get_voxel_loss",
        "gradient_penalty",
        "hausdorff_distance",
        "hinge_discriminator_loss",
        "hinge_generator_loss",
        "huber_loss",
        "js_divergence",
        "kl_divergence",
        "l1_regularization",
        "l2_regularization",
        "least_squares_discriminator_loss",
        "least_squares_generator_loss",
        "mae_loss",
        "maximum_mean_discrepancy",
        "mse_loss",
        "orthogonal_regularization",
        "psnr_loss",
        "reduce_masked_per_sample_loss",
        "reverse_kl_divergence",
        "spectral_norm_regularization",
        "style_loss",
        "total_variation_loss",
        "vanilla_discriminator_loss",
        "vanilla_generator_loss",
        "wasserstein_discriminator_loss",
        "wasserstein_distance",
        "wasserstein_generator_loss",
    ]


def test_loss_docs_do_not_teach_deleted_suite_builders() -> None:
    """The deleted composable-loss page stays absent while live loss docs remain."""
    assert not (PROJECT_ROOT / "docs" / "core" / "composable.md").exists()
    for doc_path in (
        PROJECT_ROOT / "docs" / "tutorials" / "losses" / "loss-examples.md",
        PROJECT_ROOT / "docs" / "api" / "core" / "losses.md",
    ):
        assert doc_path.exists()


def test_core_loss_docs_teach_primitive_and_calibrax_backed_surface() -> None:
    """The core loss docs describe the surviving primitive surface."""
    loss_docs = PROJECT_ROOT / "docs" / "api" / "core" / "losses.md"
    content = loss_docs.read_text(encoding="utf-8")

    for term in ("CalibraX", "primitives", "explicit"):
        assert term in content, f"{loss_docs} should document the narrower {term} story"


def test_gan_docs_do_not_teach_fake_single_objective_loss_fn() -> None:
    """GAN docs teach explicit generator/discriminator objectives."""
    gan_docs = PROJECT_ROOT / "docs" / "api" / "models" / "gan.md"
    content = gan_docs.read_text(encoding="utf-8")

    for term in (
        "generator_objective",
        "discriminator_objective",
        "NotImplementedError",
        "GAN training requires separate generator and discriminator objectives",
    ):
        assert term in content, f"{gan_docs} should document {term}"


def test_cyclegan_docs_do_not_teach_fake_single_objective_loss_fn() -> None:
    """CycleGAN docs describe explicit generator/discriminator objectives."""
    cyclegan_docs = PROJECT_ROOT / "docs" / "models" / "cyclegan.md"
    content = cyclegan_docs.read_text(encoding="utf-8")

    for term in (
        "generator_objective",
        "discriminator_objective",
        "CycleGAN training does not expose a combined `loss_fn(...)`",
    ):
        assert term in content, f"{cyclegan_docs} should document {term}"


def test_model_loss_examples_and_docs_use_total_loss_contract() -> None:
    """Model-facing examples and docs exist (code blocks and imports verified globally)."""
    for path in (
        PROJECT_ROOT / "examples" / "generative_models" / "image" / "vae" / "advanced_vae.py",
        PROJECT_ROOT / "examples" / "generative_models" / "energy" / "simple_ebm_example.py",
        PROJECT_ROOT / "docs" / "tutorials" / "advanced" / "advanced-vae.md",
        PROJECT_ROOT / "docs" / "tutorials" / "energy" / "simple-ebm.md",
    ):
        assert path.exists()
        assert "total_loss" in path.read_text(encoding="utf-8")


def test_geometric_docs_and_examples_only_teach_runtime_backed_loss_owners() -> None:
    """Geometric docs and examples teach the retained geometric loss and config surfaces."""
    per_file_contracts = {
        PROJECT_ROOT
        / "examples"
        / "generative_models"
        / "geometric"
        / "geometric_losses_demo.py": (
            "chamfer_distance",
            "earth_mover_distance",
            "hausdorff_distance",
            "get_mesh_loss",
        ),
        PROJECT_ROOT
        / "examples"
        / "generative_models"
        / "geometric"
        / "geometric_models_demo.py": (
            "PointCloudConfig(",
            "MeshConfig(",
            "VoxelConfig(",
        ),
        PROJECT_ROOT / "docs" / "tutorials" / "geometric" / "geometric-losses-demo.md": (
            "chamfer_distance",
            "earth_mover_distance",
            "hausdorff_distance",
            "get_mesh_loss",
        ),
        PROJECT_ROOT / "docs" / "tutorials" / "geometric" / "geometric-models-demo.md": (
            "PointCloudConfig(",
            "MeshConfig(",
            "VoxelConfig(",
        ),
    }

    for path, required_terms in per_file_contracts.items():
        content = path.read_text(encoding="utf-8")
        for term in required_terms:
            assert term in content, f"{path} should document the retained geometric surface {term}"
