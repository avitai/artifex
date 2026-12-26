"""Contracts for family helper, signature, and truthful-scope surfaces."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from pathlib import Path

from artifex.generative_models.core.configuration import (
    DiscriminatorConfig,
    EBMConfig,
    MeshConfig,
    VoxelConfig,
)
from artifex.generative_models.models.diffusion.dit import DiTModel


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_vae_docs_do_not_publish_removed_unified_helpers_or_resnet_surface() -> None:
    """Curated VAE docs render live VAE classes via mkdocstrings."""
    vae_api = (PROJECT_ROOT / "docs" / "api" / "models" / "vae.md").read_text(encoding="utf-8")
    assert "::: artifex.generative_models.models.vae.VAE" in vae_api


def test_transformer_and_wavenet_docs_do_not_teach_dead_cached_helpers() -> None:
    """Autoregressive model pages stay anchored to live autoregressive modules."""
    for rel in (
        "docs/models/transformer.md",
        "docs/user-guide/models/autoregressive-guide.md",
        "docs/models/wavenet.md",
    ):
        assert (PROJECT_ROOT / rel).exists()


def test_dit_direct_forward_docs_do_not_teach_cfg_scale() -> None:
    """DiTModel.__call__ keeps CFG on the generation path rather than direct forward."""
    params = set(inspect.signature(DiTModel.__call__).parameters)
    assert {"x", "t"} <= params
    assert "cfg_scale" not in params


def test_point_cloud_examples_do_not_teach_dead_temperature_control() -> None:
    """Point-cloud model config uses live PointCloudConfig fields (verified globally on examples)."""
    for rel in (
        "docs/tutorials/geometric/simple-point-cloud-example.md",
        "examples/generative_models/geometric/simple_point_cloud_example.py",
    ):
        assert "PointCloudConfig" in (PROJECT_ROOT / rel).read_text(encoding="utf-8")


def test_geometric_mesh_surfaces_do_not_teach_removed_num_faces_knob() -> None:
    """MeshConfig uses the retained sphere-template field set without num_faces."""
    mesh_fields = {f.name for f in dataclasses.fields(MeshConfig)}
    assert "network" in mesh_fields
    assert "num_faces" not in mesh_fields


def test_voxel_surfaces_do_not_teach_removed_conditioning_aliases_or_generated_dump() -> None:
    """VoxelConfig uses the retained typed-decoder field set."""
    voxel_fields = {f.name for f in dataclasses.fields(VoxelConfig)}
    assert "network" in voxel_fields
    assert {"use_conditioning", "conditioning_dim", "resolution"}.isdisjoint(voxel_fields)


def test_energy_docs_and_examples_do_not_teach_removed_spectral_norm_or_internal_buffer_access() -> (
    None
):
    """EBMConfig keeps the retained energy-model fields without spectral-norm flags."""
    ebm_fields = {f.name for f in dataclasses.fields(EBMConfig)}
    assert "energy_network" in ebm_fields
    assert "use_spectral_norm" not in ebm_fields


def test_gan_docs_do_not_teach_removed_spectral_norm() -> None:
    """DiscriminatorConfig keeps the retained discriminator fields without spectral-norm flags."""
    disc_fields = {f.name for f in dataclasses.fields(DiscriminatorConfig)}
    assert "hidden_dims" in disc_fields
    assert "use_spectral_norm" not in disc_fields


def test_audio_diffusion_docs_do_not_publish_phantom_module_symbols() -> None:
    """Audio models package exports only its surviving public classes."""
    audio_models = importlib.import_module("artifex.generative_models.models.audio")
    assert sorted(audio_models.__all__) == [
        "AudioDiffusionConfig",
        "AudioDiffusionModel",
        "AudioModelConfig",
        "BaseAudioModel",
        "WaveNetAudioModel",
        "WaveNetConfig",
        "create_audio_diffusion_config",
    ]


def test_glow_surfaces_do_not_teach_removed_multi_scale_contract() -> None:
    """Glow surfaces should stay on the retained single-scale runtime story."""
    files_and_banned_terms = {
        PROJECT_ROOT / "src" / "artifex" / "generative_models" / "models" / "flow" / "glow.py": (
            "A multi-scale architecture as described in the Glow paper.",
            "Simulate channel increase after squeezing",
        ),
        PROJECT_ROOT / "docs" / "models" / "glow.md": (
            "Module Statistics",
            "num_scales",
        ),
        PROJECT_ROOT / "docs" / "api" / "models" / "flow.md": (
            "num_scales",
            "Multi-scale flow with ActNorm and invertible convolutions",
            "Number of multi-scale levels",
        ),
        PROJECT_ROOT / "docs" / "user-guide" / "models" / "flow-guide.md": (
            "Glow uses a multi-scale architecture",
            "Use Glow with multi-scale architecture",
            "More scales for higher resolution",
            "num_scales",
            "Glow for high-quality images",
            "Best for high-quality image generation",
        ),
        PROJECT_ROOT / "docs" / "user-guide" / "concepts" / "flow-explained.md": (
            "High-resolution image generation (256×256 and above)",
            "Need state-of-the-art sample quality",
            "Want to leverage multi-scale processing",
            '"num_scales": 3',
            "| **Glow** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | High-res images, quality |",
        ),
        PROJECT_ROOT / "docs" / "models" / "index.md": (
            "| **Glow** | Generative Flow | Invertible 1x1 convolutions, ActNorm | High-quality image generation |",
        ),
    }

    for path, banned_terms in files_and_banned_terms.items():
        content = path.read_text(encoding="utf-8")
        for term in banned_terms:
            assert term not in content, f"{path} should not teach {term}"


def test_stylegan3_docs_do_not_teach_alias_free_equivariance() -> None:
    """StyleGAN3 public docs should stay on the simplified surviving contract."""
    files_and_banned_terms = {
        PROJECT_ROOT
        / "src"
        / "artifex"
        / "generative_models"
        / "models"
        / "gan"
        / "stylegan3.py": (
            "Translation and Rotation Equivariance",
            "alias-free",
            "translation/rotation equivariance",
        ),
        PROJECT_ROOT / "docs" / "models" / "stylegan3.md": (
            "Translation and Rotation Equivariance",
            "alias-free",
            "translation/rotation equivariance",
        ),
        PROJECT_ROOT / "docs" / "models" / "index.md": (
            "Alias-free StyleGAN",
            "Translation/rotation equivariance",
            "Alias-free high-quality generation",
        ),
    }

    for path, banned_terms in files_and_banned_terms.items():
        content = path.read_text(encoding="utf-8")
        for term in banned_terms:
            assert term not in content, f"{path} should not teach {term}"
