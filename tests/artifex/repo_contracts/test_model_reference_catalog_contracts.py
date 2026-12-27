from __future__ import annotations

from pathlib import Path

from tests.utils.fresh_interpreter import run_repo_json
from tests.utils.markdown import imports, python_blocks


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_models_index_uses_live_supported_model_owners() -> None:
    """The model index should teach the live owner packages and imports only."""
    docs = (REPO_ROOT / "docs/models/index.md").read_text(encoding="utf-8")
    payload = run_repo_json(
        "from substrax.testing import report; "
        "from pathlib import Path; "
        "import artifex.generative_models.models.diffusion as diffusion; "
        "report({"
        "'diffusion_exports': sorted(diffusion.__all__), "
        "'common_unet_exists': Path('src/artifex/generative_models/models/common/unet.py').exists(), "
        "'common_conditioning_exists': Path('src/artifex/generative_models/models/common/conditioning.py').exists(), "
        "'stylegan_exists': Path('src/artifex/generative_models/models/gan/stylegan.py').exists()"
        "})"
    )

    for required in [
        "DiTModel",
        "artifex.generative_models.models.diffusion.stable_diffusion import StableDiffusionModel",
        "artifex.generative_models.models.backbones.unet",
        "UNetBackboneConfig",
        "not re-exported from `artifex.generative_models.models.diffusion`",
    ]:
        assert required in docs

    assert payload["diffusion_exports"] == [
        "CLIPTextEncoder",
        "ClassifierPotential",
        "ConsistencyConfig",
        "ConsistencyModel",
        "DDIMModel",
        "DDPMModel",
        "DiTModel",
        "DiffusionModel",
        "LDMModel",
        "ScoreDiffusionModel",
        "consistency_preconditioning",
        "consistency_scalings",
    ]
    assert payload["common_unet_exists"] is False
    assert payload["common_conditioning_exists"] is False
    assert payload["stylegan_exists"] is False


def test_curated_model_pages_match_live_owner_surfaces() -> None:
    """Curated docs.models pages should list only live owner symbols."""
    dit_docs = (REPO_ROOT / "docs/models/dit.md").read_text(encoding="utf-8")
    guidance_docs = (REPO_ROOT / "docs/models/guidance.md").read_text(encoding="utf-8")
    stable_diffusion_docs = (REPO_ROOT / "docs/models/stable_diffusion.md").read_text(
        encoding="utf-8"
    )
    wgan_docs = (REPO_ROOT / "docs/models/wgan.md").read_text(encoding="utf-8")
    payload = run_repo_json(
        "from substrax.testing import report; "
        "import artifex.generative_models.models.diffusion as diffusion; "
        "import artifex.generative_models.models.gan as gan; "
        "report({"
        "'diffusion_exports': sorted(diffusion.__all__), "
        "'gan_exports': sorted(gan.__all__)"
        "})"
    )

    for required in ["artifex.generative_models.models.diffusion.dit", "DiTModel"]:
        assert required in dit_docs

    assert "from artifex.generative_models.core.sampling import ClassifierFreeGuidance" in (
        guidance_docs
    )
    assert "ClassifierPotential" in guidance_docs
    assert "ClassifierPotential" in payload["diffusion_exports"]
    guidance_imports = {
        statement
        for block in python_blocks(REPO_ROOT / "docs/models/guidance.md")
        for statement in imports(block)
    }
    assert (
        "from artifex.generative_models.extensions import PotentialGuidanceExtension"
        in guidance_imports
    )

    for required in [
        "artifex.generative_models.models.diffusion.stable_diffusion",
        "StableDiffusionModel",
        "not re-exported from `artifex.generative_models.models.diffusion`",
    ]:
        assert required in stable_diffusion_docs

    for required in ["WGAN", "WGANGenerator", "WGANDiscriminator", "compute_gradient_penalty"]:
        assert required in wgan_docs
        assert required in payload["gan_exports"]


def test_model_reference_nav_includes_backbones_and_excludes_placeholder_section() -> None:
    """Model Reference nav should publish the live backbones page without a Coming Soon group."""
    mkdocs = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    model_reference_block = mkdocs.split("      - Model Reference:\n", 1)[1].split(
        "      - Notebooks:\n", 1
    )[0]

    assert "models/backbones.md" in model_reference_block
    backbones_docs = (REPO_ROOT / "docs/models/backbones.md").read_text(encoding="utf-8")
    assert "artifex.generative_models.models.backbones.unet" in backbones_docs
    assert "artifex.generative_models.models.backbones.unet_cross_attention" in backbones_docs
