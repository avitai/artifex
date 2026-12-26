from __future__ import annotations

from pathlib import Path

from tests.utils.fresh_interpreter import run_repo_json


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_core_base_api_docs_use_live_shared_interface_contract() -> None:
    """Shared API docs should render live base classes via mkdocstrings."""
    docs = (REPO_ROOT / "docs/api/core/base.md").read_text(encoding="utf-8")

    required_terms = [
        "::: artifex.generative_models.core.base.GenerativeModule",
        "::: artifex.generative_models.core.base.GenerativeModel",
        "model.train()",
        "model.eval()",
        "call-time `rngs`",
        "single-objective",
        "multi-objective",
        "generator_objective",
        "discriminator_objective",
    ]
    for required in required_terms:
        assert required in docs


def test_diffusion_api_docs_match_live_exports_and_signatures() -> None:
    """Diffusion API docs should render live exports via mkdocstrings."""
    docs = (REPO_ROOT / "docs/api/models/diffusion.md").read_text(encoding="utf-8")
    payload = run_repo_json(
        "from substrax.testing import report; import artifex.generative_models.models.diffusion as m; "
        "report({'exports': sorted(m.__all__)})"
    )

    for expected in [
        "DiffusionModel",
        "DDPMModel",
        "ScoreDiffusionModel",
        "LDMModel",
        "DiTModel",
        "ClassifierPotential",
    ]:
        assert expected in payload["exports"]
        assert f"::: artifex.generative_models.models.diffusion.{expected}" in docs

    required_terms = [
        "from artifex.generative_models.extensions import PotentialGuidanceExtension",
        "from artifex.generative_models.core.sampling import ClassifierFreeGuidance",
        "model.train()",
        "model.eval()",
    ]
    for required in required_terms:
        assert required in docs


def test_vae_api_docs_match_live_constructor_and_method_signatures() -> None:
    """VAE API docs should render live VAE exports via mkdocstrings."""
    docs = (REPO_ROOT / "docs/api/models/vae.md").read_text(encoding="utf-8")
    payload = run_repo_json(
        "from substrax.testing import report; import artifex.generative_models.models.vae as m; "
        "report({'exports': sorted(m.__all__)})"
    )

    for expected in ["VAE", "BetaVAE", "ConditionalVAE", "VQVAE"]:
        assert expected in payload["exports"]
        assert f"::: artifex.generative_models.models.vae.{expected}" in docs

    assert "call-time `rngs: nnx.Rngs`" in docs


def test_sampling_and_energy_api_docs_use_live_top_level_surfaces() -> None:
    """Sampling and energy API docs should render live top-level exports via mkdocstrings."""
    sampling_docs = (REPO_ROOT / "docs/api/sampling.md").read_text(encoding="utf-8")
    ebm_docs = (REPO_ROOT / "docs/api/models/ebm.md").read_text(encoding="utf-8")
    payload = run_repo_json(
        "from substrax.testing import report; import artifex.generative_models.core.sampling as sampling; "
        "from artifex.generative_models.models.energy import EnergyBasedModel; "
        "report({'sampling_exports': sorted(sampling.__all__), 'energy_module': EnergyBasedModel.__module__})"
    )

    assert payload["energy_module"] == "artifex.generative_models.models.energy.base"

    for expected in [
        "ClassifierFreeGuidance",
        "DiffusionSampler",
        "hmc_sampling",
        "mala_sampling",
        "nuts_sampling",
        "mcmc_sampling",
        "sde_sampling",
    ]:
        assert expected in payload["sampling_exports"]
        assert f"::: artifex.generative_models.core.sampling.{expected}" in sampling_docs

    assert "::: artifex.generative_models.models.energy.EnergyBasedModel" in ebm_docs
    assert "from artifex.generative_models.models.energy import EnergyBasedModel" in ebm_docs
