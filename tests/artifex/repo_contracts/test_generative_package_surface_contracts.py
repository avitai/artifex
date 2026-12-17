import re
from pathlib import Path

import pytest
from tests.utils.fresh_interpreter import run_repo_json


REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "package",
    [
        "artifex",
        "artifex.cli",
        "artifex.data",
        "artifex.generative_models",
        "artifex.generative_models.core",
        "artifex.generative_models.models",
    ],
)
def test_a_package_of_subpackages_only_holds_them(package: str) -> None:
    """Such a package loads nothing else: an import names the subpackage it needs."""
    payload = run_repo_json(
        "import importlib, sys; from substrax.testing import report; "
        f"package = importlib.import_module({package!r}); "
        "report({"
        "'names': [name for name in vars(package) if not name.startswith('__')], "
        "'replaces_attribute_access': '__getattr__' in vars(package), "
        f"'loaded': [name for name in sys.modules if name.startswith({package + '.'!r})], "
        "'jax_loaded': 'jax' in sys.modules"
        "})"
    )

    assert payload == {
        "names": [],
        "replaces_attribute_access": False,
        "loaded": [],
        "jax_loaded": False,
    }


def test_core_overview_docs_match_live_core_surface() -> None:
    """The core overview should route readers through live namespaces only."""
    docs = (REPO_ROOT / "docs/core/index.md").read_text(encoding="utf-8")
    payload = run_repo_json(
        "from substrax.testing import report; "
        "from artifex.generative_models.core.sampling import "
        "nuts_sampling, mcmc_sampling, sde_sampling; "
        "from artifex.generative_models.core.layers import "
        "FlashMultiHeadAttention, TransformerEncoder, ResNetBlock; "
        "from artifex.generative_models.core.protocols import "
        "BatchableDatasetProtocol, MetricBase, NoiseScheduleProtocol; "
        "report({"
        "'sampling_module': nuts_sampling.__module__, "
        "'mcmc_module': mcmc_sampling.__module__, "
        "'sde_module': sde_sampling.__module__, "
        "'flash_attention_module': FlashMultiHeadAttention.__module__, "
        "'transformer_module': TransformerEncoder.__module__, "
        "'resnet_module': ResNetBlock.__module__, "
        "'dataset_protocol_module': BatchableDatasetProtocol.__module__, "
        "'metric_protocol_module': MetricBase.__module__, "
        "'noise_schedule_module': NoiseScheduleProtocol.__module__"
        "})"
    )

    required_terms = [
        "from artifex.generative_models.core import configuration, layers",
        "core.sampling",
        "nuts_sampling",
        "mcmc_sampling",
        "sde_sampling",
        "FlashMultiHeadAttention",
        "TransformerEncoder",
        "ResNetBlock",
        "artifex.benchmarks.metrics",
        "BatchableDatasetProtocol",
        "MetricBase",
        "NoiseScheduleProtocol",
    ]
    banned_patterns = [
        r"\bancestral_sample\b",
        r"\blangevin_dynamics\b",
        r"\bhmc_sample\b",
        r"\bBlackJAXSampler\b",
        r"\bode_solver\b",
        r"\bsde_solver\b",
        r"\bartifex\.generative_models\.core\.metrics\b",
        r"\bcore\.evaluation\b",
        r"\bEvaluationPipeline\b",
        r"\bMultiHeadAttention\b",
        r"\bFlashAttention\b",
        r"\bCrossAttention\b",
        r"\bTransformerBlock\b",
        r"\bResNetBlockV2\b",
    ]

    for required in required_terms:
        assert required in docs

    for banned in banned_patterns:
        assert re.search(banned, docs) is None

    assert payload["sampling_module"] == "artifex.generative_models.core.sampling.blackjax_samplers"
    assert payload["mcmc_module"] == "artifex.generative_models.core.sampling.mcmc"
    assert payload["sde_module"] == "artifex.generative_models.core.sampling.sde"
    assert (
        payload["flash_attention_module"] == "artifex.generative_models.core.layers.flash_attention"
    )
    assert payload["transformer_module"] == "artifex.generative_models.core.layers.transformers"
    assert payload["resnet_module"] == "artifex.generative_models.core.layers.resnet"
    assert payload["dataset_protocol_module"] == "calibrax.core.protocols"
    assert payload["metric_protocol_module"] == "artifex.generative_models.core.protocols.metrics"
    assert payload["noise_schedule_module"] == "artifex.generative_models.core.protocols.training"


def test_factory_package_exports_its_names_without_the_builders() -> None:
    """The package imports the names it exports; a builder loads when a model needs it."""
    payload = run_repo_json(
        "import sys; from substrax.testing import report; "
        "import artifex.generative_models.factory as factory; "
        "prefix = 'artifex.generative_models.factory.builders.'; "
        "report({"
        "'all': list(factory.__all__), "
        "'missing': [name for name in factory.__all__ if name not in vars(factory)], "
        "'replaces_attribute_access': '__getattr__' in vars(factory), "
        "'has_registry_symbol': hasattr(factory, 'ModelTypeRegistry'), "
        "'has_builder_symbol': hasattr(factory, 'ModelBuilder'), "
        "'loaded_builders': sorted(name for name in sys.modules if name.startswith(prefix))"
        "})"
    )

    assert payload["all"] == ["ModelFactory", "create_model", "create_model_with_extensions"]
    assert payload["missing"] == []
    assert payload["replaces_attribute_access"] is False
    assert payload["has_registry_symbol"] is False
    assert payload["has_builder_symbol"] is False
    assert payload["loaded_builders"] == []


def test_extensions_package_exports_the_base_classes_only() -> None:
    """The package holds what every field shares; each family is imported from its own package."""
    payload = run_repo_json(
        "import sys; from substrax.testing import report; "
        "import artifex.generative_models.extensions as extensions; "
        "from artifex.generative_models.extensions import base; "
        "report({"
        "'exports': sorted(name for name in vars(extensions) if name in extensions.__all__), "
        "'base_exports': sorted(base.__all__), "
        "'loads_by_name': hasattr(extensions, '__getattr__'), "
        "'subpackages': sorted({name.split('.')[3] for name in sys.modules "
        "if name.startswith('artifex.generative_models.extensions.')})"
        "})"
    )

    assert payload["exports"] == payload["base_exports"]
    assert payload["loads_by_name"] is False
    assert payload["subpackages"] == ["base"]


def test_removed_factory_forwarders_are_not_shipped_or_documented() -> None:
    """Removed duplicate factory surfaces should not reappear in code or docs."""
    assert not (REPO_ROOT / "src/artifex/generative_models/models/factories.py").exists()
    assert not (REPO_ROOT / "src/artifex/generative_models/models/registry.py").exists()
    assert not (
        REPO_ROOT / "src/artifex/generative_models/models/diffusion/future_recommendations.md"
    ).exists()
    assert not (REPO_ROOT / "docs/models/factories.md").exists()
    assert not (REPO_ROOT / "docs/models/registry.md").exists()

    files_to_check = [
        "docs/generative_models/index.md",
        "docs/models/index.md",
        "docs/papers/artifex_arxiv_preprint.md",
        "src/artifex/generative_models/factory/README.md",
    ]
    banned_strings = [
        "artifex.generative_models.factories",
        "artifex.generative_models.models.factories",
        "artifex.generative_models.models.registry",
        "ModelRegistry",
        "register_model(",
    ]

    for relative_path in files_to_check:
        contents = (REPO_ROOT / relative_path).read_text()
        for banned in banned_strings:
            assert banned not in contents
