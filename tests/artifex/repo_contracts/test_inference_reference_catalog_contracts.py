from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.utils.fresh_interpreter import run_repo_json


REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPO_ROOT / "docs" / "inference"

RETAINED_RUNTIME_PAGES: dict[str, dict[str, object]] = {
    "production.md": {
        "module": "artifex.generative_models.inference.optimization.production",
        "source": "src/artifex/generative_models/inference/optimization/production.py",
        "required": [
            "ProductionOptimizer",
            "OptimizationTarget",
            "ProductionPipeline",
            "ProductionMonitor",
            "experimental production inference helpers",
        ],
    },
}


def test_inference_reference_pages_are_runtime_backed() -> None:
    """Every inference reference page should correspond to a live runtime owner."""
    actual_pages = {path.name for path in DOCS_ROOT.glob("*.md") if path.name != "index.md"}
    assert actual_pages == set(RETAINED_RUNTIME_PAGES)

    for page_name, expected in RETAINED_RUNTIME_PAGES.items():
        contents = (DOCS_ROOT / page_name).read_text(encoding="utf-8")

        assert "**Status:** `Supported runtime inference surface`" in contents
        assert expected["module"] in contents
        assert expected["source"] in contents

        for required_reference in expected["required"]:
            assert required_reference in contents


def test_inference_index_and_connected_docs_only_publish_live_shared_surface() -> None:
    """Connected docs should not advertise a phantom shared inference framework."""
    index_docs = (DOCS_ROOT / "index.md").read_text(encoding="utf-8")
    generative_models_docs = (REPO_ROOT / "docs/generative_models/index.md").read_text(
        encoding="utf-8"
    )
    deployment_docs = (REPO_ROOT / "docs/user-guide/integrations/deployment.md").read_text(
        encoding="utf-8"
    )
    payload = run_repo_json(
        "from substrax.testing import report; "
        "from pathlib import Path; "
        "import artifex.generative_models.inference as inference; "
        "import artifex.generative_models.inference.optimization as optimization; "
        "report({"
        "'inference_all': sorted(getattr(inference, '__all__', [])), "
        "'optimization_all': sorted(getattr(optimization, '__all__', [])), "
        "'production_exists': Path('src/artifex/generative_models/inference/optimization/production.py').exists()"
        "})"
    )

    combined_docs = index_docs + generative_models_docs + deployment_docs

    for required in [
        "artifex.generative_models.inference.optimization.production",
        "ProductionOptimizer",
        "family-owned generation entrypoints",
        "`artifex.generative_models.inference` exports no public helpers",
        "OrbaxCheckpointStore",
        "application framework",
    ]:
        assert required in combined_docs

    assert payload["inference_all"] == []
    assert payload["optimization_all"] == []
    assert payload["production_exists"] is True


def test_inference_index_nav_and_mkdocs_publish_live_pages_only() -> None:
    """The inference catalog and nav should publish only live runtime pages."""
    index_contents = (DOCS_ROOT / "index.md").read_text(encoding="utf-8")
    mkdocs_contents = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")

    inference_reference_block = mkdocs_contents.split("      - Inference Reference:\n", 1)[1].split(
        "      - Modalities Reference:\n", 1
    )[0]

    assert "**Status:** `Supported runtime inference surface`" in index_contents
    assert "## Current Inference Pages" in index_contents

    assert "inference/index.md" in inference_reference_block
    for page_name in RETAINED_RUNTIME_PAGES:
        assert f"inference/{page_name}" in inference_reference_block


def test_ancestral_sampling_surface_and_docs_are_truthful() -> None:
    """Sampling docs match live core.sampling exports and autoregressive models call tokens API."""
    sampling_doc = (REPO_ROOT / "docs" / "api" / "sampling.md").read_text(encoding="utf-8")
    import_match = re.search(
        r"from artifex\.generative_models\.core\.sampling import \((.*?)\)",
        sampling_doc,
        re.DOTALL,
    )
    assert import_match is not None
    documented_names = sorted(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", import_match.group(1)))
    assert documented_names

    payload = run_repo_json(
        "from substrax.testing import report; "
        "import artifex.generative_models.core.sampling as sampling; "
        "report({'sampling_all': sorted(sampling.__all__)})"
    )
    assert documented_names == payload["sampling_all"]

    # README and architecture docs describe the live core.sampling capabilities.
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    architecture = (REPO_ROOT / "docs" / "core" / "architecture.md").read_text(encoding="utf-8")
    assert "`core.sampling`" in readme
    assert "token decoding" in readme
    assert "token decoding" in architecture
    assert (
        "## Where ancestral sampling lives" in sampling_doc
        or "### Where ancestral sampling lives" in sampling_doc
    )

    # Every autoregressive model and trainer named calls decode_tokens or sample_token.
    for rel_path, expected_callees in (
        ("src/artifex/generative_models/models/autoregressive/base.py", {"decode_tokens"}),
        ("src/artifex/generative_models/models/autoregressive/pixel_cnn.py", {"sample_token"}),
        (
            "src/artifex/generative_models/training/trainers/autoregressive_trainer.py",
            {"decode_tokens", "sample_token"},
        ),
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
        called_names = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert expected_callees <= called_names, (
            f"{rel_path} must call {sorted(expected_callees)}, found {sorted(called_names)}"
        )
