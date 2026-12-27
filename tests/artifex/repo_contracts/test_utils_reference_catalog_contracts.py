from __future__ import annotations

from pathlib import Path

from tests.utils.fresh_interpreter import run_repo_json


REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPO_ROOT / "docs" / "utils"

RETAINED_RUNTIME_PAGES: dict[str, dict[str, object]] = {
    "dependency_analyzer.md": {
        "module": "artifex.generative_models.utils.code_analysis.dependency_analyzer",
        "source": "src/artifex/generative_models/utils/code_analysis/dependency_analyzer.py",
        "required": ["DependencyAnalyzer", "detect_circular_dependencies"],
    },
    "device.md": {
        "module": "artifex.generative_models.utils.jax.device",
        "source": "src/artifex/generative_models/utils/jax/device.py",
        "required": ["get_recommended_batch_size", "substrax.devices"],
    },
    "metrics.md": {
        "module": "artifex.generative_models.utils.logging.metrics",
        "source": "src/artifex/generative_models/utils/logging/metrics.py",
        "required": ["MetricsLogger", "log_distribution_metrics"],
    },
    "protein.md": {
        "module": "artifex.visualization.protein_viz",
        "source": "src/artifex/visualization/protein_viz.py",
        "required": [
            "ProteinVisualizer",
            "thin compatibility alias",
            "artifex.generative_models.utils.visualization.protein",
        ],
    },
}


def test_utils_reference_pages_are_runtime_backed() -> None:
    """Every utils reference page should correspond to a live runtime owner."""
    actual_pages = {path.name for path in DOCS_ROOT.glob("*.md") if path.name != "index.md"}
    assert actual_pages == set(RETAINED_RUNTIME_PAGES)

    for page_name, expected in RETAINED_RUNTIME_PAGES.items():
        contents = (DOCS_ROOT / page_name).read_text()

        assert "**Status:** `Supported runtime utility`" in contents
        assert expected["module"] in contents
        assert expected["source"] in contents

        for required_reference in expected["required"]:
            assert required_reference in contents


def test_utils_reference_pages_match_live_imports() -> None:
    """Retained utility reference pages should only point at importable modules."""
    payload = run_repo_json(
        "import importlib; from substrax.testing import report; "
        "modules = ["
        "'artifex.generative_models.utils.code_analysis.dependency_analyzer',"
        "'artifex.generative_models.utils.jax.device',"
        "'artifex.generative_models.utils.logging.metrics',"
        "'artifex.visualization.protein_viz',"
        "'artifex.generative_models.utils.visualization.protein'"
        "]; "
        "loaded = {name: importlib.import_module(name).__name__ for name in modules}; "
        "protein_owner = importlib.import_module('artifex.visualization.protein_viz').ProteinVisualizer; "
        "protein_alias = importlib.import_module('artifex.generative_models.utils.visualization.protein').ProteinVisualizer; "
        "report({'loaded': loaded, 'alias_matches_owner': protein_alias is protein_owner})"
    )

    assert payload["alias_matches_owner"] is True
    loaded = payload["loaded"]
    for expected in RETAINED_RUNTIME_PAGES.values():
        module = expected["module"]
        assert loaded[module] == module


def test_utils_index_and_nav_publish_live_pages_only() -> None:
    """The utilities catalog and nav should publish only live runtime utility pages."""
    index_contents = (DOCS_ROOT / "index.md").read_text()
    mkdocs_contents = (REPO_ROOT / "mkdocs.yml").read_text()

    assert "Current Utility Pages" in index_contents

    for page_name in RETAINED_RUNTIME_PAGES:
        assert page_name in index_contents
        assert f"utils/{page_name}" in mkdocs_contents
