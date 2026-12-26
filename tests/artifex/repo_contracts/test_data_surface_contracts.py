"""Repository contracts for the retained top-level data surface."""

from __future__ import annotations

from pathlib import Path

from tests.utils.fresh_interpreter import run_repo_json


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_data_package_resolves_only_retained_protein_surface() -> None:
    """The top-level data barrel exposes only the protein subpackage."""
    payload = run_repo_json(
        "from substrax.testing import report; "
        "import artifex.data as data; "
        "from artifex.data import protein; "
        "report({"
        "'public_attrs': sorted(n for n in vars(data) if not n.startswith('__')), "
        "'protein_module': protein.__name__, "
        "'protein_dataset_module': protein.ProteinDataset.__module__, "
        "'protein_config_module': protein.ProteinDatasetConfig.__module__"
        "})"
    )

    assert payload["public_attrs"] == ["protein"]
    assert payload["protein_module"] == "artifex.data.protein"
    assert payload["protein_dataset_module"] == "artifex.data.protein.dataset"
    assert payload["protein_config_module"] == "artifex.data.protein.dataset"


def test_data_docs_and_examples_use_current_protein_dataset_contract() -> None:
    """Docs/examples should describe the retained config-based protein data surface."""
    required_references = {
        "docs/data/index.md": [
            "top-level `artifex.data` package is intentionally narrow",
            "artifex.data.protein",
            "ProteinDatasetConfig",
            "get_records",
            "Pipeline.step()",
            "fixed-shape tensor fields",
            "datarax",
        ],
        "docs/data/dataset.md": [
            "artifex.data.protein.dataset",
            "ProteinDatasetConfig",
            "protein_collate_fn",
            "get_records(indices)",
            "Pipeline.step()",
        ],
        "docs/data/protein_dataset.md": [
            "There is no `artifex.data.protein_dataset` module",
            "artifex.data.protein.dataset",
            "ProteinDatasetConfig",
            "get_records(indices)",
            "fixed-shape tensor dictionaries",
        ],
        "docs/getting-started/core-concepts.md": [
            "ProteinDatasetConfig(",
            "ProteinDataset(",
        ],
        "docs/tutorials/protein/protein-point-cloud-example.md": [
            "from artifex.data.protein import ProteinDataset, ProteinDatasetConfig",
            "ProteinDatasetConfig(",
        ],
        "examples/generative_models/protein/protein_point_cloud_example.py": [
            "from artifex.data.protein import (",
            "ProteinDatasetConfig",
        ],
    }

    for relative_path, references in required_references.items():
        contents = (REPO_ROOT / relative_path).read_text()
        for reference in references:
            assert reference in contents
