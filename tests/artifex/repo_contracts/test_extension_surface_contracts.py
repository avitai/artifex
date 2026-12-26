"""Repository contracts for the canonical extension surface."""

from __future__ import annotations

import importlib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_geometric_exports_models_only() -> None:
    """Protein extensions live under the canonical extension package; geometric exports models only."""
    geometric = importlib.import_module("artifex.generative_models.models.geometric")
    assert sorted(geometric.__all__) == [
        "GeometricModel",
        "GraphModel",
        "MeshModel",
        "PointCloudModel",
        "ProteinGraphModel",
        "ProteinPointCloudModel",
        "VoxelModel",
    ]


def test_protein_extension_docs_and_examples_use_typed_bundle_surface() -> None:
    """Contributor-facing extension docs should describe the canonical typed bundle."""
    files_to_check = {
        "docs/configs/extensions.md": [
            "ProteinExtensionsConfig",
            "get_protein_extensions_config",
        ],
        "docs/extensions/index.md": [
            "ProteinExtensionsConfig",
            "create_protein_extensions",
            "get_extensions_registry",
        ],
        "src/artifex/generative_models/extensions/README.md": [
            "ProteinExtensionsConfig",
            "create_protein_extensions",
        ],
        "examples/generative_models/protein/protein_extensions_example.py": [
            "ProteinExtensionsConfig",
            "ProteinExtensionConfig",
            "ProteinMixinConfig",
        ],
        "examples/generative_models/protein/protein_extensions_with_config.py": [
            "ProteinExtensionsConfig",
            "get_protein_extensions_config",
        ],
    }

    for relative_path, required_references in files_to_check.items():
        contents = (REPO_ROOT / relative_path).read_text()
        for required_reference in required_references:
            assert required_reference in contents


def test_extension_docs_describe_current_extension_scope() -> None:
    """The extension docs should describe the real current surface, not a protein-only fiction."""
    docs_index = (REPO_ROOT / "docs/extensions/index.md").read_text()

    required_references = [
        "Protein Extensions",
        "ProteinBackboneConstraint",
        "ProteinDihedralConstraint",
        "ProteinMixinExtension",
        "ExtensionsRegistry",
        "vision",
        "audio_processing",
        "nlp",
        "`artifex.generative_models.extensions` exports the base classes",
    ]

    for required_reference in required_references:
        assert required_reference in docs_index


def test_shared_extensions_readme_and_architecture_describe_registry_backed_scope() -> None:
    """Shared extension docs should admit the shipped non-protein families explicitly."""
    readme_contents = (REPO_ROOT / "src/artifex/generative_models/extensions/README.md").read_text()
    architecture_contents = (REPO_ROOT / "docs/architecture/extensions.md").read_text()
    package_contents = (
        REPO_ROOT / "src/artifex/generative_models/extensions/__init__.py"
    ).read_text()

    required_readme_references = [
        "protein extensions are the reference implementation",
        "vision",
        "audio_processing",
        "nlp",
        "exports the base classes",
        "get_extensions_registry()",
    ]
    required_architecture_references = [
        "protein, vision, NLP, and audio processing",
        "registry-backed",
        "exports the base classes",
    ]
    required_package_references = [
        "exports the classes every extension builds on",
        "imported from their own modules",
    ]

    for required_reference in required_readme_references:
        assert required_reference in readme_contents
    for required_reference in required_architecture_references:
        assert required_reference in architecture_contents
    for required_reference in required_package_references:
        assert required_reference in package_contents
