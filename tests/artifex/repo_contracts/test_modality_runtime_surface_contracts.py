"""Repository contracts for the retained modality and extension runtime surfaces."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_factory_docs_only_advertise_factory_ready_modalities() -> None:
    """The factory docs advertise retained registry-backed modalities."""
    contents = (REPO_ROOT / "docs/factory/index.md").read_text()

    required_references = [
        'modality="image"',
        'modality="protein"',
    ]
    for required_reference in required_references:
        assert required_reference in contents


def test_modality_index_registry_section_matches_retained_registry() -> None:
    """The modality index documents the retained registry list."""
    contents = (REPO_ROOT / "docs/modalities/index.md").read_text()
    assert "['image', 'protein']" in contents


def test_image_helper_docs_stay_on_retained_metric_and_augmentation_surface() -> None:
    """Image helper docs stay on the lightweight modality-local surface."""
    guide_contents = (REPO_ROOT / "docs/user-guide/modalities/image.md").read_text()
    required_guide_references = [
        "AugmentationProcessor",
        "compute_image_metrics",
        "artifex.benchmarks.metrics.image",
        "horizontal flip",
        "brightness jitter",
    ]
    for required_reference in required_guide_references:
        assert required_reference in guide_contents


def test_multi_modal_helper_docs_stay_off_shared_registry_story() -> None:
    """Multi-modal docs teach the helper package as non-registry experimental scope."""
    guide_contents = (REPO_ROOT / "docs/user-guide/modalities/multimodal.md").read_text()
    package_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/multi_modal/__init__.py"
    ).read_text()

    required_guide_references = [
        "image, text, and audio",
        "not part of the shared modality registry",
        "get_modality(...)",
    ]
    for required_reference in required_guide_references:
        assert required_reference in guide_contents

    assert "experimental helper" in package_contents
    assert "not registry-backed" in package_contents


def test_tabular_helper_surface_stays_on_typed_config_and_narrow_metric_story() -> None:
    """Tabular package text stays on the retained typed-config and narrow metric surface."""
    package_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/tabular/__init__.py"
    ).read_text()
    evaluation_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/tabular/evaluation.py"
    ).read_text()

    required_package_references = [
        "TabularModalityConfig",
        "numerical KS",
        "privacy metrics",
    ]
    for required_reference in required_package_references:
        assert required_reference in package_contents

    assert "Calibrax" in evaluation_contents
    assert "kolmogorov_smirnov_distance" in evaluation_contents


def test_text_helper_surface_stays_on_processing_and_real_exports() -> None:
    """Text docs stay on the retained helper surface and real exports."""
    guide_contents = (REPO_ROOT / "docs/user-guide/modalities/text.md").read_text()
    package_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/text/__init__.py"
    ).read_text()

    required_guide_references = [
        "not a standalone text generator",
        "`TextEvaluationSuite`",
        "`TextProcessor`",
        "`TokenizationProcessor`",
    ]
    required_package_references = [
        "default-config",
        "Standalone text generation",
        "TextGenerationProtocol",
        "`TextRepresentation` is an enum",
    ]

    for required_reference in required_guide_references:
        assert required_reference in guide_contents
    for required_reference in required_package_references:
        assert required_reference in package_contents


def test_timeseries_helper_surface_stays_on_typed_names() -> None:
    """Timeseries package text stays on the retained typed helper surface."""
    package_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/timeseries/__init__.py"
    ).read_text()
    base_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/timeseries/base.py"
    ).read_text()

    required_package_references = [
        "TimeseriesModalityConfig",
        "aliases are not part of the supported surface",
        "TimeseriesEvaluationSuite",
        "compute_timeseries_metrics",
    ]
    required_base_references = [
        "TimeseriesModalityConfig",
        "seq_length=",
        "TimeSeries*",
    ]

    for required_reference in required_package_references:
        assert required_reference in package_contents
    for required_reference in required_base_references:
        assert required_reference in base_contents


def test_protein_modality_docs_teach_generic_factory_boundary() -> None:
    """Protein modality docs describe the retained generic-model boundary truthfully."""
    shared_contents = (REPO_ROOT / "src/artifex/generative_models/modalities/README.md").read_text()
    package_contents = (
        REPO_ROOT / "src/artifex/generative_models/modalities/protein/__init__.py"
    ).read_text()
    example_contents = (
        REPO_ROOT / "docs/tutorials/protein/protein-model-with-modality.md"
    ).read_text()
    example_source = (
        REPO_ROOT / "examples/generative_models/protein/protein_model_with_modality.py"
    ).read_text()

    assert "generic model family selected by the typed config" in shared_contents
    assert "does not swap in `ProteinPointCloudModel` or `ProteinGraphModel`" in shared_contents
    assert "generic model family selected by the typed config" in package_contents
    assert "typed protein extension bundle" in example_contents
    assert "typed protein extension bundle" in example_source


def test_protein_geometric_examples_use_extension_bundle_contract() -> None:
    """Protein geometric examples use ProteinExtensionsConfig."""
    example_paths = [
        "examples/generative_models/protein/protein_point_cloud_example.py",
        "examples/generative_models/protein/protein_point_cloud_example.ipynb",
        "docs/tutorials/protein/protein-point-cloud-example.md",
    ]
    required_references = [
        "ProteinExtensionsConfig",
        "ProteinExtensionConfig",
        "ProteinDihedralConfig",
        "extensions=",
    ]

    for relative_path in example_paths:
        contents = (REPO_ROOT / relative_path).read_text()
        for required_reference in required_references:
            assert required_reference in contents, (
                f"{relative_path} is missing {required_reference!r}"
            )
