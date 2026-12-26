from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_factory_docs_only_advertise_concrete_gan_configs() -> None:
    """Factory docs describe concrete GAN configs rather than abstract base GANConfig."""
    readme = (REPO_ROOT / "src/artifex/generative_models/factory/README.md").read_text()
    docs = (REPO_ROOT / "docs/factory/index.md").read_text()

    required_references = [
        "Base `GANConfig` remains an abstract shared config parent",
        "Base `GANConfig` is not factory-ready and is rejected by `create_model(...)`.",
        "ConditionalGANConfig",
        "CycleGANConfig",
    ]

    for required_reference in required_references:
        assert required_reference in (readme + docs)


def test_cli_docs_only_publish_config_top_level_command() -> None:
    """CLI docs align with the config-only runtime catalog."""
    cli_index = (REPO_ROOT / "docs/cli/index.md").read_text()
    removed_command_pages = [
        REPO_ROOT / "docs/cli/train.md",
        REPO_ROOT / "docs/cli/generate.md",
        REPO_ROOT / "docs/cli/evaluate.md",
        REPO_ROOT / "docs/cli/serve.md",
        REPO_ROOT / "docs/cli/benchmark.md",
        REPO_ROOT / "docs/cli/convert.md",
    ]

    assert "artifex config validate" in cli_index
    assert "Configuration management commands" in cli_index

    for page in removed_command_pages:
        contents = page.read_text()
        assert "not currently shipped in the runtime CLI" in contents


def test_production_docs_stay_on_experimental_jit_and_monitoring_surface() -> None:
    """Production inference docs describe the experimental helper surface accurately."""
    docs = (REPO_ROOT / "docs/inference/production.md").read_text()

    required_references = [
        "experimental production inference helpers",
        "`jit_compilation`",
        "`memory_usage_gb` and `cache_hit_rate` are unavailable",
    ]

    for required_reference in required_references:
        assert required_reference in docs


def test_utils_docs_publish_no_top_level_helper_surface() -> None:
    """Top-level utils docs point readers to owning packages and substrax.artifacts."""
    docs = (REPO_ROOT / "docs/utils/index.md").read_text()

    required_references = [
        "Most other helpers now live with their owning package",
        "substrax.artifacts",
    ]

    for required_reference in required_references:
        assert required_reference in docs


def test_visualization_docs_only_publish_protein_specific_surface() -> None:
    """Visualization docs document the retained protein visualization owner."""
    index = (REPO_ROOT / "docs/visualization/index.md").read_text()
    protein_doc = (REPO_ROOT / "docs/visualization/protein_viz.md").read_text()
    utils_doc = (REPO_ROOT / "docs/utils/protein.md").read_text()
    readme = (REPO_ROOT / "src/artifex/visualization/README.md").read_text()

    required_references = [
        "artifex.visualization.protein_viz",
        "ProteinVisualizer",
        "protein visualization owner",
        "thin compatibility alias",
    ]

    combined_docs = index + protein_doc + utils_doc + readme

    for required_reference in required_references:
        assert required_reference in combined_docs
