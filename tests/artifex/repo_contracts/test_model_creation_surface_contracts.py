"""Repository contracts for the public model-creation surface."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
CURATED_MODEL_CREATION_FILES = {
    "docs/api/core/base.md",
    "docs/api/core/configuration.md",
    "docs/api/data/loaders.md",
    "docs/api/models/diffusion.md",
    "docs/api/models/flow.md",
    "docs/api/models/gan.md",
    "docs/api/models/vae.md",
    "docs/community/contributing.md",
    "docs/core/architecture.md",
    "docs/core/gan.md",
    "docs/tutorials/basic/diffusion-mnist-demo.md",
    "docs/tutorials/overview.md",
    "docs/tutorials/protein/protein-model-with-modality.md",
    "src/artifex/generative_models/README.md",
    "src/artifex/generative_models/factory/README.md",
    "docs/getting-started/core-concepts.md",
    "docs/generative_models/index.md",
    "docs/papers/artifex_arxiv_preprint.md",
    "docs/user-guide/integrations/deployment.md",
    "docs/user-guide/training/overview.md",
    "docs/user-guide/training/training-guide.md",
    "docs/tutorials/framework/framework-features-demo.md",
    "docs/examples/generative_models/advanced_training_example.md",
    "examples/generative_models/geometric/geometric_models_demo.py",
    "examples/generative_models/framework_features_demo.py",
    "examples/generative_models/advanced_training_example.py",
    "examples/generative_models/protein/protein_model_with_modality.py",
}


def test_curated_model_creation_docs_and_examples_use_family_specific_configs_only() -> None:
    """High-signal public surfaces should not teach the removed generic creation story."""
    banned_tokens = (
        "ModelConfig",
        "model_class=",
    )

    for relative_path in CURATED_MODEL_CREATION_FILES:
        contents = (REPO_ROOT / relative_path).read_text()
        for banned_token in banned_tokens:
            assert banned_token not in contents, f"{relative_path} still contains {banned_token!r}"
