from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPO_ROOT / "docs" / "training"

RETAINED_RUNTIME_PAGES: dict[str, dict[str, object]] = {
    "checkpoint.md": {
        "modules": ["artifex.generative_models.training.callbacks.checkpoint"],
        "sources": ["src/artifex/generative_models/training/callbacks/checkpoint.py"],
    },
    "diffusion_trainer.md": {
        "modules": ["artifex.generative_models.training.trainers.diffusion_trainer"],
        "sources": ["src/artifex/generative_models/training/trainers/diffusion_trainer.py"],
    },
    "dpo.md": {
        "modules": ["artifex.generative_models.training.rl.dpo"],
        "sources": ["src/artifex/generative_models/training/rl/dpo.py"],
    },
    "energy_trainer.md": {
        "modules": ["artifex.generative_models.training.trainers.energy_trainer"],
        "sources": ["src/artifex/generative_models/training/trainers/energy_trainer.py"],
    },
    "factory.md": {
        "modules": [
            "artifex.generative_models.training.optimizers.factory",
            "artifex.generative_models.training.schedulers.factory",
        ],
        "sources": [
            "src/artifex/generative_models/training/optimizers/factory.py",
            "src/artifex/generative_models/training/schedulers/factory.py",
        ],
    },
    "flow_trainer.md": {
        "modules": ["artifex.generative_models.training.trainers.flow_trainer"],
        "sources": ["src/artifex/generative_models/training/trainers/flow_trainer.py"],
    },
    "gan_trainer.md": {
        "modules": ["artifex.generative_models.training.trainers.gan_trainer"],
        "sources": ["src/artifex/generative_models/training/trainers/gan_trainer.py"],
    },
    "grpo.md": {
        "modules": ["artifex.generative_models.training.rl.grpo"],
        "sources": ["src/artifex/generative_models/training/rl/grpo.py"],
    },
    "logging.md": {
        "modules": [
            "artifex.generative_models.training.callbacks.logging",
            "artifex.generative_models.training.callbacks.tensorboard",
            "artifex.generative_models.training.callbacks.progress",
        ],
        "sources": [
            "src/artifex/generative_models/training/callbacks/logging.py",
            "src/artifex/generative_models/training/callbacks/tensorboard.py",
            "src/artifex/generative_models/training/callbacks/progress.py",
        ],
    },
    "ppo.md": {
        "modules": ["artifex.generative_models.training.rl.ppo"],
        "sources": ["src/artifex/generative_models/training/rl/ppo.py"],
    },
    "profiling.md": {
        "modules": ["artifex.generative_models.training.callbacks.profiling"],
        "sources": ["src/artifex/generative_models/training/callbacks/profiling.py"],
    },
    "reinforce.md": {
        "modules": ["artifex.generative_models.training.rl.reinforce"],
        "sources": ["src/artifex/generative_models/training/rl/reinforce.py"],
    },
    "autoregressive_trainer.md": {
        "modules": ["artifex.generative_models.training.trainers.autoregressive_trainer"],
        "sources": ["src/artifex/generative_models/training/trainers/autoregressive_trainer.py"],
    },
    "utils.md": {
        "modules": ["artifex.generative_models.training.utils"],
        "sources": ["src/artifex/generative_models/training/utils.py"],
    },
    "vae_trainer.md": {
        "modules": ["artifex.generative_models.training.trainers.vae_trainer"],
        "sources": ["src/artifex/generative_models/training/trainers/vae_trainer.py"],
    },
}


def test_training_reference_pages_are_runtime_backed() -> None:
    """Every training reference page should correspond to a live runtime owner."""
    actual_pages = {path.name for path in DOCS_ROOT.glob("*.md") if path.name != "index.md"}
    assert actual_pages == set(RETAINED_RUNTIME_PAGES)

    for page_name, expected in RETAINED_RUNTIME_PAGES.items():
        contents = (DOCS_ROOT / page_name).read_text(encoding="utf-8")
        assert "**Status:** `Supported runtime training surface`" in contents

        for module in expected["modules"]:
            assert module in contents

        for source in expected["sources"]:
            assert source in contents


def test_training_index_and_example_docs_use_live_training_surface() -> None:
    """Connected training docs should teach the retained shared runtime only."""
    index_docs = (DOCS_ROOT / "index.md").read_text(encoding="utf-8")
    factory_docs = (DOCS_ROOT / "factory.md").read_text(encoding="utf-8")

    combined_docs = index_docs + factory_docs

    for required in [
        "substrax.mesh",
        "substrax.spmd",
        "optax.MultiSteps",
        "flax.training.dynamic_scale.DynamicScale",
        "OptimizerConfig",
        "SchedulerConfig",
        "create_optimizer",
        "create_scheduler",
        "`artifex.generative_models.training` keeps the shared owner set narrow",
        "## Current Training Pages",
    ]:
        assert required in combined_docs


def test_training_factory_examples_use_typed_configs() -> None:
    """Factory examples should pass typed config objects, not kwargs-style helpers."""
    docs_to_check = [
        DOCS_ROOT / "index.md",
        DOCS_ROOT / "factory.md",
    ]

    for path in docs_to_check:
        lines = path.read_text(encoding="utf-8").splitlines()

        for index, line in enumerate(lines):
            if "create_optimizer(" in line:
                window = "\n".join(lines[index : index + 12])
                assert "OptimizerConfig(" in window, (
                    f"{path} should pass an OptimizerConfig into create_optimizer(...)"
                )
            if "create_scheduler(" in line:
                window = "\n".join(lines[index : index + 12])
                assert "SchedulerConfig(" in window, (
                    f"{path} should pass a SchedulerConfig into create_scheduler(...)"
                )


def test_training_nav_and_index_publish_live_pages_only() -> None:
    """The training catalog and nav should publish only live runtime pages."""
    index_contents = (DOCS_ROOT / "index.md").read_text(encoding="utf-8")
    mkdocs_contents = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")

    training_reference_block = mkdocs_contents.split("      - Training Reference:\n", 1)[1].split(
        "      - Tutorials:\n", 1
    )[0]

    assert "**Status:** `Supported runtime training reference`" in index_contents
    assert "## Current Training Pages" in index_contents

    assert "training/index.md" in training_reference_block
    for page_name in RETAINED_RUNTIME_PAGES:
        assert f"training/{page_name}" in training_reference_block
