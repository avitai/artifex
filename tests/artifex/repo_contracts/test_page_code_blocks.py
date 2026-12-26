"""The python blocks on the theory pages and the listed guides run, in page order.

A page's blocks build on each other, so each page runs as one program: its blocks joined in
order, in a fresh interpreter. A block that is not meant to run is fenced as ``text``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.utils.fresh_interpreter import REPO_ROOT, run_repo_python
from tests.utils.markdown import python_blocks


DOCS = REPO_ROOT / "docs"
PAGES = (
    *(
        DOCS / "user-guide" / "concepts" / f"{family}-explained.md"
        for family in ("autoregressive", "diffusion", "ebm", "flow", "gan", "vae")
    ),
    DOCS / "api" / "core" / "base.md",
    DOCS / "api" / "models" / "diffusion.md",
    DOCS / "api" / "models" / "ebm.md",
    DOCS / "api" / "models" / "vae.md",
    DOCS / "api" / "sampling.md",
    DOCS / "api" / "training" / "trainer.md",
    DOCS / "community" / "faq.md",
    DOCS / "guides" / "extensions.md",
    DOCS / "guides" / "custom-extensions.md",
    DOCS / "training" / "checkpoint.md",
    DOCS / "training" / "dpo.md",
    DOCS / "training" / "energy_trainer.md",
    DOCS / "training" / "diffusion_trainer.md",
    DOCS / "training" / "factory.md",
    DOCS / "training" / "flow_trainer.md",
    DOCS / "training" / "gan_trainer.md",
    DOCS / "training" / "grpo.md",
    DOCS / "training" / "index.md",
    DOCS / "training" / "logging.md",
    DOCS / "training" / "ppo.md",
    DOCS / "training" / "profiling.md",
    DOCS / "training" / "reinforce.md",
    DOCS / "tutorials" / "energy" / "simple-ebm.md",
    DOCS / "user-guide" / "advanced" / "checkpointing.md",
    DOCS / "user-guide" / "integrations" / "tensorboard.md",
    DOCS / "user-guide" / "integrations" / "wandb.md",
    DOCS / "user-guide" / "models" / "autoregressive-guide.md",
    DOCS / "user-guide" / "models" / "diffusion-editing.md",
    DOCS / "user-guide" / "models" / "diffusion-guide.md",
    DOCS / "user-guide" / "models" / "diffusion-labels.md",
    DOCS / "user-guide" / "models" / "ebm-guide.md",
    DOCS / "user-guide" / "models" / "vae-guide.md",
    DOCS / "user-guide" / "models" / "vae-kl-regularization.md",
    DOCS / "user-guide" / "training" / "logging.md",
    DOCS / "user-guide" / "training" / "overview.md",
    DOCS / "user-guide" / "training" / "profiling.md",
    DOCS / "user-guide" / "training" / "rl-training.md",
    DOCS / "user-guide" / "training" / "training-guide.md",
)

# Searched before writing this (2026-11-24): Sybil 10.2.0, pytest-markdown-docs 0.9.2,
# pytest-codeblocks 0.18.0 and mktestdocs 0.2.5. None runs a page's blocks as one program in a
# fresh interpreter while maintained: Sybil and pytest-codeblocks `exec` each block in-process,
# pytest-markdown-docs re-runs every earlier block per item and needs a `continuation` mark on
# each later fence, and mktestdocs (which joins a page) last released 2025-07 and treats any line
# holding a fence marker as a boundary.


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_python_blocks_run_in_page_order(page: Path, tmp_path: Path) -> None:
    """Every python block on the page runs, after the blocks before it, without error."""
    blocks = python_blocks(page)
    assert blocks, f"{page.name} has no python block"

    result = run_repo_python("\n\n".join(blocks), cwd=tmp_path)

    assert result.returncode == 0, f"{page.name} failed:\n{result.stderr}"
