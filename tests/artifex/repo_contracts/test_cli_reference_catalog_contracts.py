from __future__ import annotations

import importlib
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPO_ROOT / "docs" / "cli"

CURRENT_RUNTIME_PAGES = {
    "__main__.md": {
        "module": "artifex.cli.__main__",
        "source": "src/artifex/cli/__main__.py",
        "required": ["main", "main_callback", "app"],
    },
    "config.md": {
        "module": "artifex.cli.config",
        "source": "src/artifex/cli/config.py",
        "required": ["create", "validate", "show", "diff", "version", "list", "get"],
    },
}

RETIRED_COMMAND_PAGES = {
    "benchmark.md",
    "convert.md",
    "evaluate.md",
    "generate.md",
    "serve.md",
    "train.md",
}

EXPECTED_CLI_PAGES = {
    "index.md",
    "config_commands.md",
    *CURRENT_RUNTIME_PAGES,
    *RETIRED_COMMAND_PAGES,
}


def test_cli_reference_catalog_keeps_only_runtime_pages_and_retired_command_notices() -> None:
    """The CLI docs directory matches the exact set of runtime and retired command pages."""
    actual_pages = {path.name for path in DOCS_ROOT.glob("*.md")}
    assert actual_pages == EXPECTED_CLI_PAGES

    for page_name, expected in CURRENT_RUNTIME_PAGES.items():
        contents = (DOCS_ROOT / page_name).read_text(encoding="utf-8")
        assert "**Status:** `Supported runtime CLI surface`" in contents
        assert expected["module"] in contents
        assert expected["source"] in contents
        for required in expected["required"]:
            assert required in contents

    for page_name in RETIRED_COMMAND_PAGES:
        contents = (DOCS_ROOT / page_name).read_text(encoding="utf-8")
        assert "not currently shipped in the runtime CLI" in contents


def test_cli_reference_modules_are_importable_and_documented_callables_exist() -> None:
    """Retained CLI reference pages should map to importable modules and real callables."""
    entrypoint = importlib.import_module("artifex.cli.__main__")
    config = importlib.import_module("artifex.cli.config")

    assert hasattr(entrypoint, "app")
    assert hasattr(entrypoint, "main")
    assert hasattr(entrypoint, "main_callback")

    for command in ["create", "validate", "show", "diff", "version", "list_cmd", "get"]:
        assert hasattr(config, command)


def test_cli_nav_and_index_drop_dead_internal_module_pages() -> None:
    """MkDocs nav and the CLI index publish the exact retained CLI page set."""
    index_contents = (DOCS_ROOT / "index.md").read_text(encoding="utf-8")
    mkdocs_contents = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")

    cli_reference_block = mkdocs_contents.split("      - CLI Reference:\n", 1)[1].split(
        "      - Config Reference:\n",
        1,
    )[0]
    nav_pages = set(re.findall(r"cli/([A-Za-z0-9_]+\.md)", cli_reference_block))
    assert nav_pages == EXPECTED_CLI_PAGES - {"index.md"}

    for required in [
        "artifex.cli.__main__",
        "artifex.cli.config",
        "The shipped CLI owns configuration management only.",
    ]:
        assert required in index_contents + (DOCS_ROOT / "config.md").read_text(encoding="utf-8")
