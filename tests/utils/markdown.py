"""Python code blocks in Markdown pages."""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path

from tests.utils.fresh_interpreter import REPO_ROOT


IMPORTS_A_PACKAGE = re.compile(r"^\s*(?:from \w[\w.]* import|import \w)", re.MULTILINE)


# A fence at any indentation: blocks inside grid cards and list items render too.
PYTHON_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)```python[^\n]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


DOCUMENTATION_PAGES = (
    REPO_ROOT / "README.md",
    *sorted((REPO_ROOT / "docs").rglob("*.md")),
    *sorted((REPO_ROOT / "src").rglob("*.md")),
)


def python_blocks(page: Path) -> list[str]:
    """Return the page's python blocks, each dedented by its fence's indentation."""
    return [
        textwrap.dedent(match.group("body"))
        for match in PYTHON_BLOCK.finditer(page.read_text(encoding="utf-8"))
    ]


def imports(block: str) -> Iterator[str]:
    """Yield each import of a block as a statement that imports one name.

    Args:
        block: The code of one python block.

    Yields:
        One statement per imported name.
    """
    if not IMPORTS_A_PACKAGE.search(block):
        return
    for node in ast.walk(ast.parse(block)):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            yield from (f"from {node.module} import {alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            yield from (f"import {alias.name}" for alias in node.names)
