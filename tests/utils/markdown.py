"""Python code blocks in Markdown pages."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

from tests.utils.fresh_interpreter import REPO_ROOT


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
