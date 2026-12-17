"""Contract: the directory trees drawn in the Markdown files name what the repository holds."""

import re
import subprocess
from collections.abc import Iterator
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
_FENCED_BLOCK = re.compile(r"```[a-z]*\n(.*?)```", re.DOTALL)
_TREE_ENTRY = re.compile(r"^((?:│   |    )*)[├└]── ([^\s#]+)")
_INDENT = 4


def _tracked_paths() -> set[str]:
    """Return every tracked file and every directory that holds one."""
    listed = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    files = [Path(line) for line in listed.stdout.splitlines()]
    return {str(path) for file in files for path in (file, *file.parents)}


def _tree_entries(text: str) -> Iterator[tuple[str, str]]:
    """Yield the root and the path below it of each entry drawn in ``text``."""
    for block in _FENCED_BLOCK.findall(text):
        root, parents = "", []
        for line in block.splitlines():
            entry = _TREE_ENTRY.match(line)
            if entry is None:
                root = root or line.split("#")[0].strip().rstrip("/")
                continue
            depth = len(entry.group(1)) // _INDENT
            parents = [*parents[:depth], entry.group(2).rstrip("/")]
            yield root, "/".join(parents)


def test_every_entry_of_a_drawn_tree_exists() -> None:
    """A tree starts at the repository root or at one of its directories."""
    tracked = _tracked_paths()
    pages = sorted(path for path in tracked if path.endswith(".md"))
    entries = [
        (page, root, below)
        for page in pages
        for root, below in _tree_entries((REPO_ROOT / page).read_text(encoding="utf-8"))
    ]

    missing = [
        f"{page}: {root}/{below}"
        for page, root, below in entries
        if below not in tracked
        and not any(f"/{path}".endswith(f"/{root}/{below}") for path in tracked)
    ]

    assert entries
    assert missing == []
