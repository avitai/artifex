"""Every file the pydoclint baseline lists exists.

pydoclint rewrites its baseline from the files it scans and keeps the entries of every other file,
so the findings of a deleted or moved file stay in the baseline without an error.
"""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE = REPO_ROOT / "quality" / "pydoclint_baseline.txt"


def baselined_files(baseline: str) -> list[str]:
    """Return the files a baseline lists: the unindented lines that are not separators."""
    return [line for line in baseline.splitlines() if line and not line.startswith((" ", "-"))]


def test_every_baselined_file_exists() -> None:
    """Delete the block of a file that is gone."""
    files = baselined_files(BASELINE.read_text(encoding="utf-8"))

    assert files, "no file is recorded"
    assert [file for file in files if not (REPO_ROOT / file).is_file()] == []


def test_the_files_are_read_from_a_baseline() -> None:
    """Findings are indented under their file, and a line of dashes ends each block."""
    separator = "-" * 20
    baseline = f"src/a.py\n    DOC501: one\n{separator}\nsrc/b.py\n    DOC503: two\n{separator}\n"

    assert baselined_files(baseline) == ["src/a.py", "src/b.py"]
