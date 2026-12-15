"""Every duration CI's shards are balanced by belongs to a test that exists.

pytest-split gives a test that ``.test_durations`` does not name the average duration. A renamed
or moved test therefore loses its recorded time without an error, and its old name stays in the
file. An entry whose file, class or function is gone is that loss, made visible.
"""

from __future__ import annotations

import ast
import json
from functools import cache
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DURATIONS = REPO_ROOT / ".test_durations"


@cache
def _defined_names(path: Path) -> frozenset[str]:
    """Names of the classes and functions a test file defines; empty when there is no file."""
    if not path.is_file():
        return frozenset()
    return frozenset(
        node.name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
    )


def entries_without_a_test(test_ids: list[str], root: Path) -> list[str]:
    """Return the ids whose file, class or function does not exist under ``root``.

    Parameter sets are not checked: they exist only once pytest has collected the file.
    """
    missing = []
    for test_id in test_ids:
        path, *names = test_id.partition("[")[0].split("::")
        if not names or not set(names) <= _defined_names(root / path):
            missing.append(test_id)
    return missing


def test_every_recorded_duration_names_an_existing_test() -> None:
    """Refresh a renamed test with ``--store-durations`` and delete its old entry."""
    test_ids = list(json.loads(DURATIONS.read_text(encoding="utf-8")))

    assert test_ids, "no duration is recorded"
    assert entries_without_a_test(test_ids, REPO_ROOT) == []


def test_a_removed_file_class_or_function_is_reported(tmp_path: Path) -> None:
    """Each way a test can go away is found, and the tests that remain are not reported."""
    (tmp_path / "test_kept.py").write_text(
        "class TestKept:\n    def test_one(self): ...\n\ndef test_two(): ...\n", encoding="utf-8"
    )
    kept = ["test_kept.py::TestKept::test_one", "test_kept.py::test_two[a::b-1]"]
    gone = [
        "test_gone.py::test_two",
        "test_kept.py::TestGone::test_one",
        "test_kept.py::TestKept::test_gone",
    ]

    assert entries_without_a_test([*kept, *gone], tmp_path) == gone
