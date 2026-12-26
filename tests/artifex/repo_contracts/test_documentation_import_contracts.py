"""Every import written in the documentation works."""

from __future__ import annotations

from collections.abc import Iterable

import pytest
from tests.utils.fresh_interpreter import REPO_ROOT, run_repo_json
from tests.utils.markdown import DOCUMENTATION_PAGES, imports, python_blocks


def failed_imports(statements: Iterable[str]) -> dict[str, str]:
    """Run import statements in one fresh interpreter.

    A statement that needs a package the environment does not have is not judged.

    Args:
        statements: The statements to run.

    Returns:
        The error of each statement that does not import.
    """
    return run_repo_json(
        "import importlib.util\n"
        "from substrax.testing import report\n"
        "failed = {}\n"
        f"for statement in {sorted(set(statements))!r}:\n"
        "    try:\n"
        "        exec(statement, {})\n"
        "    except ImportError as error:\n"
        "        package = (error.name or 'artifex').split('.')[0]\n"
        "        if importlib.util.find_spec(package) is not None:\n"
        "            failed[statement] = str(error)\n"
        "report(failed)\n"
    )


def test_imports_are_found_at_any_depth() -> None:
    """Imports in functions and over several lines count, and relative ones do not."""
    block = (
        "import jax.numpy as jnp\n"
        "from . import sibling\n"
        "from artifex.a import (\n    first,  # a comment (with brackets)\n    second,\n)\n"
        "def build():\n    import artifex.b\n"
    )

    assert sorted(imports(block)) == [
        "from artifex.a import first",
        "from artifex.a import second",
        "import artifex.b",
        "import jax.numpy",
    ]


def test_a_block_with_imports_must_be_valid_python() -> None:
    """A block whose imports cannot be read fails, so the check never skips one."""
    with pytest.raises(SyntaxError):
        list(imports("from artifex import models\ndef sample(x) -> Array\n"))


def test_failed_imports_reports_a_missing_name_and_a_missing_module() -> None:
    """The check reports both ways an import fails, and no other import."""
    works = "from artifex.generative_models.core.configuration import VAEConfig"
    missing_name = "from artifex.generative_models.core.configuration import MissingConfig"
    missing_module = "import artifex.missing_module"
    not_installed = "import a_package_nobody_has.module"

    assert set(failed_imports([works, missing_name, missing_module, not_installed])) == {
        missing_name,
        missing_module,
    }


def test_documented_imports_work() -> None:
    """Every name the documentation imports is where the page says it is."""
    places: dict[str, set[str]] = {}
    wrong: list[str] = []
    for page in DOCUMENTATION_PAGES:
        for number, block in enumerate(python_blocks(page), start=1):
            place = f"{page.relative_to(REPO_ROOT).as_posix()} block {number}"
            try:
                for statement in imports(block):
                    places.setdefault(statement, set()).add(place)
            except SyntaxError as error:
                wrong.append(f"{place}: {error}")
    assert places, "the documentation has no imports"

    for statement in failed_imports(places):
        wrong += (f"{place}: {statement}" for place in sorted(places[statement]))

    assert not wrong, "\n".join(wrong)


def test_example_script_imports_work() -> None:
    """Every import in every Python script under examples/ resolves against live packages."""
    example_scripts = sorted((REPO_ROOT / "examples").rglob("*.py"))
    assert example_scripts, "expected Python example scripts under examples/"

    places: dict[str, set[str]] = {}
    wrong: list[str] = []
    for script in example_scripts:
        place = script.relative_to(REPO_ROOT).as_posix()
        try:
            for statement in imports(script.read_text(encoding="utf-8")):
                places.setdefault(statement, set()).add(place)
        except SyntaxError as error:
            wrong.append(f"{place}: {error}")
    assert places, "example scripts have no imports"

    for statement in failed_imports(places):
        wrong += (f"{place}: {statement}" for place in sorted(places[statement]))

    assert not wrong, "\n".join(wrong)
