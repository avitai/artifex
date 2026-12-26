"""Every artifex config built in the documentation names the settings its class has."""

from __future__ import annotations

import ast
import dataclasses
import re
from collections.abc import Iterator

import pytest
from tests.utils.config_examples import config_classes
from tests.utils.fresh_interpreter import REPO_ROOT
from tests.utils.markdown import DOCUMENTATION_PAGES, python_blocks

from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument


CONFIG_CLASSES: dict[str, type[ConfigDocument]] = {
    config_class.__name__: config_class for config_class in config_classes()
}
BUILDS_A_CONFIG = re.compile(rf"\b(?:{'|'.join(CONFIG_CLASSES)})\(")


def wrong_constructions(block: str) -> Iterator[str]:
    """Yield what is wrong with each config a block builds.

    Args:
        block: The code of one python block.

    Yields:
        One message per config that omits a required setting or names an unknown one.
    """
    if not BUILDS_A_CONFIG.search(block):
        return
    tree = ast.parse(block)
    defined_here = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in CONFIG_CLASSES or node.func.id in defined_here:
            continue
        fields = [f for f in dataclasses.fields(CONFIG_CLASSES[node.func.id]) if f.init]
        given = {keyword.arg for keyword in node.keywords}
        required = {
            field.name
            for field in fields
            if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
        }
        omitted = set() if None in given else required - given
        unknown = given - {field.name for field in fields} - {None}
        if omitted or unknown or node.args:
            yield (
                f"{node.func.id}: omits {sorted(omitted)}, has no {sorted(unknown)}, "
                f"{len(node.args)} positional"
            )


def test_an_omitted_and_an_unknown_setting_are_reported() -> None:
    """The check reports both, and accepts a call that passes a mapping on."""
    block = (
        'good = OptimizerConfig(name="a", optimizer_type="adam", learning_rate=0.1)\n'
        "mapped = OptimizerConfig(**settings)\n"
        'bad = OptimizerConfig(name="a", optimizer_type="adam", rate=0.1)\n'
    )

    assert list(wrong_constructions(block)) == [
        "OptimizerConfig: omits ['learning_rate'], has no ['rate'], 0 positional"
    ]


def test_a_block_that_builds_a_config_must_be_valid_python() -> None:
    """A block that cannot be read fails, so the check never skips one."""
    with pytest.raises(SyntaxError):
        list(wrong_constructions("OptimizerConfig(...)\ndef step(x) -> Array\n"))


def test_documented_configs_name_the_settings_of_their_class() -> None:
    """A reader can build every config the documentation builds."""
    wrong: list[str] = []
    for page in DOCUMENTATION_PAGES:
        for number, block in enumerate(python_blocks(page), start=1):
            place = f"{page.relative_to(REPO_ROOT).as_posix()} block {number}"
            try:
                wrong += (f"{place}: {message}" for message in wrong_constructions(block))
            except SyntaxError as error:
                wrong.append(f"{place}: {error}")

    assert not wrong, "\n".join(wrong)


def test_example_scripts_name_the_settings_of_their_config_classes() -> None:
    """Every ConfigDocument call in examples/**/*.py uses real dataclass fields."""
    example_scripts = sorted((REPO_ROOT / "examples").rglob("*.py"))
    assert example_scripts, "expected Python example scripts under examples/"

    wrong: list[str] = []
    for script in example_scripts:
        place = script.relative_to(REPO_ROOT).as_posix()
        try:
            wrong += (
                f"{place}: {message}"
                for message in wrong_constructions(script.read_text(encoding="utf-8"))
            )
        except SyntaxError as error:
            wrong.append(f"{place}: {error}")

    assert not wrong, "\n".join(wrong)
