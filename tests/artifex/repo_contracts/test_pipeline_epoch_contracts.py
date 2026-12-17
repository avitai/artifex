"""Every documented loop over epochs starts a new pass of its datarax ``Pipeline``.

A pipeline whose pass is over serves nothing until ``reset()`` starts the next one, so a loop
over epochs that leaves the call out trains for one epoch and reports the rest as empty.
"""

from __future__ import annotations

import ast

from tests.utils.fresh_interpreter import REPO_ROOT
from tests.utils.markdown import DOCUMENTATION_PAGES, python_blocks


EXAMPLES = sorted((REPO_ROOT / "examples").rglob("*.py"))


def parsed(sources: list[str]) -> ast.Module:
    """Return one module holding the sources that are valid Python, in order."""
    body: list[ast.stmt] = []
    for source in sources:
        try:
            body.extend(ast.parse(source).body)
        except SyntaxError:
            continue
    return ast.Module(body=body, type_ignores=[])


def called(node: ast.AST, name: str) -> bool:
    """Return whether ``node`` is a call of the plain name ``name``."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def pipelines_passed_over_once(module: ast.Module) -> set[str]:
    """Return the pipelines that a loop inside another loop reads without a ``reset()``."""
    pipelines = {
        target.id
        for node in ast.walk(module)
        if isinstance(node, ast.Assign) and called(node.value, "Pipeline")
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    missing = set()
    for outer in (node for node in ast.walk(module) if isinstance(node, ast.For)):
        inner = [node for statement in outer.body for node in ast.walk(statement)]
        read = {
            name.id
            for node in inner
            if isinstance(node, ast.For) or called(node, "tqdm")
            for name in ast.walk(node.iter if isinstance(node, ast.For) else node)
            if isinstance(name, ast.Name) and name.id in pipelines
        }
        restarted = {
            node.value.id
            for node in inner
            if isinstance(node, ast.Attribute)
            and node.attr == "reset"
            and isinstance(node.value, ast.Name)
        }
        rebuilt = {
            node.id
            for node in inner
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        missing |= read - restarted - rebuilt
    return missing


def test_a_loop_without_a_reset_is_found() -> None:
    """The check reports the loop that leaves the call out, and only that one."""
    once = "data = Pipeline()\nfor epoch in range(2):\n    for batch in tqdm(data):\n        step()"
    every = once.replace("    for", "    data.reset()\n    for", 1)

    assert pipelines_passed_over_once(parsed([once])) == {"data"}
    assert pipelines_passed_over_once(parsed([every])) == set()


def test_loops_over_epochs_start_a_new_pass() -> None:
    """No page and no example trains on the first pass of a pipeline only."""
    sources = {path: [path.read_text(encoding="utf-8")] for path in EXAMPLES}
    sources |= {page: python_blocks(page) for page in DOCUMENTATION_PAGES}

    missing = {
        str(path.relative_to(REPO_ROOT)): sorted(names)
        for path, texts in sources.items()
        if (names := pipelines_passed_over_once(parsed(texts)))
    }

    assert missing == {}
