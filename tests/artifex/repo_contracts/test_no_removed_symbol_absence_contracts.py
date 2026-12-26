"""Repository contract banning removed-symbol absence assertions in tests."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]

# Only the standard ``__slots__`` per-instance ``__dict__`` check stays on ``not hasattr``.
_ALLOWED_BEHAVIOURAL_HASATTR_ABSENCE: frozenset[tuple[str, str]] = frozenset(
    {
        ("tests/artifex/generative_models/training/test_callbacks_base.py", "__dict__"),
    }
)


def _find_disallowed_hasattr_absence(source: str, rel_path: str) -> list[tuple[int, str]]:
    """Return ``(lineno, attr_name)`` for every ``assert not hasattr(...)`` outside the allowlist."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        for sub in ast.walk(node.test):
            if (
                isinstance(sub, ast.UnaryOp)
                and isinstance(sub.op, ast.Not)
                and isinstance(sub.operand, ast.Call)
                and isinstance(sub.operand.func, ast.Name)
                and sub.operand.func.id == "hasattr"
                and len(sub.operand.args) >= 2
            ):
                attr_arg = sub.operand.args[1]
                attr_name = (
                    attr_arg.value
                    if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)
                    else "<dynamic>"
                )
                if (rel_path, attr_name) not in _ALLOWED_BEHAVIOURAL_HASATTR_ABSENCE:
                    hits.append((node.lineno, attr_name))
    return hits


def _is_pytest_raises_module_not_found(expr: ast.AST) -> bool:
    """Return True when ``expr`` is ``pytest.raises(ModuleNotFoundError, ...)``."""
    if not isinstance(expr, ast.Call):
        return False
    func = expr.func
    is_raises = (
        isinstance(func, ast.Attribute)
        and func.attr == "raises"
        and isinstance(func.value, ast.Name)
        and func.value.id == "pytest"
    ) or (isinstance(func, ast.Name) and func.id == "raises")
    if not is_raises:
        return False
    for arg in expr.args:
        if isinstance(arg, ast.Name) and arg.id == "ModuleNotFoundError":
            return True
        if isinstance(arg, ast.Tuple) and any(
            isinstance(elt, ast.Name) and elt.id == "ModuleNotFoundError" for elt in arg.elts
        ):
            return True
    return False


def _extract_artifex_import_target(stmt: ast.AST) -> str | None:
    """Return the imported module target if ``stmt`` imports an ``artifex`` or dynamic module."""
    for node in ast.walk(stmt):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "artifex" or alias.name.startswith("artifex."):
                    return alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "artifex" or node.module.startswith("artifex.")):
                return node.module
        elif isinstance(node, ast.Call):
            is_import_call = (isinstance(node.func, ast.Name) and node.func.id == "__import__") or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "importlib"
            )
            if is_import_call and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value == "artifex" or arg0.value.startswith("artifex."):
                        return arg0.value
                elif isinstance(arg0, ast.JoinedStr):
                    prefix = "".join(
                        v.value
                        for v in arg0.values
                        if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    )
                    if prefix.startswith("artifex."):
                        return f"{prefix}<dynamic>"
                else:
                    return "<dynamic>"
    return None


def _find_removed_module_import_assertions(source: str, rel_path: str) -> list[tuple[int, str]]:
    """Return ``(lineno, target)`` for ``pytest.raises(ModuleNotFoundError)`` around artifex imports."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        if not any(_is_pytest_raises_module_not_found(item.context_expr) for item in node.items):
            continue
        for body_stmt in node.body:
            target = _extract_artifex_import_target(body_stmt)
            if target is not None:
                hits.append((node.lineno, target))
    return hits


def test_no_removed_symbol_absence_assertions() -> None:
    """No test asserts removed-symbol absence via ``not hasattr`` or ``ModuleNotFoundError``."""
    # Positive controls for ``assert not hasattr(...)`` (literal and dynamic).
    assert _find_disallowed_hasattr_absence(
        'def f(obj):\n    assert not hasattr(obj, "rngs")\n', "synthetic.py"
    ) == [(2, "rngs")]
    assert _find_disallowed_hasattr_absence(
        "def f(mod, name):\n    assert not hasattr(mod, name)\n", "synthetic.py"
    ) == [(2, "<dynamic>")]

    # Positive controls for ``pytest.raises(ModuleNotFoundError)`` around artifex imports.
    assert _find_removed_module_import_assertions(
        'def f():\n    with pytest.raises(ModuleNotFoundError):\n        importlib.import_module("artifex.removed")\n',
        "synthetic.py",
    ) == [(2, "artifex.removed")]
    assert _find_removed_module_import_assertions(
        'def f(m):\n    with pytest.raises(ModuleNotFoundError):\n        __import__(f"artifex.core.{m}")\n',
        "synthetic.py",
    ) == [(2, "artifex.core.<dynamic>")]
    assert _find_removed_module_import_assertions(
        "def f():\n    with pytest.raises(ModuleNotFoundError):\n        import artifex.removed\n",
        "synthetic.py",
    ) == [(2, "artifex.removed")]

    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        rel_path = path.relative_to(REPO_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        for lineno, attr_name in _find_disallowed_hasattr_absence(source, rel_path):
            offenders.append(f"{rel_path}:{lineno}: assert not hasattr(..., {attr_name!r})")
        for lineno, target in _find_removed_module_import_assertions(source, rel_path):
            offenders.append(f"{rel_path}:{lineno}: pytest.raises(ModuleNotFoundError) on {target}")
    assert offenders == []
