"""Repository contracts enforcing that published docs describe only importable surfaces."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
from collections.abc import Iterable
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPO_ROOT / "docs"

PLACEHOLDER_PATTERN = re.compile(r"\b(?:coming soon|not shipped)\b", re.IGNORECASE)
# Match dotted Python module/attribute paths starting with `artifex.` that are not
# preceded by a word or dot (which excludes TOML keys like `tool.artifex.*` and hostnames).
ARTIFEX_PATH_PATTERN = re.compile(r"(?<![A-Za-z0-9_./-])artifex(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
FROM_IMPORT_START_PATTERN = re.compile(
    r"^[ \t]*from[ \t]+(artifex(?:\.[A-Za-z_][A-Za-z0-9_]*)*)[ \t]+import[ \t]+(.*)$"
)
NON_MODULE_SUFFIXES = (
    ".cfg",
    ".env",
    ".git",
    ".io",
    ".ipynb",
    ".json",
    ".md",
    ".org",
    ".png",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
)


def _published_markdown_files(repo_root: Path) -> list[Path]:
    """Return all reader-facing Markdown files under ``docs/``, ``README.md``, and ``examples/``."""
    files = list(sorted((repo_root / "docs").rglob("*.md")))
    readme = repo_root / "README.md"
    if readme.exists():
        files.append(readme)
    examples_root = repo_root / "examples"
    if examples_root.exists():
        files.extend(sorted(examples_root.rglob("*.md")))
    return files


def _iter_markdown_files(paths: Iterable[Path]) -> list[Path]:
    """Expand files or directories into a sorted list of Markdown paths."""
    expanded: list[Path] = []
    for entry in paths:
        if entry.is_dir():
            expanded.extend(sorted(entry.rglob("*.md")))
        elif entry.is_file():
            expanded.append(entry)
    return expanded


def find_placeholder_markers(
    paths: Iterable[Path], *, base_dir: Path
) -> list[tuple[str, int, str]]:
    """Return ``(relative_path, line_number, matched_text)`` for placeholder markers."""
    findings: list[tuple[str, int, str]] = []
    for path in _iter_markdown_files(paths):
        rel = path.relative_to(base_dir).as_posix()
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = PLACEHOLDER_PATTERN.search(line)
            if match is not None:
                findings.append((rel, line_number, match.group(0)))
    return findings


def _is_resolvable_artifex_path(dotted_path: str) -> bool:
    """Return True if ``dotted_path`` resolves to an importable artifex module or attribute."""
    parts = dotted_path.split(".")
    for split_idx in range(len(parts), 0, -1):
        module_name = ".".join(parts[:split_idx])
        try:
            spec = importlib.util.find_spec(module_name)
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec is None:
            continue
        if split_idx == len(parts):
            return True
        try:
            obj: object = importlib.import_module(module_name)
            for attr in parts[split_idx:]:
                obj = getattr(obj, attr)
        except (AttributeError, ImportError):
            return False
        return True
    return False


def find_unimportable_artifex_modules(
    paths: Iterable[Path], *, base_dir: Path
) -> list[tuple[str, int, str]]:
    """Return ``(relative_path, line_number, dotted_path)`` for unresolved ``artifex.*`` refs."""
    findings: list[tuple[str, int, str]] = []
    cache: dict[str, bool] = {}
    for path in _iter_markdown_files(paths):
        rel = path.relative_to(base_dir).as_posix()
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in ARTIFEX_PATH_PATTERN.finditer(line):
                dotted_path = match.group(0)
                if dotted_path.endswith(NON_MODULE_SUFFIXES):
                    continue
                is_valid = cache.get(dotted_path)
                if is_valid is None:
                    is_valid = _is_resolvable_artifex_path(dotted_path)
                    cache[dotted_path] = is_valid
                if not is_valid:
                    findings.append((rel, line_number, dotted_path))
    return findings


def _is_resolvable_import_name(
    module_name: str,
    symbol_name: str,
    module_cache: dict[str, object | None],
) -> bool:
    """Return True if ``symbol_name`` is an attribute of ``module_name`` or a submodule."""
    if module_name not in module_cache:
        try:
            module_cache[module_name] = importlib.import_module(module_name)
        except (ImportError, ValueError):
            module_cache[module_name] = None
    module = module_cache[module_name]
    if module is None:
        return False
    if hasattr(module, symbol_name):
        return True
    try:
        return importlib.util.find_spec(f"{module_name}.{symbol_name}") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _strip_comment(line: str) -> str:
    """Return the code portion of ``line`` before any ``#`` comment."""
    return line.split("#", 1)[0]


def _iter_from_import_statements(text: str) -> Iterable[tuple[int, str, bool]]:
    """Yield ``(start_line, statement, is_complete)`` for every ``from artifex... import``."""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        match = FROM_IMPORT_START_PATTERN.match(lines[idx])
        if match is None:
            idx += 1
            continue
        start_line = idx + 1
        module_name = match.group(1)
        rest_code = _strip_comment(match.group(2)).strip()
        if not rest_code.startswith("("):
            yield start_line, f"from {module_name} import {rest_code}", True
            idx += 1
            continue
        collected = [rest_code]
        depth = rest_code.count("(") - rest_code.count(")")
        idx += 1
        while idx < len(lines) and depth > 0:
            code_part = _strip_comment(lines[idx])
            collected.append(code_part)
            depth += code_part.count("(") - code_part.count(")")
            idx += 1
        stmt = f"from {module_name} import " + "\n".join(collected)
        yield start_line, stmt, depth == 0


def find_unresolvable_artifex_imports(
    paths: Iterable[Path], *, base_dir: Path
) -> list[tuple[str, int, str]]:
    """Return ``(relative_path, line_number, detail)`` for broken or unparseable artifex imports."""
    findings: list[tuple[str, int, str]] = []
    module_cache: dict[str, object | None] = {}
    for path in _iter_markdown_files(paths):
        rel = path.relative_to(base_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        for line_number, stmt, is_complete in _iter_from_import_statements(text):
            if not is_complete:
                findings.append((rel, line_number, f"<unclosed import: {stmt.splitlines()[0]}>"))
                continue
            try:
                tree = ast.parse(stmt)
            except SyntaxError:
                findings.append((rel, line_number, f"<unparseable import: {stmt.splitlines()[0]}>"))
                continue
            for node in tree.body:
                if not isinstance(node, ast.ImportFrom) or node.module is None:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if not _is_resolvable_import_name(node.module, alias.name, module_cache):
                        findings.append((rel, line_number, f"{node.module}.{alias.name}"))
    return findings


def test_docs_contain_no_placeholder_markers() -> None:
    """Published documentation must not contain 'Coming soon' or 'not shipped' placeholders."""
    findings = find_placeholder_markers(_published_markdown_files(REPO_ROOT), base_dir=REPO_ROOT)
    assert findings == [], (
        f"Found {len(findings)} placeholder marker(s) in published docs: {findings[:10]}"
    )


def test_docs_artifex_module_paths_are_importable() -> None:
    """Every ``artifex.*`` module or symbol path named in published docs must resolve."""
    findings = find_unimportable_artifex_modules(
        _published_markdown_files(REPO_ROOT), base_dir=REPO_ROOT
    )
    assert findings == [], (
        f"Found {len(findings)} unimportable artifex.* path(s) in published docs: {findings[:10]}"
    )


def test_docs_from_artifex_imports_resolve() -> None:
    """Every ``from artifex... import <name>`` in published docs must resolve in the package."""
    findings = find_unresolvable_artifex_imports(
        _published_markdown_files(REPO_ROOT), base_dir=REPO_ROOT
    )
    assert findings == [], (
        f"Found {len(findings)} unresolvable imported name(s) in published docs: {findings[:10]}"
    )


def test_placeholder_detector_catches_coming_soon_and_not_shipped_in_scratch_docs(
    tmp_path: Path,
) -> None:
    """Positive control: scratch placeholder pages fail the placeholder marker detector."""
    (tmp_path / "planned.md").write_text("# Planned\n\nStatus: Coming soon\n", encoding="utf-8")
    (tmp_path / "unshipped.md").write_text(
        "# Unshipped\n\nThis module is not shipped yet.\n", encoding="utf-8"
    )
    (tmp_path / "live.md").write_text("# Live\n\nSupported runtime module.\n", encoding="utf-8")

    findings = find_placeholder_markers([tmp_path], base_dir=tmp_path)
    assert [(rel, text.lower()) for rel, _, text in findings] == [
        ("planned.md", "coming soon"),
        ("unshipped.md", "not shipped"),
    ]


def test_module_path_detector_catches_nonexistent_artifex_module_in_scratch_docs(
    tmp_path: Path,
) -> None:
    """Positive control: scratch doc naming a fake artifex module fails the import detector."""
    (tmp_path / "broken.md").write_text(
        "# Broken\n\nUse `artifex.nonexistent_pkg.fake_module` and "
        "`artifex.generative_models.models.vae`.\n",
        encoding="utf-8",
    )

    findings = find_unimportable_artifex_modules([tmp_path], base_dir=tmp_path)
    assert findings == [("broken.md", 3, "artifex.nonexistent_pkg.fake_module")]


def test_from_import_detector_catches_fake_name_alongside_real_name_in_scratch_docs(
    tmp_path: Path,
) -> None:
    """Positive control: real and fake imported names on the same line flag only the fake name."""
    (tmp_path / "imports.md").write_text(
        "# Imports\n\n```python\n"
        "from artifex.generative_models.models.vae import VAE, StyleGAN3\n"
        "from artifex.generative_models.core.configuration import (\n"
        "    VAEConfig,\n"
        "    NonExistentConfig,\n"
        ")\n```\n",
        encoding="utf-8",
    )

    findings = find_unresolvable_artifex_imports([tmp_path], base_dir=tmp_path)
    assert findings == [
        ("imports.md", 4, "artifex.generative_models.models.vae.StyleGAN3"),
        ("imports.md", 5, "artifex.generative_models.core.configuration.NonExistentConfig"),
    ]


def test_from_import_detector_handles_parenthesised_comments_and_reports_syntax_errors(
    tmp_path: Path,
) -> None:
    """Positive control: comments containing ``(...)`` stay parsed and unparseable imports fail."""
    (tmp_path / "commented.md").write_text(
        "# Commented\n\n```python\n"
        "from artifex.generative_models.modalities.image.datasets import (\n"
        "    generate_synthetic_images,  # data generation (pure)\n"
        "    MissingAfterParenComment,   # factory (returns MemorySource)\n"
        ")\n"
        "from artifex.generative_models.models.vae import VAE,,\n"
        "from artifex.generative_models.models.vae import (VAE,\n"
        "```\n",
        encoding="utf-8",
    )

    findings = find_unresolvable_artifex_imports([tmp_path], base_dir=tmp_path)
    assert len(findings) == 3
    assert findings[0] == (
        "commented.md",
        4,
        "artifex.generative_models.modalities.image.datasets.MissingAfterParenComment",
    )
    assert findings[1][0] == "commented.md"
    assert findings[1][1] == 8
    assert findings[1][2].startswith("<unparseable import:")
    assert findings[2][0] == "commented.md"
    assert findings[2][1] == 9
    assert findings[2][2].startswith("<unclosed import:")
