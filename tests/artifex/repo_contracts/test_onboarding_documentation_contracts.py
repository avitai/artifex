"""Repository contracts for onboarding documentation, metadata, and live API parity."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import tomllib
from pathlib import Path

from datarax import sources as datarax_sources
from substrax import rng as substrax_rng

from artifex.generative_models.core import sampling as core_sampling
from artifex.generative_models.models import (
    autoregressive as models_autoregressive,
    backbones as models_backbones,
    diffusion as models_diffusion,
    energy as models_energy,
    flow as models_flow,
    gan as models_gan,
    geometric as models_geometric,
    vae as models_vae,
)
from artifex.generative_models.training import (
    rl as training_rl,
    trainer as training_trainer,
    trainers as training_trainers,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
FENCED_BLOCK_PATTERN = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
PYTHON_FENCE_PATTERN = re.compile(r"```python\n(.*?)```", re.DOTALL)
MARKDOWN_LINK_PATTERN = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
BIBTEX_FIELD_PATTERN = re.compile(r"^\s*(version|url|year)\s*=\s*\{([^}]+)\}", re.MULTILINE)
TRAINER_METHOD_PATTERN = re.compile(r"\bTrainer\.([A-Za-z_][A-Za-z0-9_]*)\b")
BACKTICK_IDENTIFIER_PATTERN = re.compile(r"`([A-Z][A-Za-z0-9_]+)`")
README_EXTRAS_ROW_PATTERN = re.compile(r"^\|\s*`([a-z0-9_-]+)`\s*\|", re.MULTILINE)


def _load_pyproject() -> dict[str, object]:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _pyproject_metadata() -> dict[str, object]:
    pyproject = _load_pyproject()
    project = pyproject["project"]
    assert isinstance(project, dict)

    requires_python = str(project["requires-python"])
    py_match = re.search(r">=\s*(\d+\.\d+)", requires_python)
    assert py_match is not None, f"Could not parse Python floor from {requires_python!r}"

    deps = project["dependencies"]
    assert isinstance(deps, list)
    jax_dep = next(
        (str(dep) for dep in deps if re.match(r"^jax(?:\[[^\]]+\])?(?:[<>=!~]|$)", str(dep))),
        None,
    )
    assert jax_dep is not None, "Could not find jax dependency in pyproject.toml"
    jax_match = re.search(r">=\s*(\d+\.\d+(?:\.\d+)?)", jax_dep)
    assert jax_match is not None, f"Could not parse JAX floor from {jax_dep!r}"

    optional_deps = project["optional-dependencies"]
    assert isinstance(optional_deps, dict)
    urls = project["urls"]
    assert isinstance(urls, dict)

    return {
        "name": str(project["name"]),
        "version": str(project["version"]),
        "repo_url": str(urls["repository"]).rstrip("/"),
        "python_floor": py_match.group(1),
        "jax_floor": jax_match.group(1),
        "optional_extras": set(optional_deps.keys()),
    }


def _live_artifex_exports() -> set[str]:
    """Collect public symbol names exported across live Artifex packages."""
    modules = (
        core_sampling,
        models_autoregressive,
        models_backbones,
        models_diffusion,
        models_energy,
        models_flow,
        models_gan,
        models_geometric,
        models_vae,
        training_rl,
        training_trainer,
        training_trainers,
    )
    names: set[str] = set()
    for module in modules:
        exported = getattr(module, "__all__", None)
        if exported is not None:
            names.update(exported)
        else:
            names.update(name for name in dir(module) if not name.startswith("_"))
    return names


def _resolve_import_symbol(module_name: str, symbol_name: str) -> bool:
    """Return True when ``symbol_name`` exists on ``module_name`` without importing optional deps."""
    if module_name == "datarax.sources":
        exported = getattr(datarax_sources, "__all__", ())
        return symbol_name in exported or hasattr(datarax_sources, symbol_name)
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return False
    return hasattr(module, symbol_name)


def find_unresolved_python_imports(source: str, *, packages: tuple[str, ...]) -> list[str]:
    """Return unresolved ``from <pkg>... import <name>`` references parsed via AST."""
    tree = ast.parse(source)
    unresolved: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        top_level = node.module.split(".", 1)[0]
        if top_level not in packages:
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            if not _resolve_import_symbol(node.module, alias.name):
                unresolved.append(f"{node.module}.{alias.name}")
    return unresolved


def find_invalid_trainer_methods(text: str) -> list[str]:
    """Return ``Trainer.<name>`` references absent from live ``Trainer`` attributes."""
    live_attrs = {name for name in dir(training_trainer.Trainer) if not name.startswith("_")}
    return sorted(
        {
            f"Trainer.{method}"
            for method in TRAINER_METHOD_PATTERN.findall(text)
            if method not in live_attrs
        }
    )


def find_version_mismatches(
    *,
    readme_text: str,
    index_text: str,
    quickstart_md_text: str,
    metadata: dict[str, object],
) -> list[str]:
    """Compare badges, prerequisites, extras, and BibTeX fields against pyproject metadata."""
    findings: list[str] = []
    python_floor = str(metadata["python_floor"])
    jax_floor = str(metadata["jax_floor"])
    version = str(metadata["version"])
    repo_url = str(metadata["repo_url"])
    optional_extras = metadata["optional_extras"]
    assert isinstance(optional_extras, set)

    expected_readme_py_badge = f"https://img.shields.io/badge/Python-{python_floor}%2B-blue"
    expected_readme_jax_badge = f"https://img.shields.io/badge/JAX-{jax_floor}%2B-green"
    if expected_readme_py_badge not in readme_text:
        findings.append(f"README.md missing Python badge for >={python_floor}")
    if expected_readme_jax_badge not in readme_text:
        findings.append(f"README.md missing JAX badge for >={jax_floor}")

    expected_index_py_badge = f"https://img.shields.io/badge/python-{python_floor}+-blue.svg"
    expected_index_jax_badge = f"https://img.shields.io/badge/JAX-{jax_floor}+-orange.svg"
    if expected_index_py_badge not in index_text:
        findings.append(f"docs/index.md missing Python badge for >={python_floor}")
    if expected_index_jax_badge not in index_text:
        findings.append(f"docs/index.md missing JAX badge for >={jax_floor}")

    if f"Python {python_floor} or higher" not in quickstart_md_text:
        findings.append(f"docs/getting-started/quickstart.md missing Python {python_floor} prereq")

    for label, text in (("README.md", readme_text), ("docs/index.md", index_text)):
        bib_fields = dict(BIBTEX_FIELD_PATTERN.findall(text))
        if bib_fields.get("version") != version:
            findings.append(f"{label} BibTeX version={bib_fields.get('version')!r} != {version!r}")
        if bib_fields.get("url") != repo_url:
            findings.append(f"{label} BibTeX url={bib_fields.get('url')!r} != {repo_url!r}")

    extras_section_match = re.search(
        r"### Optional extras\n(?P<body>.*?)(?=\n### |\n## |\Z)",
        readme_text,
        re.DOTALL,
    )
    if extras_section_match is None:
        findings.append("README.md missing Optional extras section")
    else:
        documented_extras = set(
            README_EXTRAS_ROW_PATTERN.findall(extras_section_match.group("body"))
        )
        unknown_extras = sorted(documented_extras - optional_extras)
        if unknown_extras:
            findings.append(f"README.md lists unknown extras: {unknown_extras}")

    return findings


def find_bad_readme_links(readme_text: str, *, repo_url: str, repo_root: Path) -> list[str]:
    """Return relative links or broken GitHub blob links in ``README.md``."""
    stripped = INLINE_CODE_PATTERN.sub("", FENCED_BLOCK_PATTERN.sub("", readme_text))
    blob_prefix = f"{repo_url.rstrip('/')}/blob/main/"
    findings: list[str] = []
    for raw_target in MARKDOWN_LINK_PATTERN.findall(stripped):
        if raw_target.startswith("#"):
            continue
        if not raw_target.startswith(("https://", "http://")):
            findings.append(f"relative link: {raw_target}")
            continue
        if raw_target.startswith(blob_prefix):
            rel_path = raw_target[len(blob_prefix) :].split("#", 1)[0]
            if not (repo_root / rel_path).exists():
                findings.append(f"missing target: {rel_path}")
    return findings


def _extract_quickstart_assignments(source: str) -> dict[str, object]:
    """Extract key recipe constants and call kwargs from a quickstart script."""
    tree = ast.parse(source)
    values: dict[str, object] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {
                "LATENT_DIM",
                "HIDDEN_DIMS",
                "ACTIVATION",
                "NUM_EPOCHS",
                "BATCH_SIZE",
            }:
                values[target.id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.Call):
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if func_name in {"VAEConfig", "VAETrainingConfig", "create_loss_fn"}:
                for kw in node.keywords:
                    if kw.arg in {"encoder_type", "kl_annealing", "kl_warmup_steps", "loss_type"}:
                        values[f"{func_name}.{kw.arg}"] = ast.unparse(kw.value)
    return values


def _count_function_calls(source: str, func_name: str) -> int:
    """Count AST calls to ``func_name`` (bare or attribute) in ``source``."""
    tree = ast.parse(source)
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == func_name:
            count += 1
        elif isinstance(node.func, ast.Attribute) and node.func.attr == func_name:
            count += 1
    return count


def _notebook_code_source(notebook_path: Path) -> str:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    return "\n\n".join(code_cells)


def test_quickstart_separates_package_users_from_source_contributors() -> None:
    """Quickstart should separate package-user and contributor workflows clearly."""
    quickstart = (REPO_ROOT / "docs/getting-started/quickstart.md").read_text(encoding="utf-8")
    quickstart_lines = {line.strip() for line in quickstart.splitlines()}
    metadata = _pyproject_metadata()
    pkg = str(metadata["name"])

    required_references = [
        f"pip install {pkg}",
        f'pip install "{pkg}[cuda12]"',
        "installed code is still imported",
        "./setup.sh",
        "source ./activate.sh",
        "python -c",
        "python train_vae.py",
        "uv run pytest",
    ]
    for reference in required_references:
        assert reference in quickstart

    banned_references = [
        "uv venv && source .venv/bin/activate",
        "python -m venv && source .venv/bin/activate",
        "uv pip install -e '.[dev]'",
        "uv pip install artifex",
        f"uv pip install {pkg}",
        "pip install artifex",
        "uv run python -c",
        "uv run python train_vae.py",
    ]
    for reference in banned_references:
        assert reference not in quickstart

    banned_lines = {
        "uv sync --all-extras",
        "pytest tests/ -v",
        "ruff format src/",
        "pyright src/",
        "mkdocs serve",
    }
    for line in banned_lines:
        assert line not in quickstart_lines


def test_rendered_quickstart_tracks_executable_vae_first_contract() -> None:
    """Rendered quickstart, Python script, and notebook must share the exact live VAE recipe."""
    rendered = (REPO_ROOT / "docs/getting-started/quickstart.md").read_text(encoding="utf-8")
    executable = (REPO_ROOT / "docs/getting-started/quickstart.py").read_text(encoding="utf-8")
    notebook_code = _notebook_code_source(REPO_ROOT / "docs/getting-started/quickstart.ipynb")

    md_blocks = PYTHON_FENCE_PATTERN.findall(rendered)
    assert md_blocks, "quickstart.md has no Python code block"
    rendered_script = "\n\n".join(md_blocks)

    expected_recipe = _extract_quickstart_assignments(executable)
    assert expected_recipe, "quickstart.py is missing expected recipe constants"
    assert _extract_quickstart_assignments(rendered_script) == expected_recipe, (
        "quickstart.md code block drifted from docs/getting-started/quickstart.py"
    )
    assert _extract_quickstart_assignments(notebook_code) == expected_recipe, (
        "quickstart.ipynb code cells drifted from docs/getting-started/quickstart.py"
    )

    for label, source in (
        ("quickstart.py", executable),
        ("quickstart.md", rendered_script),
        ("quickstart.ipynb", notebook_code),
    ):
        unresolved = find_unresolved_python_imports(
            source, packages=("artifex", "substrax", "datarax")
        )
        assert unresolved == [], f"{label} imports unresolved symbols: {unresolved}"
        assert "SAMPLE_STREAM" in source, f"{label} should use substrax.rng.SAMPLE_STREAM"
        assert _count_function_calls(source, "train_epoch_staged") == 1, (
            f"{label} must call train_epoch_staged exactly once (no separate warmup call)"
        )

    assert rendered.count('loss_fn = trainer.create_loss_fn(loss_type="bce")') == 1
    assert "`docs/getting-started/quickstart.py`" in rendered
    assert "`docs/getting-started/quickstart.ipynb`" in rendered


def test_contributing_docs_use_current_repository_setup() -> None:
    """Contributor docs should match the supported Artifex setup workflow."""
    docs_contributing = (REPO_ROOT / "docs/community/contributing.md").read_text(encoding="utf-8")

    required_references = [
        "./setup.sh",
        "source ./activate.sh",
        "uv sync --extra cuda-dev",
        "uv run pytest",
    ]
    for reference in required_references:
        assert reference in docs_contributing

    banned_references = [
        "uv sync --all-extras",
        "source activate.sh",
    ]
    for reference in banned_references:
        assert reference not in docs_contributing


def test_homepage_and_faq_match_installation_guide_contract() -> None:
    """Public install docs should align with the package-user install contract."""
    homepage = (REPO_ROOT / "docs/index.md").read_text(encoding="utf-8")
    faq = (REPO_ROOT / "docs/community/faq.md").read_text(encoding="utf-8")
    metadata = _pyproject_metadata()
    pkg = str(metadata["name"])
    assert "cuda12" in metadata["optional_extras"]

    for contents in (homepage, faq):
        assert f"pip install {pkg}" in contents
        assert f'pip install "{pkg}[cuda12]"' in contents
        assert "pip install artifex" not in contents
        assert "uv sync --extra cuda12" not in contents
        assert "uv sync --all-extras" not in contents

    assert "./setup.sh" in faq
    assert "source ./activate.sh" in faq


def test_homepage_routes_readers_to_live_vae_first_quickstart() -> None:
    """Homepage quickstart copy should import live symbols and point to the quickstart pair."""
    homepage = (REPO_ROOT / "docs/index.md").read_text(encoding="utf-8")
    blocks = PYTHON_FENCE_PATTERN.findall(homepage)
    assert blocks, "docs/index.md has no Python quickstart block"
    for block in blocks:
        assert (
            find_unresolved_python_imports(block, packages=("artifex", "substrax", "datarax")) == []
        )

    for fragment in (
        "Start with the VAE Quickstart",
        "from_tfds(..., in_memory=True)",
        "getting-started/quickstart.md",
        "docs/getting-started/quickstart.py",
        "docs/getting-started/quickstart.ipynb",
    ):
        assert fragment in homepage


def test_root_readme_distinguishes_package_users_from_contributors() -> None:
    """Root README should present package use and source contribution as separate paths."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    metadata = _pyproject_metadata()
    pkg = str(metadata["name"])

    required_references = [
        f"pip install {pkg}",
        f'pip install "{pkg}[cuda12]"',
        f"The PyPI distribution is named `{pkg}`",
        "the Python import package remains",
        "from_tfds(..., in_memory=True)",
        "./setup.sh",
        "source ./activate.sh",
    ]
    for reference in required_references:
        assert reference in readme

    for block in PYTHON_FENCE_PATTERN.findall(readme):
        assert (
            find_unresolved_python_imports(block, packages=("artifex", "substrax", "datarax")) == []
        )

    banned_references = [
        "pip install artifex",
        "source activate.sh",
        "uv pip install artifex",
        f"uv pip install {pkg}",
        "uv sync --all-extras",
    ]
    for reference in banned_references:
        assert reference not in readme


def test_onboarding_docs_match_pyproject_versions_and_metadata() -> None:
    """Badges, prerequisites, extras, and BibTeX entries must match pyproject.toml exactly."""
    metadata = _pyproject_metadata()
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    index_text = (REPO_ROOT / "docs/index.md").read_text(encoding="utf-8")
    quickstart_md = (REPO_ROOT / "docs/getting-started/quickstart.md").read_text(encoding="utf-8")

    findings = find_version_mismatches(
        readme_text=readme_text,
        index_text=index_text,
        quickstart_md_text=quickstart_md,
        metadata=metadata,
    )
    assert findings == [], f"Metadata mismatches against pyproject.toml: {findings}"


def test_readme_uses_absolute_github_links_for_pypi_and_targets_exist() -> None:
    """README links must be absolute for PyPI rendering and point to real repo files."""
    metadata = _pyproject_metadata()
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    findings = find_bad_readme_links(
        readme_text, repo_url=str(metadata["repo_url"]), repo_root=REPO_ROOT
    )
    assert findings == [], f"Invalid README links for PyPI rendering: {findings}"


def find_missing_feature_exports(readme_text: str, *, live_exports: set[str]) -> list[str]:
    """Return backticked class names in the README Features section absent from live exports."""
    features_match = re.search(
        r"^## Features\n(?P<body>.*?)(?=^## |\Z)", readme_text, re.MULTILINE | re.DOTALL
    )
    if features_match is None:
        return ["<missing Features section>"]
    documented_symbols = sorted(
        set(BACKTICK_IDENTIFIER_PATTERN.findall(features_match.group("body")))
    )
    if not documented_symbols:
        return ["<no backticked symbols in Features>"]
    return [sym for sym in documented_symbols if sym not in live_exports]


def test_onboarding_docs_symbol_references_match_live_apis() -> None:
    """Backticked Artifex classes, Trainer methods, and Datarax sources must exist live."""
    live_exports = _live_artifex_exports()
    live_exports.update(name for name in dir(substrax_rng) if name.endswith("_STREAM"))

    # Resolve the documented Datarax in-memory source symbols directly against datarax.sources.
    for symbol_name in ("MemorySource", "MemorySourceConfig", "from_tfds"):
        assert _resolve_import_symbol("datarax.sources", symbol_name), (
            f"datarax.sources is missing documented symbol {symbol_name}"
        )
    # Verify MemorySourceConfig() constructs with defaults and MemorySource accepts (config, data).
    assert isinstance(datarax_sources.MemorySourceConfig(), datarax_sources.MemorySourceConfig)
    memory_source_params = list(inspect.signature(datarax_sources.MemorySource.__init__).parameters)
    assert memory_source_params[:3] == ["self", "config", "data"]

    for rel_path in (
        "README.md",
        "docs/index.md",
        "docs/getting-started/quickstart.md",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert find_invalid_trainer_methods(text) == []
        assert "MemorySource(MemorySourceConfig()," in text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    missing_symbols = find_missing_feature_exports(readme_text, live_exports=live_exports)
    assert missing_symbols == [], f"README.md Features names missing exports: {missing_symbols}"


def test_onboarding_contract_detectors_catch_stale_versions_links_and_removed_symbols(
    tmp_path: Path,
) -> None:
    """Positive controls: wrong version, relative link, or removed symbol must fail."""
    metadata = _pyproject_metadata()

    stale_findings = find_version_mismatches(
        readme_text="[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]\n"
        "[![JAX](https://img.shields.io/badge/JAX-0.4%2B-green)]\n"
        "version = {0.1.17}\nurl = {https://github.com/avitai/artifex}\n"
        "### Optional extras\n| `nonexistent_extra` | foo | bar |\n",
        index_text="[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)]\n"
        "[![JAX](https://img.shields.io/badge/JAX-0.4.35+-orange.svg)]\n"
        "version = {0.1.0}\nurl = {https://github.com/avitai/artifex}\n",
        quickstart_md_text="- Python 3.10 or higher\n",
        metadata=metadata,
    )
    assert len(stale_findings) >= 7

    link_findings = find_bad_readme_links(
        "[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)\n"
        "[Local](docs/getting-started/installation.md)\n"
        f"[Broken]({metadata['repo_url']}/blob/main/docs/does_not_exist.md)\n",
        repo_url=str(metadata["repo_url"]),
        repo_root=tmp_path,
    )
    assert link_findings == [
        "relative link: LICENSE",
        "relative link: docs/getting-started/installation.md",
        "missing target: docs/does_not_exist.md",
    ]

    assert find_invalid_trainer_methods("Call Trainer.train_step and Trainer.validate_step.") == [
        "Trainer.validate_step"
    ]
    assert find_missing_feature_exports(
        "## Features\n- `VAE`, `PatchGAN`, `UNet`, `DiT`\n",
        live_exports=_live_artifex_exports(),
    ) == ["DiT", "PatchGAN", "UNet"]
    assert (
        _count_function_calls(
            "train_epoch_staged(a)\nfor _ in range(2):\n    train_epoch_staged(b)\n",
            "train_epoch_staged",
        )
        == 2
    )
    assert find_unresolved_python_imports(
        "from artifex.generative_models.models.gan import DCGAN, StyleGAN3\n"
        "from datarax.sources import MemorySource, RemovedSource\n",
        packages=("artifex", "datarax"),
    ) == [
        "artifex.generative_models.models.gan.StyleGAN3",
        "datarax.sources.RemovedSource",
    ]
