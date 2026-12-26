from __future__ import annotations

import re
from pathlib import Path

from tests.jax_test_environment import TEST_VARIABLE_PREFIX


REPO_ROOT = Path(__file__).resolve().parents[3]
_TEST_ENV_VAR_PATTERN = re.compile(r"\b(?:ARTIFEX_TEST|RUN|SKIP)_[A-Z0-9_]+\b")
_SCRIPT_PATH_PATTERN = re.compile(r"scripts/[A-Za-z0-9_./-]+\.(?:py|sh)")


def test_integration_modules_use_marker_contract_not_env_toggles() -> None:
    """Retained integration tests should use pytest markers instead of RUN_/SKIP_ toggles."""
    for relative_path in (
        "tests/artifex/generative_models/integration/test_flow_integration.py",
        "tests/artifex/generative_models/integration/test_gan_integration.py",
    ):
        contents = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert _TEST_ENV_VAR_PATTERN.findall(contents) == []
        assert "pytest.mark.integration" in contents


def test_testing_guidance_matches_live_test_env_variables_and_scripts() -> None:
    """Testing guides must document the exact test environment variables and live scripts."""
    live_test_env_vars = {
        f"{TEST_VARIABLE_PREFIX}JAX_PLATFORMS",
        f"{TEST_VARIABLE_PREFIX}DEVICE_COUNT",
    }
    testing_md = (REPO_ROOT / "TESTING.md").read_text(encoding="utf-8")
    assert set(_TEST_ENV_VAR_PATTERN.findall(testing_md)) == live_test_env_vars
    assert "uv run pytest" in testing_md

    for relative_path in ("TESTING.md", "docs/development/testing.md", "README.md"):
        contents = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        documented_vars = set(_TEST_ENV_VAR_PATTERN.findall(contents))
        assert documented_vars <= live_test_env_vars, (
            f"{relative_path} documents unknown test env vars: "
            f"{sorted(documented_vars - live_test_env_vars)}"
        )
        for script_rel in set(_SCRIPT_PATH_PATTERN.findall(contents)):
            assert (REPO_ROOT / script_rel).is_file(), (
                f"{relative_path} references missing script {script_rel}"
            )
