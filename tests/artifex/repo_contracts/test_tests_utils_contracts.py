from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_integration_modules_use_marker_contract_not_env_toggles() -> None:
    """Retained integration tests should use pytest markers instead of RUN_/SKIP_ toggles."""
    for relative_path in (
        "tests/artifex/generative_models/integration/test_flow_integration.py",
        "tests/artifex/generative_models/integration/test_gan_integration.py",
    ):
        contents = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "tests.utils.test_helpers" not in contents
        assert "should_run_" not in contents
        assert "get_mock_reason" not in contents
        assert "pytest.mark.integration" in contents


def test_testing_guidance_does_not_advertise_dead_runner_or_env_selection() -> None:
    """Contributor testing docs should stay on the direct pytest and marker contract."""
    docs_to_check = [
        "TESTING.md",
        "docs/development/testing.md",
        "README.md",
    ]

    banned_references = [
        "./scripts/run_tests.py",
        "RUN_INTEGRATION_TESTS",
        "SKIP_INTEGRATION_TESTS",
        "RUN_GAN_TESTS",
        "SKIP_GAN_TESTS",
        "RUN_FLOW_TESTS",
        "SKIP_FLOW_TESTS",
    ]

    for relative_path in docs_to_check:
        contents = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        for banned_reference in banned_references:
            assert banned_reference not in contents

    assert "uv run pytest" in (REPO_ROOT / "TESTING.md").read_text(encoding="utf-8")
