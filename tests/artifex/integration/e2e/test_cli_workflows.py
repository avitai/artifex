"""End-to-end tests for the retained CLI command catalog."""

from __future__ import annotations

import subprocess
import sys

import pytest

from artifex.cli.__main__ import app


def _run_cli(*args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    """Run the Artifex CLI and capture the result."""
    return subprocess.run(
        [sys.executable, "-m", "artifex.cli", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.e2e
class TestCLIWorkflows:
    """End-to-end tests for the surviving CLI workflows."""

    def test_top_level_cli_exposes_only_config_group(self):
        """Top-level CLI should register the config command group only."""
        assert [group.name for group in app.registered_groups] == ["config"]
        assert app.registered_commands == []

        result = _run_cli("--help")

        assert result.returncode == 0
        assert "config" in result.stdout

    def test_config_help_lists_retained_subcommands(self):
        """The config sub-app should expose the real supported workflows."""
        result = _run_cli("config", "--help")

        assert result.returncode == 0
        for subcommand in ("create", "validate", "show", "diff", "version", "list", "get"):
            assert subcommand in result.stdout

    def test_config_create_and_validate_workflow(self, temp_workspace):
        """A retained config workflow should execute end to end."""
        config_file = temp_workspace / "generated_config.yaml"

        create_result = _run_cli(
            "config",
            "create",
            "simple_training",
            str(config_file),
            "--param",
            "batch_size=4",
            "--param",
            "learning_rate=0.001",
        )

        assert create_result.returncode == 0, create_result.stderr
        assert config_file.exists()

        validate_result = _run_cli("config", "validate", str(config_file))

        assert validate_result.returncode == 0, validate_result.stderr
        assert "Configuration is valid" in validate_result.stdout
        assert "Typed document: TrainingConfig" in validate_result.stdout

    def test_unknown_top_level_command_fails_explicitly(self):
        """An unknown top-level command should exit non-zero with a clear error."""
        result = _run_cli("nonexistent-command")

        assert result.returncode != 0
        combined_output = result.stdout + result.stderr
        assert "No such command" in combined_output
