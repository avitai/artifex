"""Versions of a configuration and the registry that stores them."""

from __future__ import annotations

import json
from datetime import date, datetime, UTC
from pathlib import Path

import pytest

from artifex.generative_models.core.configuration.management.versioning import (
    compute_config_hash,
    ConfigVersion,
    ConfigVersionRegistry,
)


def test_the_hash_ignores_where_and_when_a_run_happened() -> None:
    """Fields that name a run do not change the hash, at any depth, and stay in the config."""
    config = {
        "name": "model",
        "timestamp": "first",
        "output_dir": "/runs/a",
        "nested": {"run_id": "abc", "value": 3},
        "stages": [{"log_dir": "/runs/a/logs", "depth": 2}],
    }
    equivalent = {
        "name": "model",
        "timestamp": "second",
        "output_dir": "/runs/b",
        "nested": {"run_id": "def", "value": 3},
        "stages": [{"log_dir": "/runs/b/logs", "depth": 2}],
    }

    assert compute_config_hash(config) == compute_config_hash(equivalent)
    assert compute_config_hash(config) != compute_config_hash({**config, "name": "other"})
    assert config["timestamp"] == "first"
    assert config["nested"] == {"run_id": "abc", "value": 3}


def test_a_version_is_named_by_its_date_and_hash() -> None:
    """The name of a version follows from its timestamp and its config."""
    version = ConfigVersion(
        config={"name": "vae"}, timestamp=datetime(2026, 4, 26, 9, 30, tzinfo=UTC)
    )

    assert version.version == f"20260426-{compute_config_hash({'name': 'vae'})}"


def test_a_registered_version_is_read_back_by_name_and_by_hash(tmp_path: Path) -> None:
    """A second registry on the same directory returns what the first one stored."""
    registered = ConfigVersionRegistry(tmp_path).register(
        {"name": "flow", "depth": 4}, description="candidate"
    )

    registry = ConfigVersionRegistry(tmp_path)

    assert registry.get_by_version(registered.version) == registered
    assert registry.get_by_hash(registered.config_hash[:6]) == registered


def test_a_config_holding_a_date_is_stored(tmp_path: Path) -> None:
    """YAML reads a date as a date object, which is stored as its text."""
    registry = ConfigVersionRegistry(tmp_path)

    version = registry.register({"name": "run", "collected": date(2026, 4, 26)})

    assert registry.get_by_version(version.version).config["collected"] == "2026-04-26"


def test_two_open_registries_keep_each_others_versions(tmp_path: Path) -> None:
    """Registering through one registry does not drop what another one registered."""
    first, second = ConfigVersionRegistry(tmp_path), ConfigVersionRegistry(tmp_path)

    names = {first.register({"depth": 1}).version, second.register({"depth": 2}).version}

    assert {version.version for version in first.list_versions()} == names
    assert {version.version for version in ConfigVersionRegistry(tmp_path).list_versions()} == names


def test_versions_are_listed_newest_first(tmp_path: Path) -> None:
    """The list is ordered by the time of registration."""
    registry = ConfigVersionRegistry(tmp_path)

    names = [registry.register({"depth": depth}).version for depth in range(3)]

    assert [version.version for version in registry.list_versions()] == names[::-1]


def test_reading_a_registry_creates_nothing(tmp_path: Path) -> None:
    """Listing the versions of a directory that does not exist leaves it absent."""
    directory = tmp_path / "registry"

    assert ConfigVersionRegistry(directory).list_versions() == []
    assert not directory.exists()


def test_an_unknown_version_or_hash_is_refused(tmp_path: Path) -> None:
    """A lookup that finds nothing names what was asked for."""
    registry = ConfigVersionRegistry(tmp_path)

    with pytest.raises(LookupError, match="Version missing not found"):
        registry.get_by_version("missing")
    with pytest.raises(LookupError, match="No configuration found with hash prefix abcdef"):
        registry.get_by_hash("abcdef")


def test_a_prefix_shared_by_two_hashes_is_refused(tmp_path: Path) -> None:
    """The empty prefix matches every version."""
    registry = ConfigVersionRegistry(tmp_path)
    registry.register({"depth": 1})
    registry.register({"depth": 2})

    with pytest.raises(ValueError, match="ambiguous hash prefix"):
        registry.get_by_hash("")


def test_a_version_file_that_cannot_be_read_is_reported(tmp_path: Path) -> None:
    """Listing names the unreadable file instead of leaving the version out."""
    registry = ConfigVersionRegistry(tmp_path)
    version = registry.register({"depth": 1}).version
    path = tmp_path / "versions" / f"{version}.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match=f"{version}.json"):
        registry.list_versions()


def test_a_version_file_whose_config_changed_is_reported(tmp_path: Path) -> None:
    """A stored config must still have the hash it was registered under."""
    registry = ConfigVersionRegistry(tmp_path)
    version = registry.register({"depth": 1}).version
    path = tmp_path / "versions" / f"{version}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "config": {"depth": 9}}), encoding="utf-8")

    with pytest.raises(ValueError, match="changed after it was registered"):
        registry.get_by_version(version)


@pytest.mark.parametrize(
    "record",
    [
        pytest.param({"description": "", "timestamp": "2026-01-01T00:00:00+00:00"}, id="no-config"),
        pytest.param({"config": {}, "description": "", "timestamp": 1.0}, id="numeric-timestamp"),
        pytest.param([], id="not-a-record"),
    ],
)
def test_a_file_with_other_content_is_not_reported_as_absent(
    tmp_path: Path, record: object
) -> None:
    registry = ConfigVersionRegistry(tmp_path)
    version = registry.register({"a": 1}).version
    (tmp_path / "versions" / f"{version}.json").write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="is not a version file"):
        registry.get_by_version(version)
