"""Configurations stored under a name that identifies their content."""

import dataclasses
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from artifex.generative_models.core.configuration.base_dataclass import (
    ConfigDocument,
    to_plain_data,
)


# Fields that say where or when a run happened, not what it computes.
_RUN_FIELDS = frozenset(
    {
        "timestamp",
        "run_id",
        "version_id",
        "config_hash",
        "output_dir",
        "checkpoint_path",
        "log_dir",
        "created_at",
        "path",
    }
)
_HASH_LENGTH = 8


def compute_config_hash(config: dict[str, Any] | ConfigDocument) -> str:
    """Compute a hash that two configurations share when they describe the same run.

    Args:
        config: Configuration dictionary or object

    Returns:
        The first eight hexadecimal digits of the SHA-256 of the configuration, without
        the fields that say where or when a run happened
    """
    content = json.dumps(_without_run_fields(to_plain_data(config)), sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:_HASH_LENGTH]


def _without_run_fields(value: Any) -> Any:
    """Copy plain data without the fields that say where or when a run happened."""
    if isinstance(value, dict):
        return {
            key: _without_run_fields(item) for key, item in value.items() if key not in _RUN_FIELDS
        }
    if isinstance(value, list):
        return [_without_run_fields(item) for item in value]
    return value


def _now() -> datetime:
    """Return the current local time with its offset from UTC."""
    return datetime.now().astimezone()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ConfigVersion:
    """A configuration, the time it was registered, and a description.

    Attributes:
        config: Configuration dictionary or object
        description: What this version is for
        timestamp: Time of registration, the current time if not given
    """

    config: dict[str, Any] | ConfigDocument
    description: str = ""
    timestamp: datetime = dataclasses.field(default_factory=_now)

    @property
    def config_hash(self) -> str:
        """Hash of the configuration."""
        return compute_config_hash(self.config)

    @property
    def version(self) -> str:
        """Name of the version: its date and the hash of its configuration."""
        return f"{self.timestamp:%Y%m%d}-{self.config_hash}"

    def __str__(self) -> str:
        """Return the name of the version."""
        return self.version


class ConfigVersionRegistry:
    """A directory that holds one JSON file per configuration version."""

    def __init__(self, registry_dir: str | Path) -> None:
        """Open a registry.

        Args:
            registry_dir: Directory of the registry, created by the first registration
        """
        self.versions_dir = Path(registry_dir) / "versions"

    def register(
        self,
        config: dict[str, Any] | ConfigDocument,
        description: str = "",
    ) -> ConfigVersion:
        """Store a configuration.

        Args:
            config: Configuration dictionary or object
            description: What this version is for

        Returns:
            The stored version
        """
        version = ConfigVersion(config=config, description=description)
        record = {
            "version": version.version,
            "hash": version.config_hash,
            "timestamp": version.timestamp.isoformat(),
            "description": description,
            "config": to_plain_data(config),
        }
        content = json.dumps(record, indent=2)

        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self._path(version.version).write_text(content, encoding="utf-8")
        return version

    def get_by_version(self, version: str) -> ConfigVersion:
        """Read a stored configuration by the name of its version.

        Args:
            version: Name of the version

        Returns:
            The stored version, with its configuration as a dictionary

        Raises:
            LookupError: If the version is not stored
            ValueError: If its file cannot be read, or no longer holds the configuration that
                was registered
        """
        path = self._path(version)
        if not path.is_file():
            raise LookupError(f"Version {version} not found in {self.versions_dir}")

        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            stored = ConfigVersion(
                config=record["config"],
                description=record["description"],
                timestamp=datetime.fromisoformat(record["timestamp"]),
            )
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path} is not a version file: {error!r}") from error

        if stored.version != version:
            raise ValueError(f"{path} changed after it was registered: it now holds {stored}")
        return stored

    def get_by_hash(self, config_hash: str) -> ConfigVersion:
        """Read a stored configuration by its hash.

        Args:
            config_hash: Configuration hash, or the first characters of one

        Returns:
            The stored version, with its configuration as a dictionary

        Raises:
            LookupError: If no version has the hash
            ValueError: If more than one version has it
        """
        matches = [
            version
            for version in self.list_versions()
            if version.config_hash.startswith(config_hash)
        ]
        if not matches:
            raise LookupError(f"No configuration found with hash prefix {config_hash}")
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous hash prefix '{config_hash}'. "
                f"Matches multiple versions: {[version.version for version in matches]}"
            )
        return matches[0]

    def list_versions(self) -> list[ConfigVersion]:
        """Read all stored versions.

        Returns:
            The stored versions, newest first
        """
        versions = [self.get_by_version(path.stem) for path in self.versions_dir.glob("*.json")]
        return sorted(versions, key=lambda version: version.timestamp, reverse=True)

    def _path(self, version: str) -> Path:
        """Return the file of a version."""
        return self.versions_dir / f"{version}.json"
