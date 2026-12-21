"""Typed frozen dataclass configuration foundations for Artifex.

This module defines the shared typed-document and runtime-config foundations
used across Artifex. It is built around frozen dataclasses, which are:
- JAX-native (no metaclasses, fully immutable)
- JIT-safe (frozen=True + tuples)
- Simpler (Python stdlib, no magic)
- Proven in production JAX codebases

Key Design Decisions:
1. All config documents are frozen dataclasses (immutable)
2. All sequence fields use tuples (not lists)
3. Validation happens in __post_init__ (fail-fast)
4. dacite handles dict → dataclass conversion with type checking
"""

import dataclasses
import datetime
import enum
from pathlib import Path
from typing import Any, TypeVar

import yaml
from dacite import Config as DaciteConfig, from_dict as dacite_from_dict


def _path_type_hook(value: Any) -> Path:
    """Convert string to Path for dacite."""
    if isinstance(value, str):
        return Path(value)
    return value


def to_plain_data(value: Any) -> Any:
    """Turn a config into the lists, mappings and scalars that YAML and JSON can hold.

    Args:
        value: A config, or any value found inside one

    Returns:
        The same content, with an enum written as its value, and a path or a date as its text

    Raises:
        TypeError: If it holds a function, such as a schedule.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_plain_data(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: to_plain_data(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_plain_data(item) for item in value]
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path | datetime.date):
        return str(value)
    if callable(value):
        raise TypeError(f"{value!r} has no plain form: set it in code")
    return value


TConfigDocument = TypeVar("TConfigDocument", bound="ConfigDocument")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ConfigDocument:
    """Serialization and YAML helpers for typed config documents.

    This base provides the typed-document mechanics shared by both named
    runtime configs and retained reference-template documents.
    """

    def __post_init__(self) -> None:
        """Set the fields that hold one fixed value per class.

        A dataclass leaves such a field to the class attribute of the same name. A subclass
        without slots has none, because the slot of its parent takes that name.
        """
        for field in dataclasses.fields(self):
            if not field.init and field.default is not dataclasses.MISSING:
                object.__setattr__(self, field.name, field.default)

    @classmethod
    def from_dict(cls: type[TConfigDocument], config_dict: dict[str, Any]) -> TConfigDocument:
        """Create a typed config document from a dictionary using dacite."""
        return dacite_from_dict(
            data_class=cls,
            data=config_dict,
            config=DaciteConfig(
                strict=True,
                check_types=True,
                cast=[tuple, enum.Enum],
                type_hooks={Path: _path_type_hook},
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert this typed config document to a dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_yaml(cls: type[TConfigDocument], path: Path | str) -> TConfigDocument:
        """Load a typed config document from YAML."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))

    def to_yaml(self, path: Path | str) -> None:
        """Save a typed config document to YAML."""
        text = yaml.safe_dump(to_plain_data(self), default_flow_style=False, sort_keys=False)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class BaseConfig(ConfigDocument):
    """Base configuration for named runtime configs.

    This provides:
    - Immutable configuration (frozen=True)
    - Common runtime metadata fields
    - Type-safe conversion inherited from ConfigDocument
    - Validation in __post_init__

    Attributes:
        name: Unique name for this configuration
        description: Human-readable description
        tags: Tuple of tags for categorization (immutable!)
        metadata: Non-functional metadata for experiment tracking
    """

    # Core fields - only 'name' is required
    name: str
    description: str = ""
    tags: tuple[str, ...] = ()  # Tuple, not list! (immutable)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        """Validate base configuration.

        This runs automatically after __init__.
        Raises ValueError if validation fails (fail-fast).
        """
        super(BaseConfig, self).__post_init__()
        # Validate name is non-empty
        name = self.name.strip() if isinstance(self.name, str) else self.name
        if not name:
            raise ValueError("name must be non-empty")


def load_by_tag(
    config_dict: dict[str, Any], tag: str, config_classes: tuple[type[TConfigDocument], ...]
) -> TConfigDocument:
    """Load a saved config as the class its tag names.

    A tag is a field that holds one fixed value per class, so a saved config says which class wrote
    it. Trying the classes until one accepts the fields would pick the wrong one whenever two of
    them have the same fields.

    Args:
        config_dict: The saved config, including its tag
        tag: Name of the tag field
        config_classes: The classes the config may have

    Returns:
        The config, as the class whose tag it carries

    Raises:
        ValueError: If the tag is missing or belongs to none of the classes
    """
    classes_by_tag = {
        field.default: config_class
        for config_class in config_classes
        for field in dataclasses.fields(config_class)
        if field.name == tag
    }
    if config_dict.get(tag) not in classes_by_tag:
        raise ValueError(
            f"the config needs a {tag} out of {sorted(map(str, classes_by_tag))}, "
            f"got {config_dict.get(tag)!r}"
        )
    return classes_by_tag[config_dict[tag]].from_dict(config_dict)
