"""Example configs, built from the fields each config class requires."""

import dataclasses
import importlib
import pkgutil
import types
from typing import Any, get_args, get_origin, get_type_hints, Union

from artifex.generative_models.core import configuration
from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument


_BY_NAME: dict[str, Any] = {
    "activation": "relu",
    "optimizer_type": "adam",
    "scheduler_type": "constant",
    "hidden_dims": (8, 8),
}
_BY_TYPE: dict[type, Any] = {int: 4, float: 0.1, str: "example"}
# The names a config looks up in its mappings of networks
_NETWORK_NAMES = {"generator": ("a_to_b", "b_to_a"), "discriminator": ("disc_a", "disc_b")}


def config_classes() -> list[type[ConfigDocument]]:
    """Return every config class the configuration package defines, by name."""
    classes: dict[str, type[ConfigDocument]] = {}
    for module_info in pkgutil.iter_modules(configuration.__path__, f"{configuration.__name__}."):
        module = importlib.import_module(module_info.name)
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, ConfigDocument):
                classes[value.__qualname__] = value
    return [classes[name] for name in sorted(classes)]


def build_config(config_class: type[ConfigDocument]) -> ConfigDocument:
    """Build a config from its required fields alone.

    Args:
        config_class: The class to build

    Returns:
        A config that gives a value only to the fields without a default
    """
    hints = get_type_hints(config_class)
    return config_class(
        **{
            field.name: _example(field.name, hints[field.name])
            for field in dataclasses.fields(config_class)
            if field.init
            and field.default is dataclasses.MISSING
            and field.default_factory is dataclasses.MISSING
        }
    )


def _example(name: str, annotation: Any) -> Any:
    """Return a valid value for a field of this name and type."""
    if name in _BY_NAME:
        return _BY_NAME[name]
    if annotation in _BY_TYPE:
        return _BY_TYPE[annotation]
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin in (Union, types.UnionType):
        return _example(name, arguments[0])
    if origin is tuple:
        return (4, 4, 4) if int in arguments else ("example",)
    if origin is dict:
        return {key: _example(key, arguments[1]) for key in _NETWORK_NAMES[name]}
    return build_config(annotation)
