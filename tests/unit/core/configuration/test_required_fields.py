"""Every config builds from its required fields alone, and survives being saved.

A field whose default the class itself refuses is a required field declared as optional: the type
checker accepts the call that leaves it out, and readers of the field have to handle a value that
never occurs.
"""

import pathlib

import pytest
from tests.utils.config_examples import build_config, config_classes

from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument


every_config_class = pytest.mark.parametrize(
    "config_class", config_classes(), ids=lambda config_class: config_class.__name__
)


def test_the_package_defines_config_classes() -> None:
    """The tests below run over the classes the package defines, not over an empty list."""
    assert len(config_classes()) > 100


@every_config_class
def test_a_config_builds_from_its_required_fields(config_class: type[ConfigDocument]) -> None:
    """No field that has a default is refused when it is left at that default."""
    assert isinstance(build_config(config_class), config_class)


@every_config_class
def test_a_config_survives_a_dictionary(config_class: type[ConfigDocument]) -> None:
    """The dictionary form holds everything that is needed to rebuild the config."""
    config = build_config(config_class)

    loaded = config_class.from_dict(config.to_dict())

    assert type(loaded) is config_class
    assert loaded == config


@every_config_class
def test_a_config_survives_a_yaml_file(
    config_class: type[ConfigDocument], tmp_path: pathlib.Path
) -> None:
    """The file holds everything that is needed to rebuild the config."""
    config = build_config(config_class)
    path = tmp_path / "config.yaml"
    config.to_yaml(path)

    loaded = config_class.from_yaml(path)

    assert type(loaded) is config_class
    assert loaded == config
