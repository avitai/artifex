"""A saved config is plain data that loads back as the same config."""

import pathlib

import pytest
import yaml

from artifex.generative_models.core.configuration.base_dataclass import BaseConfig, ConfigDocument
from artifex.generative_models.core.configuration.data_config import DataConfig
from artifex.generative_models.core.configuration.distributed_config import (
    DistributedBackend,
    DistributedConfig,
)
from artifex.generative_models.core.configuration.hyperparam_config import (
    HyperparamSearchConfig,
    SearchType,
)
from artifex.generative_models.core.configuration.management.versioning import ConfigVersionRegistry
from artifex.generative_models.core.configuration.modality_config import (
    AudioModalityConfig,
    AudioRepresentation,
)


@pytest.mark.parametrize(
    "config",
    [
        AudioModalityConfig(representation=AudioRepresentation.MEL_SPECTROGRAM),
        DistributedConfig(name="distributed", backend=DistributedBackend.GLOO),
        HyperparamSearchConfig(search_type=SearchType.GRID),
    ],
    ids=lambda config: type(config).__name__,
)
def test_a_config_with_an_enum_loads_back(config: ConfigDocument, tmp_path: pathlib.Path) -> None:
    """An enum is written as its value, which the loader turns back into the enum."""
    path = tmp_path / "config.yaml"

    config.to_yaml(path)

    assert type(config).from_yaml(path) == config


def test_a_value_yaml_cannot_hold_is_refused_when_saving(tmp_path: pathlib.Path) -> None:
    """A file that could not be loaded again is never reported as saved."""
    config = BaseConfig(name="config", metadata={"callback": object()})

    with pytest.raises(yaml.representer.RepresenterError):
        config.to_yaml(tmp_path / "config.yaml")


def test_a_refused_save_keeps_the_file_that_was_there(tmp_path: pathlib.Path) -> None:
    """The text is built before the file is opened, so a failure does not empty it."""
    path = tmp_path / "config.yaml"
    saved = BaseConfig(name="config")
    saved.to_yaml(path)

    with pytest.raises(yaml.representer.RepresenterError):
        BaseConfig(name="config", metadata={"callback": object()}).to_yaml(path)

    assert BaseConfig.from_yaml(path) == saved


@pytest.mark.parametrize(
    "config",
    [
        AudioModalityConfig(representation=AudioRepresentation.STFT),
        DataConfig(name="data", dataset_name="digits", data_dir=pathlib.Path("data")),
    ],
    ids=lambda config: type(config).__name__,
)
def test_the_version_registry_stores_enums_and_paths(
    config: ConfigDocument, tmp_path: pathlib.Path
) -> None:
    """A registered config loads back as the config that was registered."""
    registry = ConfigVersionRegistry(tmp_path)

    version = registry.register(config).version

    assert type(config).from_dict(registry.get_by_version(version).config) == config
