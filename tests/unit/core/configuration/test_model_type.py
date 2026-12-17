"""A saved model config names its own class, and that class is the one loaded."""

import dataclasses
from typing import get_args

import dacite
import pytest
from tests.utils.config_examples import build_config, config_classes

from artifex.generative_models.core.configuration.backbone_config import (
    BackboneConfig,
)
from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument
from artifex.generative_models.core.configuration.flow_config import (
    CouplingNetworkConfig,
    IAFConfig,
    MAFConfig,
)
from artifex.generative_models.core.configuration.hyperparam_config import (
    Distribution,
    HyperparamSearchConfig,
    LogUniformDistribution,
)
from artifex.generative_models.core.configuration.model_creation import (
    materialize_model_creation_config,
    MODEL_CREATION_CONFIG_TYPES,
)


def _flow_config(config_class: type[MAFConfig] | type[IAFConfig]) -> MAFConfig | IAFConfig:
    """Build a small autoregressive flow config of the given class."""
    network = CouplingNetworkConfig(name="coupling", hidden_dims=(8, 8), activation="relu")
    return config_class(name="flow", coupling_network=network, input_dim=4)


def test_every_model_config_class_has_its_own_model_type() -> None:
    """No class is saved under the model type of its parent."""
    model_types = {
        field.default
        for config_class in MODEL_CREATION_CONFIG_TYPES
        for field in dataclasses.fields(config_class)
        if field.name == "model_type"
    }

    assert len(MODEL_CREATION_CONFIG_TYPES) > 30
    assert len(model_types) == len(MODEL_CREATION_CONFIG_TYPES)


@pytest.mark.parametrize("config_class", [MAFConfig, IAFConfig])
def test_classes_with_the_same_fields_load_as_themselves(
    config_class: type[MAFConfig] | type[IAFConfig],
) -> None:
    """The saved model type tells apart two classes their fields cannot."""
    config = _flow_config(config_class)

    loaded = materialize_model_creation_config(config.to_dict())

    assert type(loaded) is config_class
    assert loaded == config


@pytest.mark.parametrize("model_type", [None, "unknown"])
def test_a_config_without_a_known_model_type_is_refused(model_type: str | None) -> None:
    """The loader does not guess a class from the fields that happen to fit."""
    saved = _flow_config(MAFConfig).to_dict() | {"model_type": model_type}

    with pytest.raises(ValueError, match="needs a model_type"):
        materialize_model_creation_config(saved)


def test_a_class_refuses_a_file_saved_by_another() -> None:
    """Loading through the wrong class fails instead of changing the model."""
    with pytest.raises(dacite.WrongTypeError, match="model_type"):
        IAFConfig.from_dict(_flow_config(MAFConfig).to_dict())


@pytest.mark.parametrize(
    ("config_class", "tag"),
    [(config_class, "model_type") for config_class in MODEL_CREATION_CONFIG_TYPES]
    + [(config_class, "backbone_type") for config_class in get_args(BackboneConfig)]
    + [(config_class, "type") for config_class in get_args(Distribution)],
)
def test_the_tag_of_a_class_is_not_an_argument(config_class: type, tag: str) -> None:
    """A config cannot be built under the name of another class."""
    fields = {field.name: field for field in dataclasses.fields(config_class)}

    assert fields[tag].default
    assert not fields[tag].init


@pytest.mark.parametrize(
    "config_class", config_classes(), ids=lambda config_class: config_class.__name__
)
def test_a_subclass_without_slots_keeps_the_fixed_fields(
    config_class: type[ConfigDocument],
) -> None:
    """A project may extend a config with a plain frozen dataclass."""
    subclass = dataclasses.dataclass(frozen=True)(type("ProjectConfig", (config_class,), {}))
    config = build_config(subclass)

    assert config == build_config(subclass)
    assert config.to_dict() == build_config(config_class).to_dict()


def test_a_search_space_loads_the_distribution_its_type_names() -> None:
    """A log-uniform range does not come back as a uniform one."""
    search = HyperparamSearchConfig(
        search_space={"learning_rate": LogUniformDistribution(low=1e-5, high=1e-2)}
    )

    assert HyperparamSearchConfig.from_dict(search.to_dict()) == search


def test_a_distribution_without_a_type_is_refused() -> None:
    """Two distributions share the fields low and high, so the type has to be given."""
    with pytest.raises(ValueError, match="needs a type"):
        HyperparamSearchConfig.from_dict({"search_space": {"rate": {"low": 1e-5, "high": 1e-2}}})
