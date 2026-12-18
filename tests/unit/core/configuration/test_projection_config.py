"""Tests of the configs that project a sampler's clean-signal estimate."""

import dataclasses
import math
import pathlib

import pytest
from tests.utils.config_examples import build_config

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    DiffusionConfig,
    DynamicThresholdConfig,
    ScoreDiffusionConfig,
    StableDiffusionConfig,
    StaticThresholdConfig,
)
from artifex.generative_models.core.configuration.projection_config import (
    load_clean_estimate_projection,
)


@pytest.mark.parametrize(
    ("min_value", "max_value"), [(1.0, -1.0), (-math.inf, 1.0), (-1.0, math.nan)]
)
def test_a_static_threshold_refuses_an_interval_that_is_not_one(
    min_value: float, max_value: float
) -> None:
    """The bounds are finite and ordered."""
    with pytest.raises(ValueError, match="min_value"):
        StaticThresholdConfig(min_value=min_value, max_value=max_value)


def test_a_static_threshold_accepts_a_single_point() -> None:
    """Equal bounds project onto one value, as in the reference."""
    assert StaticThresholdConfig(min_value=0.5, max_value=0.5).max_value == 0.5


@pytest.mark.parametrize("percentile", [-0.1, 100.1, math.nan])
def test_a_dynamic_threshold_refuses_a_percentile_outside_0_to_100(percentile: float) -> None:
    """A percentile lies in [0, 100]."""
    with pytest.raises(ValueError, match="percentile"):
        DynamicThresholdConfig(percentile=percentile)


@pytest.mark.parametrize(
    "projection",
    [StaticThresholdConfig(min_value=-1.0, max_value=1.0), DynamicThresholdConfig(percentile=95.0)],
    ids=lambda projection: projection.projection_type,
)
def test_a_saved_projection_loads_as_the_class_its_tag_names(
    projection: StaticThresholdConfig | DynamicThresholdConfig,
) -> None:
    """The tag in the saved dictionary selects the class."""
    assert load_clean_estimate_projection(projection.to_dict()) == projection


def test_an_unknown_projection_tag_is_refused() -> None:
    """A tag no class carries fails when loading, not when sampling."""
    with pytest.raises(ValueError, match="projection_type"):
        load_clean_estimate_projection({"projection_type": "unknown", "percentile": 95.0})


@pytest.mark.parametrize(
    "projection",
    [StaticThresholdConfig(min_value=-1.0, max_value=1.0), DynamicThresholdConfig(percentile=95.0)],
    ids=lambda projection: projection.projection_type,
)
@pytest.mark.parametrize(
    "config_class",
    [DDIMConfig, ScoreDiffusionConfig, StableDiffusionConfig],
    ids=lambda config_class: config_class.__name__,
)
def test_a_diffusion_config_with_a_projection_survives_a_dictionary_and_a_yaml_file(
    config_class: type[DiffusionConfig],
    projection: StaticThresholdConfig | DynamicThresholdConfig,
    tmp_path: pathlib.Path,
) -> None:
    """The saved projection loads back as the class its tag names, inside its model config."""
    config = dataclasses.replace(build_config(config_class), x0_projection=projection)
    path = tmp_path / "config.yaml"
    config.to_yaml(path)

    from_dictionary = config_class.from_dict(config.to_dict())
    from_file = config_class.from_yaml(path)

    assert from_dictionary == config
    assert from_file == config
    assert type(from_file.x0_projection) is type(projection)
