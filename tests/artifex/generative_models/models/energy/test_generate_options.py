"""The keywords of an energy model's ``generate`` reach its sampler."""

import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.models.energy.base import EnergyBasedModel, MLPEnergyFunction


def _model() -> EnergyBasedModel:
    """Build a small energy model."""
    return EnergyBasedModel(MLPEnergyFunction([4], input_dim=3, rngs=nnx.Rngs(0)), rngs=nnx.Rngs(1))


def _draw(model: EnergyBasedModel, seed: int, **options: float) -> np.ndarray:
    """Draw two samples from short chains."""
    return np.asarray(model.generate(2, shape=(3,), n_steps=2, rngs=nnx.Rngs(seed), **options))


def test_the_caller_chooses_the_samples() -> None:
    """The caller's keys decide the samples, and the model's own streams are not read."""
    model = _model()

    first = _draw(model, 5)

    np.testing.assert_array_equal(first, _draw(model, 5))
    assert not np.array_equal(first, _draw(model, 6))


@pytest.mark.parametrize(
    "option", [{"step_size": 0.1}, {"noise_scale": 0.1}, {"temperature": 50.0}, {"grad_clip": 1e-4}]
)
def test_an_option_of_the_sampler_changes_the_samples(option: dict[str, float]) -> None:
    """Each option of the Langevin sampler reaches it."""
    model = _model()

    assert not np.array_equal(_draw(model, 5), _draw(model, 5, **option))


def test_an_unknown_option_raises() -> None:
    """A misspelled option is an error."""
    with pytest.raises(TypeError, match="steps_size"):
        _draw(_model(), 5, steps_size=0.1)
