"""A second chain on an energy model of the same structure reuses the program."""

import jax
import pytest
from flax import nnx
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.models.energy.base import EnergyBasedModel, MLPEnergyFunction
from tests.utils.repeat_draws import (
    assert_a_draw_reads_the_weights_of_its_own_model,
    assert_a_second_draw_compiles_nothing,
    Build,
    Draw,
)


def _model(seed: int) -> EnergyBasedModel:
    energy_fn = MLPEnergyFunction([4], input_dim=3, rngs=nnx.Rngs(seed))
    return EnergyBasedModel(energy_fn, rngs=nnx.Rngs(seed + 1))


def _generate(**options: float) -> Draw:
    def draw(model: EnergyBasedModel) -> jax.Array:
        return model.generate(2, shape=(3,), n_steps=3, rngs=nnx.Rngs(sample=1), **options)

    return draw


DRAWS: list[tuple[Build, Draw]] = [
    (_model, _generate()),
    (_model, _generate(step_size=0.2, temperature=2.0, grad_clip=1.0)),
]
IDS = ["configured", "options"]


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_second_draw_compiles_nothing(build: Build, draw: Draw) -> None:
    """A model of the same structure reuses the program and draws the same samples."""
    assert_a_second_draw_compiles_nothing(build, draw)


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_draw_reads_the_weights_of_its_own_model(build: Build, draw: Draw) -> None:
    """Weights loaded into a model change its draw to that of the model they came from."""
    assert_a_draw_reads_the_weights_of_its_own_model(build, draw)


def test_another_step_size_compiles_nothing() -> None:
    """The chain's step size, noise, temperature and clip are values, not part of the program."""
    model = _model(0)
    _generate(step_size=0.1)(model)
    with expect_compiles(0):
        _generate(step_size=0.3, noise_scale=0.02, temperature=3.0, grad_clip=0.5)(model)
