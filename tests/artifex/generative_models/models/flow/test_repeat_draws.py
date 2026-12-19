"""A second integration with a flow-matching model of the same structure reuses the program."""

from typing import Literal

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.flow_config import FlowMatchingConfig
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.models.flow.flow_matching import (
    FlowLogProbConfig,
    FlowMatchingModel,
)
from tests.utils.repeat_draws import (
    assert_a_draw_reads_the_weights_of_its_own_model,
    assert_a_new_guidance_scale_compiles_nothing,
    assert_a_second_draw_compiles_nothing,
    Build,
    Draw,
)


FEATURES = 4
CONDITIONS = 3


class _Velocity(nnx.Module):
    """A small conditional network on vectors of ``FEATURES`` values."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.inputs = nnx.Linear(FEATURES, 8, rngs=rngs)
        self.time = nnx.Linear(1, 8, rngs=rngs)
        self.condition = nnx.Linear(CONDITIONS, 8, rngs=rngs)
        self.outputs = nnx.Linear(8, FEATURES, rngs=rngs)

    def __call__(
        self, x: jax.Array, t: jax.Array, *, conditioning: jax.Array | None = None
    ) -> jax.Array:
        hidden = self.inputs(x) + self.time(t[:, None])
        if conditioning is not None:
            hidden = hidden + self.condition(conditioning)
        return self.outputs(nnx.silu(hidden))


def _flow(prediction_type: Literal["velocity", "x_start", "noise"]) -> Build:
    def build(seed: int) -> FlowMatchingModel:
        config = FlowMatchingConfig(
            name="flow",
            input_shape=(FEATURES,),
            solver="rk4",
            num_steps=3,
            prediction_type=prediction_type,
        )
        return FlowMatchingModel(config, _Velocity(rngs=nnx.Rngs(seed)))

    return build


_DATA = jnp.linspace(-1.0, 1.0, 2 * FEATURES).reshape(2, FEATURES)
_CONDITIONS = jnp.linspace(0.0, 1.0, 2 * CONDITIONS).reshape(2, CONDITIONS)


def _guided(model: FlowMatchingModel, scale: float = 2.0) -> jax.Array:
    return model.sample(
        2,
        rngs=nnx.Rngs(sample=1),
        conditioning=_CONDITIONS,
        guidance=ClassifierFreeGuidance(
            unconditional_conditioning=jnp.zeros_like(_CONDITIONS), scale=scale
        ),
    )


def _sample(model: FlowMatchingModel) -> jax.Array:
    return model.sample(2, rngs=nnx.Rngs(sample=1))


DRAWS: list[tuple[Build, Draw]] = [
    (_flow("velocity"), _sample),
    (_flow("x_start"), _sample),
    (_flow("noise"), _sample),
    (_flow("velocity"), _guided),
    (_flow("noise"), lambda model: model.integrate(_DATA, reverse=True)),
    (_flow("velocity"), lambda model: model.log_prob(_DATA, config=FlowLogProbConfig())),
    (
        _flow("x_start"),
        lambda model: model.log_prob(
            _DATA, rngs=nnx.Rngs(sample=2), config=FlowLogProbConfig(hutchinson_samples=2)
        ),
    ),
]
IDS = [
    "velocity",
    "x-start",
    "noise",
    "guided",
    "reverse",
    "log-density",
    "log-density-estimated",
]


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_second_draw_compiles_nothing(build: Build, draw: Draw) -> None:
    """A model of the same structure reuses the program and integrates to the same values."""
    assert_a_second_draw_compiles_nothing(build, draw)


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_draw_reads_the_weights_of_its_own_model(build: Build, draw: Draw) -> None:
    """Weights loaded into a model change its integration to that of their model."""
    assert_a_draw_reads_the_weights_of_its_own_model(build, draw)


def test_a_new_guidance_scale_compiles_nothing() -> None:
    """The guidance scale is traced, so a draw at a new scale reuses the program."""
    assert_a_new_guidance_scale_compiles_nothing(_flow("velocity"), _guided)
