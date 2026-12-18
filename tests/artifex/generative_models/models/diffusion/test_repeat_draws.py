"""A second draw from a model of the same structure reuses the compiled sampling loop."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    DDPMConfig,
    NoiseScheduleConfig,
    ScoreDiffusionConfig,
)
from artifex.generative_models.models.diffusion.consistency import (
    ConsistencyConfig,
    ConsistencyModel,
    karras_sigmas,
)
from artifex.generative_models.models.diffusion.ddim import DDIMModel
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.diffusion.score import ScoreDiffusionModel


FEATURES = 4


class _Denoiser(nnx.Module):
    """A small time-conditioned network on vectors of ``FEATURES`` values."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.inputs = nnx.Linear(FEATURES, 8, rngs=rngs)
        self.time = nnx.Linear(1, 8, rngs=rngs)
        self.outputs = nnx.Linear(8, FEATURES, rngs=rngs)

    def __call__(self, x: jax.Array, timesteps: jax.Array, **kwargs: Any) -> jax.Array:
        del kwargs
        hidden = self.inputs(x) + self.time(timesteps.astype(x.dtype)[:, None])
        return self.outputs(nnx.silu(hidden))


def _schedule() -> NoiseScheduleConfig:
    return NoiseScheduleConfig(
        name="schedule", schedule_type="linear", num_timesteps=6, beta_start=1e-4, beta_end=2e-2
    )


def _ddpm(seed: int) -> DDPMModel:
    config = DDPMConfig(
        name="ddpm", backbone=None, noise_schedule=_schedule(), input_shape=(FEATURES,)
    )
    rngs = nnx.Rngs(seed)
    return DDPMModel(config, rngs=rngs, backbone=_Denoiser(rngs=rngs))


def _ddim(seed: int) -> DDIMModel:
    config = DDIMConfig(
        name="ddim",
        backbone=None,
        noise_schedule=_schedule(),
        input_shape=(FEATURES,),
        eta=0.5,
        num_inference_steps=3,
    )
    rngs = nnx.Rngs(seed)
    return DDIMModel(config, rngs=rngs, backbone=_Denoiser(rngs=rngs))


def _consistency(seed: int) -> ConsistencyModel:
    return ConsistencyModel(_Denoiser(rngs=nnx.Rngs(seed)), ConsistencyConfig())


def _score(seed: int) -> ScoreDiffusionModel:
    config = ScoreDiffusionConfig(
        name="score",
        backbone=None,
        noise_schedule=_schedule(),
        input_shape=(FEATURES,),
        sigma_min=0.01,
        sigma_max=50.0,
    )
    rngs = nnx.Rngs(seed)
    return ScoreDiffusionModel(config, rngs=rngs, backbone=_Denoiser(rngs=rngs))


_SAMPLES = jnp.linspace(-1.0, 1.0, 2 * FEATURES).reshape(2, FEATURES)

DRAWS: list[tuple[Callable[[int], nnx.Module], Callable[[Any], jax.Array]]] = [
    (_ddpm, lambda model: model.sample(2, rngs=nnx.Rngs(sample=1))),
    (_ddpm, lambda model: model.sample(2, scheduler="ddim", steps=3, rngs=nnx.Rngs(sample=1))),
    (_ddim, lambda model: model.sample(2, rngs=nnx.Rngs(sample=1))),
    (
        _ddim,
        lambda model: model.ddim_sample(
            2, steps=3, rngs=nnx.Rngs(sample=1), conditioning=jnp.ones((2, FEATURES))
        ),
    ),
    (_ddim, lambda model: model.ddim_reverse(_SAMPLES, ddim_steps=3)),
    (_consistency, lambda model: model.sample(2, shape=(FEATURES,), key=jax.random.key(1))),
    (
        _consistency,
        lambda model: model.sample(
            2, shape=(FEATURES,), key=jax.random.key(1), sigmas=karras_sigmas(4)
        ),
    ),
    (_score, lambda model: model.sample(2, rngs=nnx.Rngs(sample=1, noise=2), num_steps=3)),
    (
        _score,
        lambda model: model.sample(
            2, rngs=nnx.Rngs(sample=1, noise=2), num_steps=3, return_trajectory=True
        ),
    ),
]
IDS = [
    "ancestral",
    "ddim-from-ddpm",
    "ddim",
    "ddim-conditioned",
    "ddim-inversion",
    "consistency-one-step",
    "consistency-multistep",
    "score",
    "score-trajectory",
]


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_second_draw_compiles_nothing(
    build: Callable[[int], nnx.Module], draw: Callable[[Any], jax.Array]
) -> None:
    """A model of the same structure reuses the program and draws the same samples."""
    model, twin = build(0), build(0)
    first = draw(model)
    with expect_compiles(0):
        second = draw(twin)
    assert jnp.array_equal(second, first)


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_draw_reads_the_weights_of_its_own_model(
    build: Callable[[int], nnx.Module], draw: Callable[[Any], jax.Array]
) -> None:
    """Weights loaded into a model change its draw to that of the model they came from."""
    model, other = build(0), build(7)
    before = draw(model)
    nnx.update(model, nnx.state(other, nnx.Param))
    after = draw(model)
    assert not jnp.array_equal(after, before)
    assert jnp.array_equal(after, draw(other))
