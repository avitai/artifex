"""A second draw from a model of the same structure reuses the compiled sampling loop."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    DDIMConfig,
    DDPMConfig,
    NoiseScheduleConfig,
    ScoreDiffusionConfig,
)
from artifex.generative_models.core.noise_schedule import karras_sigmas
from artifex.generative_models.core.sampling import ClassifierFreeGuidance
from artifex.generative_models.models.diffusion.consistency import (
    ConsistencyConfig,
    ConsistencyModel,
)
from artifex.generative_models.models.diffusion.ddim import DDIMModel
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.diffusion.score import ScoreDiffusionModel
from tests.utils.repeat_draws import (
    assert_a_draw_reads_the_weights_of_its_own_model,
    assert_a_new_guidance_scale_compiles_nothing,
    assert_a_second_draw_compiles_nothing,
    Build,
    Draw,
)


FEATURES = 4


class _Denoiser(nnx.Module):
    """A small time-conditioned network on vectors of ``FEATURES`` values."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.inputs = nnx.Linear(FEATURES, 8, rngs=rngs)
        self.time = nnx.Linear(1, 8, rngs=rngs)
        self.condition = nnx.Linear(FEATURES, 8, rngs=rngs)
        self.outputs = nnx.Linear(8, FEATURES, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        del kwargs
        hidden = self.inputs(x) + self.time(timesteps.astype(x.dtype)[:, None])
        if conditioning is not None:
            hidden = hidden + self.condition(conditioning)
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
_CONDITIONS = jnp.linspace(0.0, 1.0, 2 * FEATURES).reshape(2, FEATURES)


def _guided(scheduler: str) -> Callable[[Any, float], jax.Array]:
    def draw(model: Any, scale: float = 2.0) -> jax.Array:
        guidance = ClassifierFreeGuidance(
            unconditional_conditioning=jnp.zeros_like(_CONDITIONS), scale=scale
        )
        return model.sample(
            2,
            scheduler=scheduler,
            steps=3,
            rngs=nnx.Rngs(sample=1),
            conditioning=_CONDITIONS,
            guidance=guidance,
        )

    return draw


DRAWS: list[tuple[Build, Draw]] = [
    (_ddpm, lambda model: model.sample(2, rngs=nnx.Rngs(sample=1))),
    (_ddpm, lambda model: model.sample(2, scheduler="ddim", steps=3, rngs=nnx.Rngs(sample=1))),
    (_ddim, lambda model: model.sample(2, rngs=nnx.Rngs(sample=1))),
    (
        _ddim,
        lambda model: model.sample(
            2, steps=3, rngs=nnx.Rngs(sample=1), conditioning=jnp.ones((2, FEATURES))
        ),
    ),
    (_ddpm, _guided("ddpm")),
    (_ddpm, _guided("ddim")),
    (_ddim, _guided("ddim")),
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
    "ancestral-guided",
    "ddim-from-ddpm-guided",
    "ddim-guided",
    "ddim-inversion",
    "consistency-one-step",
    "consistency-multistep",
    "score",
    "score-trajectory",
]


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_second_draw_compiles_nothing(build: Build, draw: Draw) -> None:
    """A model of the same structure reuses the program and draws the same samples."""
    assert_a_second_draw_compiles_nothing(build, draw)


@pytest.mark.parametrize(("build", "draw"), DRAWS, ids=IDS)
def test_a_draw_reads_the_weights_of_its_own_model(build: Build, draw: Draw) -> None:
    """Weights loaded into a model change its draw to that of the model they came from."""
    assert_a_draw_reads_the_weights_of_its_own_model(build, draw)


@pytest.mark.parametrize(
    ("build", "scheduler"), [(_ddpm, "ddpm"), (_ddpm, "ddim"), (_ddim, "ddim")]
)
def test_a_new_guidance_scale_compiles_nothing(build: Build, scheduler: str) -> None:
    """The guidance scale is traced, so a draw at a new scale reuses the program."""
    assert_a_new_guidance_scale_compiles_nothing(build, _guided(scheduler))
