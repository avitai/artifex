"""Scoring and sampling run in inference mode and leave the model's own mode alone."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy.base import EnergyBasedModel, MLPEnergyFunction
from artifex.generative_models.models.energy.ebm import EBM


def _model() -> EnergyBasedModel:
    """Build a small energy model with dropout."""
    energy_fn = MLPEnergyFunction([4], input_dim=3, dropout_rate=0.5, rngs=nnx.Rngs(0))
    return EnergyBasedModel(energy_fn, rngs=nnx.Rngs(1))


@pytest.mark.parametrize("is_evaluating", [True, False])
def test_scoring_and_generating_keep_the_mode(is_evaluating: bool) -> None:
    """A model in evaluation stays there, and a model in training keeps its dropout."""
    model = _model()
    if is_evaluating:
        model.eval()

    model.score(jnp.ones((2, 3)))
    assert model.energy_fn.layers[0].dropout.deterministic is is_evaluating
    model.generate(2, shape=(3,), n_steps=2, rngs=nnx.Rngs(sample=2))
    assert model.energy_fn.layers[0].dropout.deterministic is is_evaluating


@pytest.mark.parametrize("is_evaluating", [True, False])
def test_a_training_step_keeps_the_mode(is_evaluating: bool) -> None:
    """The chains run in inference mode and the loss runs in the model's own mode."""
    config = EBMConfig(
        name="model",
        input_dim=3,
        energy_network=EnergyNetworkConfig(
            name="network", hidden_dims=(4,), activation="gelu", dropout_rate=0.5
        ),
        mcmc=MCMCConfig(name="chains", n_steps=2),
        sample_buffer=SampleBufferConfig(name="buffer", capacity=8),
    )
    model = EBM(config, rngs=nnx.Rngs(0))
    if is_evaluating:
        model.eval()

    model.train_step({"data": jnp.ones((2, 3))}, rngs=nnx.Rngs(2))

    assert model.energy_fn.layers[0].dropout.deterministic is is_evaluating


def test_the_score_is_the_gradient_without_dropout() -> None:
    """A model in training scores as it does in evaluation."""
    model = _model()
    x = jax.random.normal(jax.random.key(3), (2, 3))

    training = model.score(x)
    model.eval()

    np.testing.assert_array_equal(training, model.score(x))
