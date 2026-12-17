"""Energy models and their chains draw only from keys the caller gives them."""

import inspect
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from artifex.generative_models.models.energy import (
    CNNEnergyFunction,
    EnergyBasedModel,
    EnergyFunction,
    improved_langevin_dynamics,
    langevin_dynamics,
    MLPEnergyFunction,
    persistent_contrastive_divergence,
    SampleBuffer,
)
from artifex.generative_models.models.energy.mcmc import langevin_dynamics_with_trajectory


def _energy(x: jax.Array) -> jax.Array:
    return jnp.sum(x**2, axis=-1)


def _persistent(energy_fn: Callable, start: jax.Array, n_steps: int, **key: object) -> jax.Array:
    """Run the persistent chains with the arguments of the other chain functions."""
    buffer = SampleBuffer(start.shape[1:], capacity=8)
    return persistent_contrastive_divergence(energy_fn, start, buffer, n_mcmc_steps=n_steps, **key)[
        1
    ]


def _trajectory(energy_fn: Callable, start: jax.Array, n_steps: int, **key: object) -> jax.Array:
    """Return the final samples of the recorded chain."""
    return langevin_dynamics_with_trajectory(energy_fn, start, n_steps, **key)[0]


_CHAINS = {
    "plain": langevin_dynamics,
    "trajectory": _trajectory,
    "improved": improved_langevin_dynamics,
    "persistent": _persistent,
}
chains = pytest.mark.parametrize("name", sorted(_CHAINS))


@chains
def test_a_chain_without_a_key_is_an_error(name: str) -> None:
    """A forgotten key is reported instead of giving the same samples every time."""
    with pytest.raises(TypeError, match="key"):
        _CHAINS[name](_energy, jnp.zeros((2, 3)), 2)


@chains
@pytest.mark.parametrize("wrong", [None, 0])
def test_a_chain_refuses_what_is_not_a_key(name: str, wrong: object) -> None:
    """Neither ``None`` nor a seed stands in for a key."""
    with pytest.raises(TypeError, match="key"):
        _CHAINS[name](_energy, jnp.zeros((2, 3)), 2, key=wrong)


@chains
def test_the_key_decides_the_samples(name: str) -> None:
    """One key gives one result, compiled or not, and another key gives another."""
    run = _CHAINS[name]
    start = jnp.zeros((2, 3))

    first = np.asarray(run(_energy, start, 2, key=jax.random.key(0)))
    again = np.asarray(run(_energy, start, 2, key=jax.random.key(0)))
    other = np.asarray(run(_energy, start, 2, key=jax.random.key(1)))

    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_the_buffer_needs_a_key() -> None:
    """Starting points are drawn from the caller's key."""
    with pytest.raises(TypeError, match="key"):
        SampleBuffer((3,), capacity=8).sample_initial(2)


@pytest.mark.parametrize(
    "model_class", [EnergyFunction, EnergyBasedModel, MLPEnergyFunction, CNNEnergyFunction]
)
def test_a_model_is_built_from_the_callers_generators(model_class: type) -> None:
    """``rngs`` has no default, so weights are never drawn from a seed nobody chose."""
    rngs = inspect.signature(model_class.__init__).parameters["rngs"]

    assert rngs.kind is inspect.Parameter.KEYWORD_ONLY
    assert rngs.default is inspect.Parameter.empty
