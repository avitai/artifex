"""The ready-made energy models take a fixed set of settings and apply each of them."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.models.energy.ebm import (
    create_cifar_ebm,
    create_mnist_ebm,
    create_simple_ebm,
    EBM,
)


_DEFAULTS = {
    "mnist": {
        "energy_network.hidden_dims": (16, 32, 64),
        "energy_network.activation": "silu",
        "energy_network.use_residual": False,
        "energy_network.dropout_rate": 0.0,
        "mcmc.n_steps": 60,
        "mcmc.step_size": 0.01,
        "mcmc.noise_scale": 0.005,
        "sample_buffer.capacity": 4096,
        "sample_buffer.reinit_prob": 0.05,
        "alpha": 0.01,
    },
    "cifar": {
        "energy_network.hidden_dims": (32, 64, 128, 256),
        "energy_network.activation": "silu",
        "energy_network.use_residual": True,
        "energy_network.dropout_rate": 0.0,
        "mcmc.n_steps": 100,
        "mcmc.step_size": 0.005,
        "mcmc.noise_scale": 0.001,
        "sample_buffer.capacity": 8192,
        "sample_buffer.reinit_prob": 0.05,
        "alpha": 0.001,
    },
    "simple": {
        "energy_network.hidden_dims": (128, 128, 64),
        "energy_network.activation": "gelu",
        "energy_network.use_residual": False,
        "energy_network.dropout_rate": 0.0,
        "mcmc.n_steps": 60,
        "mcmc.step_size": 0.01,
        "mcmc.noise_scale": 0.005,
        "sample_buffer.capacity": 2048,
        "sample_buffer.reinit_prob": 0.05,
        "alpha": 0.01,
    },
}
_OVERRIDES = {
    "hidden_dims": ("energy_network.hidden_dims", (8,)),
    "activation": ("energy_network.activation", "relu"),
    "use_residual": ("energy_network.use_residual", None),
    "dropout_rate": ("energy_network.dropout_rate", 0.25),
    "mcmc_steps": ("mcmc.n_steps", 7),
    "step_size": ("mcmc.step_size", 0.03),
    "noise_scale": ("mcmc.noise_scale", 0.07),
    "sample_buffer_capacity": ("sample_buffer.capacity", 33),
    "reinit_prob": ("sample_buffer.reinit_prob", 0.5),
    "alpha": ("alpha", 0.2),
}


def _simple(*, rngs: nnx.Rngs, **overrides: object) -> EBM:
    return create_simple_ebm(6, rngs=rngs, **overrides)


_FACTORIES = {"mnist": create_mnist_ebm, "cifar": create_cifar_ebm, "simple": _simple}
factories = pytest.mark.parametrize("name", sorted(_FACTORIES))


def _settings(model: EBM, names: list[str]) -> dict[str, object]:
    """Read settings such as ``mcmc.n_steps`` from the configuration of a model."""
    found = {}
    for name in names:
        value = model.config
        for part in name.split("."):
            value = getattr(value, part)
        found[name] = value
    return found


@factories
def test_the_defaults_of_each_model(name: str) -> None:
    """Dropout is off unless the caller asks for it."""
    expected = _DEFAULTS[name]

    model = _FACTORIES[name](rngs=nnx.Rngs(0))

    assert _settings(model, list(expected)) == expected


@factories
def test_every_setting_replaces_one_value_of_the_configuration(name: str) -> None:
    """Each setting changes its own value and no other."""
    defaults = _DEFAULTS[name]
    small = {"hidden_dims": (8,)}
    for setting, (path, changed) in _OVERRIDES.items():
        value = not defaults[path] if changed is None else changed

        model = _FACTORIES[name](rngs=nnx.Rngs(0), **{**small, setting: value})

        expected = {**defaults, "energy_network.hidden_dims": (8,), path: value}
        assert _settings(model, list(defaults)) == expected, setting


@factories
@pytest.mark.parametrize("unknown", ["use_spectral_norm", "n_steps", "hidden_dim"])
def test_an_unknown_setting_is_an_error(name: str, unknown: str) -> None:
    """A misspelled setting is named in the error instead of being ignored."""
    factory: Callable[..., EBM] = _FACTORIES[name]

    with pytest.raises(TypeError, match=rf"create_{name}_ebm.*{unknown}"):
        factory(rngs=nnx.Rngs(0), **{unknown: 1})


def test_the_simple_model_trains_without_dropout_keys() -> None:
    """A training step needs only a batch and sampling/noise keys (no dropout stream)."""
    model = _simple(rngs=nnx.Rngs(0), hidden_dims=(8,), mcmc_steps=2)

    metrics = model.train_step(
        {"data": jax.random.normal(jax.random.key(0), (4, 6))},
        rngs=nnx.Rngs(noise=1, sample=2),
    )

    assert jnp.isfinite(metrics["total_loss"])
