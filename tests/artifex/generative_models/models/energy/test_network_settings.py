"""Every setting of an energy network's configuration reaches the network it builds."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy.base import EnergyBasedModel
from artifex.generative_models.models.energy.blocks import (
    conv_block,
    EnergyBlockOptions,
)
from artifex.generative_models.models.energy.builder import create_energy_function
from artifex.generative_models.models.energy.ebm import DeepEBM


_IMAGE = (8, 8, 2)
_INPUTS = {"mlp": (4, 6), "cnn": (4, *_IMAGE), "deep": (4, *_IMAGE)}


def _images_or_rows(network: str) -> jax.Array:
    return jax.random.normal(jax.random.key(1), _INPUTS[network])


def _energy_function(network: str, **settings: object) -> nnx.Module:
    """Build an MLP, a CNN or the deep CNN of ``DeepEBM`` from a configuration."""
    config = EnergyNetworkConfig(
        name="network",
        network_type="mlp" if network == "mlp" else "cnn",
        hidden_dims=(8, 12, 12),
        **{"activation": "silu", **settings},
    )
    if network == "deep":
        return DeepEBM(
            DeepEBMConfig(
                name="model",
                input_shape=_IMAGE,
                energy_network=config,
                mcmc=MCMCConfig(name="chains"),
                sample_buffer=SampleBufferConfig(name="buffer", capacity=8),
            ),
            rngs=nnx.Rngs(0),
        ).energy_fn
    return create_energy_function(config, input_dim=6, input_channels=2, rngs=nnx.Rngs(0))


def _has(module: nnx.Module, kind: type) -> bool:
    return any(isinstance(node, kind) for _, node in nnx.iter_graph(module))


networks = pytest.mark.parametrize("network", sorted(_INPUTS))


@networks
def test_batch_norm_builds_batch_normalization(network: str) -> None:
    """``batch_norm`` normalizes every hidden layer over the batch, and replaces group norm."""
    assert not _has(_energy_function(network), nnx.BatchNorm)

    normalized = _energy_function(network, batch_norm=True)

    assert _has(normalized, nnx.BatchNorm)
    assert not _has(normalized, nnx.GroupNorm)


@networks
def test_dropout_follows_the_keys_of_the_call(network: str) -> None:
    """``dropout_rate`` drops activations in training, and none in evaluation."""
    energy_fn = _energy_function(network, dropout_rate=0.5)
    x = _images_or_rows(network)

    first = energy_fn(x, rngs=nnx.Rngs(dropout=1))

    np.testing.assert_array_equal(first, energy_fn(x, rngs=nnx.Rngs(dropout=1)))
    assert not np.array_equal(first, energy_fn(x, rngs=nnx.Rngs(dropout=2)))
    energy_fn.eval()
    np.testing.assert_array_equal(energy_fn(x), _energy_function(network)(x))


@networks
def test_residual_layers_pass_their_input_on(network: str) -> None:
    """With ``use_residual`` the energy still depends on the input when every layer returns zero."""
    energy_fn = _energy_function(network, use_residual=True)
    plain = _energy_function(network)
    for module in (energy_fn, plain):
        for layer in module.layers:
            layer.linear.kernel[...] = jnp.zeros_like(layer.linear.kernel[...])
    x = _images_or_rows(network)

    assert np.unique(np.asarray(energy_fn(x))).size > 1
    assert np.unique(np.asarray(plain(x))).size == 1


@networks
def test_without_bias_no_linear_map_has_one(network: str) -> None:
    """``use_bias`` covers the hidden layers, their projections and the head."""
    energy_fn = _energy_function(network, use_bias=False, use_residual=True)

    maps = [
        node for _, node in nnx.iter_graph(energy_fn) if isinstance(node, nnx.Linear | nnx.Conv)
    ]

    assert maps
    assert all(node.bias is None for node in maps)


@networks
def test_the_activation_is_the_configured_one(network: str) -> None:
    """``activation`` is used by every network."""
    x = _images_or_rows(network)

    silu, relu = (_energy_function(network, activation=name)(x) for name in ("silu", "relu"))

    assert not np.array_equal(silu, relu)


@networks
def test_the_score_of_a_sample_ignores_its_batch(network: str) -> None:
    """The score of a batch-normalized model in training mode uses the running statistics."""
    model = EnergyBasedModel(_energy_function(network, batch_norm=True), rngs=nnx.Rngs(0))
    x = _images_or_rows(network)

    scores = model.score(x)

    assert np.any(scores[0])
    np.testing.assert_array_equal(scores[0], model.score(x.at[1:].multiply(3.0))[0])


@pytest.mark.parametrize("network_type", ["cnn", "mlp"])
def test_a_model_trains_with_every_setting(network_type: str) -> None:
    """A training step of ``DeepEBM`` has a finite loss and finite gradients."""
    config = DeepEBMConfig(
        name="model",
        input_shape=_IMAGE,
        energy_network=EnergyNetworkConfig(
            name="network",
            network_type=network_type,
            hidden_dims=(8, 12),
            activation="silu",
            dropout_rate=0.5,
            batch_norm=True,
            use_residual=True,
        ),
        mcmc=MCMCConfig(name="chains", n_steps=2),
        sample_buffer=SampleBufferConfig(name="buffer", capacity=8),
    )
    model = DeepEBM(config, rngs=nnx.Rngs(0))
    x = _images_or_rows("deep")

    metrics = model.train_step({"data": x}, rngs=nnx.Rngs(dropout=1, noise=2, sample=3))
    gradients = nnx.grad(lambda m: jnp.mean(m.energy(x, rngs=nnx.Rngs(dropout=1))))(model)

    assert jnp.isfinite(metrics["total_loss"])
    leaves = jax.tree.leaves(gradients)
    assert leaves
    assert all(jnp.isfinite(leaf).all() for leaf in leaves)


def test_a_deep_ebm_accepts_a_fully_connected_network() -> None:
    """``DeepEBM`` flattens its images for an ``mlp`` network."""
    config = DeepEBMConfig(
        name="model",
        input_shape=_IMAGE,
        energy_network=EnergyNetworkConfig(
            name="network", network_type="mlp", hidden_dims=(8,), activation="silu"
        ),
        mcmc=MCMCConfig(name="chains"),
        sample_buffer=SampleBufferConfig(name="buffer", capacity=8),
    )

    energies = DeepEBM(config, rngs=nnx.Rngs(0)).energy(_images_or_rows("deep"))

    assert energies.shape == (4,)


@pytest.mark.parametrize(
    ("features", "stride", "is_projected"),
    [((4, 4), 1, False), ((4, 6), 1, True), ((4, 4), 2, True)],
)
def test_the_shortcut_is_projected_only_where_shapes_differ(
    features: tuple[int, int], stride: int, is_projected: bool
) -> None:
    """A shortcut between equal shapes is the input itself; else a 1x1 convolution maps it."""
    options = EnergyBlockOptions(use_residual=True, norm="group")

    block = conv_block(features, options, stride=stride, rngs=nnx.Rngs(0))

    assert (block.projection is not None) is is_projected
    assert block(jnp.ones((2, 8, 8, 4))).shape == (2, 8 // stride, 8 // stride, features[1])
