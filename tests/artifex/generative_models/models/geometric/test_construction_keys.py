"""Construction draws parameters from the caller's ``params`` stream, and from nothing else.

Dropout takes its key at call time, so no layer reads a ``dropout`` stream while a model is
built. A model built from ``nnx.Rngs(params=key)`` therefore holds the same parameters as one
built from ``nnx.Rngs(params=key, dropout=other)``, and each parameter draw advances the stream
the caller passed.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.geometric_config import (
    GraphConfig,
    GraphNetworkConfig,
    PointCloudConfig,
    PointCloudNetworkConfig,
)
from artifex.generative_models.models.geometric import GraphModel, PointCloudModel


def _graph(rngs: nnx.Rngs) -> nnx.Module:
    network = GraphNetworkConfig(
        name="graph",
        hidden_dims=(8,),
        activation="silu",
        node_features_dim=4,
        edge_features_dim=8,
        num_layers=2,
    )
    config = GraphConfig(name="graph", network=network, max_nodes=6, dropout_rate=0.5)
    return GraphModel(config, rngs=rngs)


def _point_cloud(rngs: nnx.Rngs) -> nnx.Module:
    network = PointCloudNetworkConfig(
        name="point_cloud",
        hidden_dims=(8,),
        activation="silu",
        embed_dim=8,
        num_heads=2,
        num_layers=2,
        dropout_rate=0.5,
    )
    config = PointCloudConfig(name="point_cloud", num_points=6, network=network)
    return PointCloudModel(config, rngs=rngs)


BUILDERS = {"GraphModel": _graph, "PointCloudModel": _point_cloud}


def _parameters(module: nnx.Module) -> list[np.ndarray]:
    return [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(module, nnx.Param))]


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_a_dropout_stream_does_not_change_the_parameters(
    build: Callable[[nnx.Rngs], nnx.Module],
) -> None:
    key = jax.random.key(0)
    alone = _parameters(build(nnx.Rngs(params=key)))
    beside_dropout = _parameters(build(nnx.Rngs(params=key, dropout=jax.random.key(1))))

    assert len(alone) == len(beside_dropout) > 0
    for one, other in zip(alone, beside_dropout, strict=True):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_every_parameter_draw_advances_the_caller_s_stream(
    build: Callable[[nnx.Rngs], nnx.Module],
) -> None:
    rngs = nnx.Rngs(params=jax.random.key(0))
    build(rngs)

    # A model with two blocks draws many keys; one draw would mean the stream was replaced.
    assert int(rngs.params.count[...]) > 1
