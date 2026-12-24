"""Sampling, reconstruction and latent walks run the networks in inference mode."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    BetaVAEConfig,
    ConditionalVAEConfig,
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
    VQVAEConfig,
)
from artifex.generative_models.models.vae import BetaVAE, ConditionalVAE, VAE, VQVAE


_FEATURES = 12
_LATENT = 4
_LABELS = jnp.array([0, 1, 2])
# An MLP normalises every layer but its last, so batch normalisation needs two layers.
_NETWORKS = {
    "encoder": EncoderConfig(
        name="encoder",
        input_shape=(_FEATURES,),
        latent_dim=_LATENT,
        hidden_dims=(16, 16),
        activation="relu",
        use_batch_norm=True,
    ),
    "decoder": DecoderConfig(
        name="decoder",
        output_shape=(_FEATURES,),
        latent_dim=_LATENT,
        hidden_dims=(16, 16),
        activation="relu",
        batch_norm=True,
    ),
}
_BUILDERS: dict[str, Callable[[nnx.Rngs], VAE]] = {
    "vae": lambda rngs: VAE(VAEConfig(name="m", **_NETWORKS), rngs=rngs),
    "beta": lambda rngs: BetaVAE(BetaVAEConfig(name="m", **_NETWORKS), rngs=rngs),
    "conditional": lambda rngs: ConditionalVAE(
        ConditionalVAEConfig(name="m", num_classes=3, **_NETWORKS), rngs=rngs
    ),
    "vq": lambda rngs: VQVAE(
        VQVAEConfig(name="m", num_embeddings=8, embedding_dim=_LATENT, **_NETWORKS), rngs=rngs
    ),
}


def _inputs() -> jax.Array:
    return jax.random.uniform(jax.random.key(1), (3, _FEATURES))


def _reconstruct(model: VAE, x: jax.Array) -> jax.Array:
    if isinstance(model, ConditionalVAE):
        return model.reconstruct(x, y=_LABELS, deterministic=True)
    return model.reconstruct(x, deterministic=True)


_CALLS: dict[str, Callable[[VAE, jax.Array], jax.Array]] = {
    "sample": lambda model, _: model.sample(3, rngs=nnx.Rngs(sample=7)),
    "generate": lambda model, _: model.generate(3, rngs=nnx.Rngs(sample=7)),
    "reconstruct": _reconstruct,
    "interpolate": lambda model, x: model.interpolate(x[:1], x[1:2], steps=3),
    "latent_traversal": lambda model, x: model.latent_traversal(x[:1], dim=0, steps=3),
}
_CASES = [
    (family, call)
    for family in _BUILDERS
    for call in _CALLS
    # The walks have no labels to give the conditional networks.
    if not (family == "conditional" and call in ("interpolate", "latent_traversal"))
]


def _trained(family: str) -> VAE:
    """A model whose running statistics have moved away from their initial values."""
    model = _BUILDERS[family](nnx.Rngs(params=0, sample=1))
    for seed in range(3):
        batch = 3.0 * jax.random.uniform(jax.random.key(seed), (32, _FEATURES))
        if family == "vq":
            model(batch)
        else:
            model(batch, rngs=nnx.Rngs(sample=seed))
    return model


@pytest.mark.parametrize(("family", "call"), _CASES)
def test_result_does_not_depend_on_the_mode(family: str, call: str) -> None:
    """A model fresh from training gives what the same model gives after ``eval()``."""
    training, evaluation = _trained(family), _trained(family)
    evaluation.eval()

    assert jnp.array_equal(_CALLS[call](training, _inputs()), _CALLS[call](evaluation, _inputs()))


@pytest.mark.parametrize(("family", "call"), _CASES)
def test_running_statistics_and_mode_stay(family: str, call: str) -> None:
    """Looking at a model changes neither its statistics nor the mode it trains in."""
    model = _trained(family)
    before = jax.tree.map(jnp.copy, nnx.state(model, nnx.BatchStat))

    _CALLS[call](model, _inputs())

    after = nnx.state(model, nnx.BatchStat)
    assert jax.tree.leaves(before)
    assert jax.tree.all(jax.tree.map(jnp.array_equal, before, after))
    modes = [
        module.use_running_average
        for _, module in nnx.iter_graph(model)
        if isinstance(module, nnx.BatchNorm)
    ]
    assert modes and not any(modes)


@pytest.mark.parametrize("call", ["interpolate", "latent_traversal"])
def test_walks_draw_no_random_key(call: str) -> None:
    """The walks use the means, store no RNG state, and repeat identically."""
    model = _BUILDERS["vae"](nnx.Rngs(0))
    assert not hasattr(model, "rngs")

    first = _CALLS[call](model, _inputs())
    second = _CALLS[call](model, _inputs())

    assert bool(jnp.array_equal(first, second))


@pytest.mark.parametrize("call", ["interpolate", "latent_traversal"])
def test_walks_transform(call: str) -> None:
    """The walks compile, map and differentiate with the model closed over or passed in."""
    model = _trained("vae")
    x = _inputs()

    def walk(x: jax.Array) -> jax.Array:
        return _CALLS[call](model, x)

    eager = walk(x)
    compiled = nnx.jit(_CALLS[call])(model, x)
    mapped = jax.vmap(walk)(jnp.stack([x, x]))
    gradient = jax.grad(lambda x: walk(x).sum())(x)

    assert compiled.shape == eager.shape
    assert mapped.shape == (2, *eager.shape)
    assert jnp.isfinite(gradient).all()
    assert jnp.any(gradient[0] != 0)
