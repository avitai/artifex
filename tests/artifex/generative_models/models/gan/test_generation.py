"""Every GAN generates with its networks in inference mode."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import (
    ConditionalDiscriminatorConfig,
    ConditionalGANConfig,
    ConditionalGeneratorConfig,
    ConditionalParams,
    ConvDiscriminatorConfig,
    ConvGeneratorConfig,
    CycleGANConfig,
    CycleGANGeneratorConfig,
    DCGANConfig,
    DiscriminatorConfig,
    GANConfig,
    GeneratorConfig,
    PatchGANDiscriminatorConfig,
    WGANConfig,
)
from artifex.generative_models.models.gan import ConditionalGAN, CycleGAN, DCGAN, GAN, WGAN


type _Model = GAN | WGAN | ConditionalGAN | CycleGAN

_LATENT, _CLASSES = 4, 3
_IMAGE = (3, 8, 8)
_PHOTO = (8, 8, 3)
_LABELS = jnp.array([0, 1, 2])
_PHOTOS = jax.random.normal(jax.random.key(7), (3, *_PHOTO))
# The DCGAN generator normalises neither its first hidden layer nor its last.
_HIDDEN = {"hidden_dims": (8, 6, 4), "activation": "relu"}
_GENERATOR = {**_HIDDEN, "name": "generator", "latent_dim": _LATENT, "batch_norm": True}
_CONDITION = ConditionalParams(num_classes=_CLASSES, embedding_dim=4)


def _convolutional() -> dict[str, ConvGeneratorConfig | ConvDiscriminatorConfig]:
    return {
        "generator": ConvGeneratorConfig(output_shape=_IMAGE, **_GENERATOR),
        "discriminator": ConvDiscriminatorConfig(name="critic", input_shape=_IMAGE, **_HIDDEN),
    }


def _dense_gan(rngs: nnx.Rngs, dropout_rate: float = 0.0) -> GAN:
    config = GANConfig(
        name="gan",
        generator=GeneratorConfig(output_shape=(1, 6), dropout_rate=dropout_rate, **_GENERATOR),
        discriminator=DiscriminatorConfig(name="critic", input_shape=(1, 6), **_HIDDEN),
    )
    return GAN(config, rngs=rngs)


def _conditional_gan(rngs: nnx.Rngs) -> ConditionalGAN:
    config = ConditionalGANConfig(
        name="gan",
        generator=ConditionalGeneratorConfig(
            output_shape=_IMAGE, conditional=_CONDITION, **_GENERATOR
        ),
        discriminator=ConditionalDiscriminatorConfig(
            name="critic", input_shape=_IMAGE, conditional=_CONDITION, **_HIDDEN
        ),
    )
    return ConditionalGAN(config, rngs=rngs)


def _cycle_gan(rngs: nnx.Rngs) -> CycleGAN:
    translator = CycleGANGeneratorConfig(
        input_shape=_PHOTO, output_shape=_PHOTO, n_residual_blocks=1, **_GENERATOR
    )
    critic = PatchGANDiscriminatorConfig(name="critic", input_shape=_PHOTO, **_HIDDEN)
    config = CycleGANConfig(
        name="gan",
        input_shape_a=_PHOTO,
        input_shape_b=_PHOTO,
        generator={"a_to_b": translator, "b_to_a": translator},
        discriminator={"disc_a": critic, "disc_b": critic},
    )
    return CycleGAN(config, rngs=rngs)


_BUILDERS: dict[str, Callable[[nnx.Rngs], _Model]] = {
    "dense": _dense_gan,
    "dcgan": lambda rngs: DCGAN(DCGANConfig(name="gan", **_convolutional()), rngs=rngs),
    "wgan": lambda rngs: WGAN(WGANConfig(name="gan", **_convolutional()), rngs=rngs),
    "conditional": _conditional_gan,
    "cycle": _cycle_gan,
}
_DRAWS: dict[str, Callable[[_Model, nnx.Rngs], jax.Array]] = {
    "dense": lambda model, rngs: model.generate(3, rngs=rngs),
    "dcgan": lambda model, rngs: model.generate(3, rngs=rngs),
    "wgan": lambda model, rngs: model.generate(3, rngs=rngs),
    "conditional": lambda model, rngs: model.generate(3, labels=_LABELS, rngs=rngs),
}
_CALLS: dict[str, tuple[str, Callable[[_Model], jax.Array]]] = {
    **{
        family: (family, lambda model, draw=draw: draw(model, nnx.Rngs(sample=3)))
        for family, draw in _DRAWS.items()
    },
    "cycle a to b": ("cycle", lambda model: model.generate(input_images=_PHOTOS)),
    "cycle b to a": (
        "cycle",
        lambda model: model.generate(input_images=_PHOTOS, domain="b_to_a"),
    ),
}


def _statistics(model: _Model) -> nnx.State:
    return jax.tree.map(jnp.copy, nnx.state(model, nnx.BatchStat))


def _train_statistics(model: _Model) -> None:
    """Move the running statistics away from their initial values."""
    for seed in range(3):
        key = jax.random.key(seed)
        if isinstance(model, CycleGAN):
            photos = 3.0 * jax.random.uniform(key, (8, *_PHOTO))
            model.generator_a_to_b(photos)
            model.generator_b_to_a(photos)
            continue
        latents = 3.0 * jax.random.uniform(key, (8, _LATENT))
        if isinstance(model, ConditionalGAN):
            model.generator(latents, jax.nn.one_hot(jnp.arange(8) % _CLASSES, _CLASSES))
        else:
            model.generator(latents)


def _trained(family: str) -> _Model:
    model = _BUILDERS[family](nnx.Rngs(params=0, dropout=1, sample=2))
    initial = _statistics(model)
    _train_statistics(model)
    assert not jax.tree.all(jax.tree.map(jnp.array_equal, initial, _statistics(model)))
    return model


@pytest.mark.parametrize("case", _CALLS)
def test_result_does_not_depend_on_the_mode(case: str) -> None:
    """A model fresh from training gives what the same model gives after ``eval()``."""
    family, call = _CALLS[case]
    training, evaluation = _trained(family), _trained(family)
    evaluation.eval()

    assert jnp.array_equal(call(training), call(evaluation))


@pytest.mark.parametrize("case", _CALLS)
def test_running_statistics_and_mode_stay(case: str) -> None:
    """Looking at samples changes neither the statistics nor the mode a model trains in."""
    family, call = _CALLS[case]
    model = _trained(family)
    before = _statistics(model)

    call(model)

    assert jax.tree.all(jax.tree.map(jnp.array_equal, before, _statistics(model)))
    modes = [
        module.use_running_average
        for _, module in nnx.iter_graph(model)
        if isinstance(module, nnx.BatchNorm)
    ]
    assert modes and not any(modes)


@pytest.mark.parametrize("family", _DRAWS)
def test_compiled_generation_moves_on_in_the_callers_stream(family: str) -> None:
    """Compiled calls draw as eager ones do, and advance the stream they are given."""
    draw = _DRAWS[family]
    model, streams = _trained(family), nnx.Rngs(sample=5)
    compiled = nnx.jit(draw)

    first, second = compiled(model, streams), compiled(model, streams)

    assert jnp.array_equal(first, compiled(model, nnx.Rngs(sample=5)))
    # XLA whole-graph fusion may differ by ~1 ULP from eager op dispatch across CPU ISAs.
    assert_forward_error(
        first,
        draw(model, nnx.Rngs(sample=5)),
        condition=1.0,
        what=f"{family} compiled vs eager generation",
    )
    assert not jnp.array_equal(first, second)


def test_generation_needs_no_dropout_stream() -> None:
    """A generator with dropout drops nothing when it generates, so it takes no key for it."""
    model = _dense_gan(nnx.Rngs(params=0, sample=2), dropout_rate=0.5)

    assert model.generate(3, rngs=nnx.Rngs(sample=3)).shape == (3, 6)


@pytest.mark.parametrize("family", _DRAWS)
def test_the_callers_stream_decides_the_samples(family: str) -> None:
    """Equal streams give equal samples, whatever the model has drawn before."""
    draw, model = _DRAWS[family], _trained(family)

    first = draw(model, nnx.Rngs(sample=5))
    draw(model, nnx.Rngs(sample=9))

    assert jnp.array_equal(first, draw(model, nnx.Rngs(sample=5)))
    assert not jnp.array_equal(first, draw(model, nnx.Rngs(sample=6)))


@pytest.mark.parametrize("family", ["dense", "dcgan", "wgan", "conditional"])
def test_generation_takes_its_streams_from_the_caller(family: str) -> None:
    """A call without streams raises: the model has none of its own to draw from."""
    with pytest.raises(TypeError, match="rngs"):
        _trained(family).generate(3)


def test_translation_draws_inputs_only_from_the_callers_stream() -> None:
    """CycleGAN needs streams only when it draws the images it translates."""
    model = _trained("cycle")

    assert model.generate(input_images=_PHOTOS).shape == _PHOTOS.shape
    with pytest.raises(ValueError, match="rngs"):
        model.generate(3)
    drawn = model.generate(3, rngs=nnx.Rngs(sample=5))
    assert jnp.array_equal(drawn, model.generate(3, rngs=nnx.Rngs(sample=5)))


def test_random_labels_have_a_key_of_their_own() -> None:
    """The labels come from the draw after the one of the latents."""
    model = _trained("conditional")
    stream = nnx.Rngs(sample=5)
    stream.sample()
    labels = jax.random.randint(stream.sample(), (8,), 0, _CLASSES)

    samples = model.generate(8, rngs=nnx.Rngs(sample=5))

    assert jnp.array_equal(samples, model.generate(8, labels=labels, rngs=nnx.Rngs(sample=5)))


@pytest.mark.parametrize("option", ["truncation", "batch_size"])
@pytest.mark.parametrize("family", _BUILDERS)
def test_an_unknown_option_is_refused(family: str, option: str) -> None:
    """A misspelled option raises and is not ignored; the count is ``n_samples`` only."""
    model = _BUILDERS[family](nnx.Rngs(params=0, sample=2))

    with pytest.raises(TypeError, match=option):
        model.generate(3, rngs=nnx.Rngs(sample=3), **{option: 3})
