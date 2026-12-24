"""Every discriminator scores with logits, which the adversarial losses take."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    ConditionalDiscriminatorConfig,
    ConditionalGANConfig,
    ConditionalGeneratorConfig,
    ConditionalParams,
    ConvDiscriminatorConfig,
    ConvGeneratorConfig,
    DCGANConfig,
    DiscriminatorConfig,
    GANConfig,
    GeneratorConfig,
)
from artifex.generative_models.core.losses import adversarial
from artifex.generative_models.models.gan import ConditionalGAN, DCGAN, GAN


_IMAGE = (3, 8, 8)
_HIDDEN = {"hidden_dims": (8, 4), "activation": "relu"}
_GENERATOR = {**_HIDDEN, "name": "generator", "latent_dim": 4}
_CONDITION = ConditionalParams(num_classes=3, embedding_dim=4)
# A score at which the discriminator is certain that a sample is generated.
_CERTAIN = -30.0


def _dense_gan(rngs: nnx.Rngs) -> GAN:
    config = GANConfig(
        name="gan",
        generator=GeneratorConfig(output_shape=(1, *_IMAGE), **_GENERATOR),
        discriminator=DiscriminatorConfig(name="critic", input_shape=(1, *_IMAGE), **_HIDDEN),
    )
    return GAN(config, rngs=rngs)


def _dcgan(rngs: nnx.Rngs) -> DCGAN:
    config = DCGANConfig(
        name="gan",
        generator=ConvGeneratorConfig(output_shape=_IMAGE, **_GENERATOR),
        discriminator=ConvDiscriminatorConfig(name="critic", input_shape=_IMAGE, **_HIDDEN),
    )
    return DCGAN(config, rngs=rngs)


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


def _build(build: Callable[[nnx.Rngs], nnx.Module]) -> nnx.Module:
    return build(nnx.Rngs(params=0, dropout=1, sample=2))


def _largest(gradients: nnx.State) -> float:
    return max(float(jnp.max(jnp.abs(leaf))) for leaf in jax.tree.leaves(gradients))


@pytest.mark.parametrize(
    ("build", "output_layer"),
    [(_dense_gan, "output_layer"), (_dcgan, "final_linear")],
)
def test_the_score_is_the_output_of_the_last_layer(
    build: Callable[[nnx.Rngs], GAN], output_layer: str
) -> None:
    """Moving the bias of the last layer moves the score by the same amount."""
    model = _build(build)
    layer = getattr(model.discriminator, output_layer)
    layer.kernel[...] = jnp.zeros_like(layer.kernel[...])
    layer.bias[...] = jnp.full_like(layer.bias[...], _CERTAIN)

    scores = model.discriminator(jax.random.normal(jax.random.key(3), (5, *_IMAGE)))

    assert jnp.array_equal(scores, jnp.full((5, 1), _CERTAIN))


@pytest.mark.parametrize(
    ("build", "output_layer"),
    [(_dense_gan, "output_layer"), (_dcgan, "final_linear")],
)
def test_the_generator_learns_from_a_certain_discriminator(
    build: Callable[[nnx.Rngs], GAN], output_layer: str
) -> None:
    """A rejected batch still gives the generator a gradient."""
    model = _build(build)
    getattr(model.discriminator, output_layer).bias[...] = jnp.full((1,), _CERTAIN)
    real = jax.random.normal(jax.random.key(3), (5, *_IMAGE))

    @nnx.jit
    def gradient(model: GAN, real: jax.Array) -> nnx.State:
        return nnx.grad(
            lambda model: model.generator_objective(real, rngs=nnx.Rngs(sample=9))["total_loss"]
        )(model)

    assert _largest(gradient(model, real)["generator"]) > 0.0


def test_the_conditional_losses_are_the_vanilla_losses() -> None:
    """The conditional GAN uses the shared losses on its discriminator's scores."""
    model = _build(_conditional_gan)
    real = jax.random.normal(jax.random.key(3), (3, *_IMAGE))
    fake = jax.random.normal(jax.random.key(4), (3, *_IMAGE))
    labels = jax.nn.one_hot(jnp.arange(3), 3)
    model.discriminator.output_conv.bias[...] = jnp.full((1,), _CERTAIN)
    real_scores = model.discriminator(real, labels)
    fake_scores = model.discriminator(fake, labels)

    assert jnp.array_equal(
        model.discriminator_loss(real, fake, labels, labels),
        adversarial.vanilla_discriminator_loss(real_scores, fake_scores),
    )
    assert jnp.array_equal(
        model.generator_loss(fake, labels), adversarial.vanilla_generator_loss(fake_scores)
    )
