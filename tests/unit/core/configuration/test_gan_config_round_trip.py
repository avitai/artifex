"""Every GAN config is equal to itself after being saved and loaded."""

import pytest

from artifex.generative_models.core.configuration.gan_config import (
    ConditionalGANConfig,
    CycleGANConfig,
    DCGANConfig,
    GANConfig,
    LSGANConfig,
    WGANConfig,
)
from artifex.generative_models.core.configuration.model_creation import (
    materialize_model_creation_config,
)
from artifex.generative_models.core.configuration.network_configs import (
    ConditionalDiscriminatorConfig,
    ConditionalGeneratorConfig,
    ConditionalParams,
    ConvDiscriminatorConfig,
    ConvGeneratorConfig,
    CycleGANGeneratorConfig,
    DiscriminatorConfig,
    GeneratorConfig,
    PatchGANDiscriminatorConfig,
)


_IMAGE = (32, 32, 3)
_NETWORK = {"hidden_dims": (16, 8), "activation": "relu"}


def _generator(config_class: type[GeneratorConfig], **fields: object) -> GeneratorConfig:
    """Build a small generator config of the given class."""
    return config_class(name="generator", latent_dim=4, output_shape=_IMAGE, **_NETWORK, **fields)


def _discriminator(
    config_class: type[DiscriminatorConfig], **fields: object
) -> DiscriminatorConfig:
    """Build a small discriminator config of the given class."""
    return config_class(name="discriminator", input_shape=_IMAGE, **_NETWORK, **fields)


def _conditional_gan() -> ConditionalGANConfig:
    """Build a conditional GAN config with ten classes."""
    conditional = ConditionalParams(num_classes=10)
    return ConditionalGANConfig(
        name="conditional",
        generator=_generator(ConditionalGeneratorConfig, conditional=conditional),
        discriminator=_discriminator(ConditionalDiscriminatorConfig, conditional=conditional),
    )


def _cycle_gan() -> CycleGANConfig:
    """Build a CycleGAN config with its two generators and two discriminators."""
    return CycleGANConfig(
        name="cycle",
        generator={
            name: _generator(CycleGANGeneratorConfig, input_shape=_IMAGE)
            for name in ("a_to_b", "b_to_a")
        },
        discriminator={
            name: _discriminator(PatchGANDiscriminatorConfig) for name in ("disc_a", "disc_b")
        },
        input_shape_a=_IMAGE,
        input_shape_b=_IMAGE,
    )


@pytest.mark.parametrize(
    "config",
    [
        GANConfig(
            name="gan",
            generator=_generator(GeneratorConfig),
            discriminator=_discriminator(DiscriminatorConfig),
        ),
        *(
            config_class(
                name="convolutional",
                generator=_generator(ConvGeneratorConfig),
                discriminator=_discriminator(ConvDiscriminatorConfig),
            )
            for config_class in (DCGANConfig, LSGANConfig, WGANConfig)
        ),
        _conditional_gan(),
        _cycle_gan(),
    ],
    ids=lambda config: type(config).__name__,
)
def test_gan_config_survives_a_round_trip(config: GANConfig) -> None:
    """Loading the saved config gives back an equal config, networks included."""
    assert materialize_model_creation_config(config.to_dict()) == config


def test_dcgan_config_refuses_networks_its_model_cannot_build() -> None:
    """A dense generator is refused by the config, not later by the model."""
    with pytest.raises(TypeError, match="ConvGeneratorConfig"):
        DCGANConfig(
            name="dcgan",
            generator=_generator(GeneratorConfig),
            discriminator=_discriminator(ConvDiscriminatorConfig),
        )
