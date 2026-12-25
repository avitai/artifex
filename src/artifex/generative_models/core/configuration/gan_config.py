"""GAN configuration using frozen dataclasses.

This module provides GAN configuration classes using frozen dataclasses with
nested network configurations for true plug-and-play architecture.
"""

import dataclasses
from collections.abc import Mapping
from typing import Literal

from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import BaseConfig
from artifex.generative_models.core.configuration.network_configs import (
    ConditionalDiscriminatorConfig,
    ConditionalGeneratorConfig,
    ConvDiscriminatorConfig,
    ConvGeneratorConfig,
    CycleGANGeneratorConfig,
    DiscriminatorConfig,
    GeneratorConfig,
    PatchGANDiscriminatorConfig,
)
from artifex.generative_models.core.configuration.validation import (
    validate_non_negative_float,
    validate_positive_float,
)


def _validate_network(network: object, config_class: type[BaseConfig], field_name: str) -> None:
    """Refuse a network config of another class than the model builds.

    Args:
        network: The network config the field holds
        config_class: The class the model builds the network from
        field_name: The field, for the message

    Raises:
        TypeError: If the network config is of another class
    """
    if not isinstance(network, config_class):
        raise TypeError(
            f"{field_name} must be {config_class.__name__}, got {type(network).__name__}"
        )


def _validate_named_networks(
    networks: Mapping[str, object], config_class: type[BaseConfig], field_name: str
) -> None:
    """Refuse an empty mapping of networks, or one with a config of another class.

    Args:
        networks: The network configs by name
        config_class: The class the model builds each network from
        field_name: The field, for the message

    Raises:
        ValueError: If the mapping is empty
    """
    if not networks:
        raise ValueError(f"{field_name} dict cannot be empty")
    for name, network in networks.items():
        _validate_network(network, config_class, f"{field_name}['{name}']")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class GANConfig(BaseConfig):
    """Base configuration for GAN models with nested network configs.

    This is a frozen dataclass that provides immutable configuration for GANs
    with true plug-and-play architecture using nested GeneratorConfig and
    DiscriminatorConfig objects.

    Supports both single-generator/single-discriminator GANs (vanilla, WGAN, LSGAN, etc.)
    and multi-network GANs (CycleGAN with 2 generators + 2 discriminators).

    Attributes:
        name: Name of the configuration
        description: Optional description
        generator: Single GeneratorConfig OR dict of {name: GeneratorConfig}
            for multi-generator GANs
        discriminator: Single DiscriminatorConfig OR
            dict of {name: DiscriminatorConfig} for multi-discriminator GANs
        generator_lr: Generator learning rate (must be positive)
        discriminator_lr: Discriminator learning rate (must be positive)
        beta1: Adam beta1 parameter (must be in [0, 1))
        beta2: Adam beta2 parameter (must be in [0, 1))
        loss_type: Type of GAN loss (vanilla, wasserstein, least_squares, hinge)
        gradient_penalty_weight: Weight for gradient penalty (must be non-negative)
        tags: Tuple of string tags
        metadata: Dictionary of arbitrary metadata
        rngs_seeds: Dictionary mapping RNG stream names to seed values

    Example (Single GAN):
        config = GANConfig(
            name="vanilla_gan",
            generator=GeneratorConfig(...),
            discriminator=DiscriminatorConfig(...),
        )

    Example (Multi-network GAN like CycleGAN):
        config = CycleGANConfig(
            name="cyclegan",
            generator={
                "a_to_b": GeneratorConfig(...),
                "b_to_a": GeneratorConfig(...),
            },
            discriminator={
                "disc_a": DiscriminatorConfig(...),
                "disc_b": DiscriminatorConfig(...),
            },
        )
    """

    model_type: Literal["gan"] = dataclasses.field(default="gan", init=False)

    # Required nested network configurations - can be single or dict
    generator: GeneratorConfig | dict[str, GeneratorConfig]
    discriminator: DiscriminatorConfig | dict[str, DiscriminatorConfig]

    # Orchestration parameters with defaults
    generator_lr: float = 0.0002
    discriminator_lr: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    loss_type: str = "vanilla"
    gradient_penalty_weight: float = 0.0
    rngs_seeds: dict[str, int] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration after initialization.

        Raises:
            ValueError: If any validation fails
        """
        # Call parent validation first
        super(GANConfig, self).__post_init__()

        # One network, or several by name
        if isinstance(self.generator, dict):
            _validate_named_networks(self.generator, GeneratorConfig, "generator")
        else:
            _validate_network(self.generator, GeneratorConfig, "generator")
        if isinstance(self.discriminator, dict):
            _validate_named_networks(self.discriminator, DiscriminatorConfig, "discriminator")
        else:
            _validate_network(self.discriminator, DiscriminatorConfig, "discriminator")

        # Validate learning rates
        validate_positive_float(self.generator_lr, "generator_lr")
        validate_positive_float(self.discriminator_lr, "discriminator_lr")

        # Validate beta parameters (must be in [0, 1))
        if not (0.0 <= self.beta1 < 1.0):
            raise ValueError(f"beta1 must be in [0, 1), got {self.beta1}")
        if not (0.0 <= self.beta2 < 1.0):
            raise ValueError(f"beta2 must be in [0, 1), got {self.beta2}")

        # Validate gradient penalty weight
        validate_non_negative_float(self.gradient_penalty_weight, "gradient_penalty_weight")

        # Validate loss type
        valid_loss_types = {"vanilla", "wasserstein", "least_squares", "hinge"}
        if self.loss_type not in valid_loss_types:
            raise ValueError(f"loss_type must be one of {valid_loss_types}, got '{self.loss_type}'")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class WGANConfig(GANConfig):
    """Configuration for Wasserstein GAN (WGAN).

    Extends base GANConfig with WGAN-specific training parameters.
    Requires ConvGeneratorConfig and ConvDiscriminatorConfig since WGAN
    uses convolutional architecture.

    Attributes:
        critic_iterations: Number of critic updates per generator update (default: 5)
        use_gradient_penalty: Whether to use gradient penalty for WGAN-GP (default: True)

    Example:
        generator = ConvGeneratorConfig(
            name="wgan_generator",
            latent_dim=100,
            hidden_dims=(512, 256, 128, 64),
            output_shape=(3, 64, 64),
            activation="relu",
            batch_norm=True,
            kernel_size=(4, 4),
            stride=(2, 2),
            padding="SAME",
        )

        discriminator = ConvDiscriminatorConfig(
            name="wgan_critic",
            hidden_dims=(64, 128, 256, 512),
            input_shape=(3, 64, 64),
            activation="leaky_relu",
            kernel_size=(4, 4),
            stride=(2, 2),
            padding="SAME",
            use_instance_norm=True,
        )

        config = WGANConfig(
            name="wgan",
            generator=generator,
            discriminator=discriminator,
            critic_iterations=5,
            use_gradient_penalty=True,
        )
    """

    model_type: Literal["wgan"] = dataclasses.field(default="wgan", init=False)

    generator: ConvGeneratorConfig
    discriminator: ConvDiscriminatorConfig

    # WGAN-specific training parameters
    critic_iterations: int = 5
    use_gradient_penalty: bool = True

    # Override parent defaults for WGAN-specific values
    loss_type: str = "wasserstein"
    gradient_penalty_weight: float = 10.0
    generator_lr: float = 0.0001
    discriminator_lr: float = 0.0001
    beta1: float = 0.0
    beta2: float = 0.9

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Call parent validation first
        super(WGANConfig, self).__post_init__()

        _validate_network(self.generator, ConvGeneratorConfig, "generator")
        _validate_network(self.discriminator, ConvDiscriminatorConfig, "discriminator")

        # Validate WGAN-specific parameters
        object.__setattr__(
            self,
            "critic_iterations",
            validate_positive_int(self.critic_iterations, "critic_iterations"),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LSGANConfig(GANConfig):
    """Configuration for Least Squares GAN (LSGAN).

    Extends base GANConfig with LSGAN-specific loss parameters.
    Requires ConvGeneratorConfig and ConvDiscriminatorConfig since LSGAN
    uses convolutional architecture.

    Attributes:
        a: Target value for fake samples in discriminator loss (default: 0.0)
        b: Target value for real samples in discriminator loss (default: 1.0)
        c: Target value for fake samples in generator loss (default: 1.0)

    Note:
        Common LSGAN configurations:
        - Standard: a=0, b=1, c=1
        - Alternative: a=-1, b=1, c=0

    Example:
        generator = ConvGeneratorConfig(
            name="lsgan_generator",
            latent_dim=100,
            hidden_dims=(512, 256, 128, 64),
            output_shape=(3, 64, 64),
            activation="relu",
            batch_norm=True,
            kernel_size=(4, 4),
            stride=(2, 2),
            padding="SAME",
        )

        discriminator = ConvDiscriminatorConfig(
            name="lsgan_discriminator",
            hidden_dims=(64, 128, 256, 512),
            input_shape=(3, 64, 64),
            activation="leaky_relu",
            kernel_size=(4, 4),
            stride=(2, 2),
            padding="SAME",
        )

        config = LSGANConfig(
            name="lsgan",
            generator=generator,
            discriminator=discriminator,
            a=0.0,
            b=1.0,
            c=1.0,
        )
    """

    model_type: Literal["lsgan"] = dataclasses.field(default="lsgan", init=False)

    generator: ConvGeneratorConfig
    discriminator: ConvDiscriminatorConfig

    # LSGAN-specific loss parameters
    a: float = 0.0  # Target for fake samples in discriminator
    b: float = 1.0  # Target for real samples in discriminator
    c: float = 1.0  # Target for fake samples in generator

    # Override parent loss_type for LSGAN
    loss_type: str = "least_squares"

    # Note: a, b, c values are not validated as they can be any real numbers
    # according to the LSGAN paper

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Call parent validation first
        super(LSGANConfig, self).__post_init__()

        _validate_network(self.generator, ConvGeneratorConfig, "generator")
        _validate_network(self.discriminator, ConvDiscriminatorConfig, "discriminator")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalGANConfig(GANConfig):
    """Configuration for Conditional GAN.

    Extends base GANConfig for class-conditional generation. Uses composition pattern
    where conditional parameters (num_classes, embedding_dim) are embedded in the
    nested ConditionalGeneratorConfig and ConditionalDiscriminatorConfig via
    ConditionalParams.

    The generator and discriminator configs must be ConditionalGeneratorConfig and
    ConditionalDiscriminatorConfig respectively, which contain the conditional
    parameters via composition (config.conditional.num_classes, etc.).

    Example:
        # Create conditional params (reusable component)
        cond_params = ConditionalParams(num_classes=10, embedding_dim=50)

        generator = ConditionalGeneratorConfig(
            name="cgan_generator",
            latent_dim=100,
            hidden_dims=(512, 256, 128, 64),
            output_shape=(1, 28, 28),
            activation="relu",
            batch_norm=True,
            conditional=cond_params,  # Composition!
        )

        discriminator = ConditionalDiscriminatorConfig(
            name="cgan_discriminator",
            hidden_dims=(64, 128, 256, 512),
            input_shape=(1, 28, 28),
            activation="leaky_relu",
            conditional=cond_params,  # Same params for consistency
        )

        config = ConditionalGANConfig(
            name="conditional_gan",
            generator=generator,
            discriminator=discriminator,
        )
    """

    model_type: Literal["conditional_gan"] = dataclasses.field(
        default="conditional_gan", init=False
    )

    generator: ConditionalGeneratorConfig
    discriminator: ConditionalDiscriminatorConfig

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Call parent validation first
        super(ConditionalGANConfig, self).__post_init__()

        _validate_network(self.generator, ConditionalGeneratorConfig, "generator")
        _validate_network(self.discriminator, ConditionalDiscriminatorConfig, "discriminator")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class CycleGANConfig(GANConfig):
    """Configuration for CycleGAN (Cycle-Consistent Adversarial Networks).

    Extends base GANConfig for unpaired image-to-image translation with cycle consistency.

    CycleGAN requires exactly TWO generators and TWO discriminators:
    - Generator A→B: Translates from domain A to domain B
    - Generator B→A: Translates from domain B to domain A
    - Discriminator A: Distinguishes real/fake domain A images
    - Discriminator B: Distinguishes real/fake domain B images

    All architectural parameters (n_residual_blocks, activation, etc.) should be
    specified in the nested GeneratorConfig and DiscriminatorConfig objects.

    Attributes:
        generator: Dict with exactly 2 generators
            {"a_to_b": GeneratorConfig, "b_to_a": GeneratorConfig}
        discriminator: Dict with exactly 2 discriminators
            {"disc_a": DiscriminatorConfig, "disc_b": DiscriminatorConfig}
        input_shape_a: Shape of domain A images (height, width, channels)
        input_shape_b: Shape of domain B images (height, width, channels)
        lambda_cycle: Weight for cycle consistency loss (default: 10.0)
        lambda_identity: Weight for identity loss (default: 0.5)

    Example:
        config = CycleGANConfig(
            name="cyclegan_horse2zebra",
            generator={
                "a_to_b": CycleGANGeneratorConfig(
                    name="horse_to_zebra",
                    latent_dim=0,  # Not used for image-to-image
                    hidden_dims=(64, 128, 256),
                    output_shape=(256, 256, 3),
                    input_shape=(256, 256, 3),
                    n_residual_blocks=6,
                    activation="relu",
                ),
                "b_to_a": CycleGANGeneratorConfig(
                    name="zebra_to_horse",
                    latent_dim=0,  # Not used for image-to-image
                    hidden_dims=(64, 128, 256),
                    output_shape=(256, 256, 3),
                    input_shape=(256, 256, 3),
                    n_residual_blocks=6,
                    activation="relu",
                ),
            },
            discriminator={
                "disc_a": PatchGANDiscriminatorConfig(
                    name="horse_discriminator",
                    hidden_dims=(64, 128, 256, 512),
                    input_shape=(256, 256, 3),
                    activation="leaky_relu",
                ),
                "disc_b": PatchGANDiscriminatorConfig(
                    name="zebra_discriminator",
                    hidden_dims=(64, 128, 256, 512),
                    input_shape=(256, 256, 3),
                    activation="leaky_relu",
                ),
            },
            input_shape_a=(256, 256, 3),
            input_shape_b=(256, 256, 3),
            lambda_cycle=10.0,
            lambda_identity=0.5,
        )
    """

    model_type: Literal["cycle_gan"] = dataclasses.field(default="cycle_gan", init=False)

    generator: dict[str, CycleGANGeneratorConfig]
    discriminator: dict[str, PatchGANDiscriminatorConfig]

    # Domain shapes
    input_shape_a: tuple[int, int, int]
    input_shape_b: tuple[int, int, int]

    # CycleGAN-specific loss weights
    lambda_cycle: float = 10.0
    lambda_identity: float = 0.5

    def __post_init__(self) -> None:
        """Validate configuration after initialization.

        Raises:
            ValueError: If any validation fails
        """
        # Call parent validation
        super(CycleGANConfig, self).__post_init__()

        # CycleGAN MUST have dict of generators and discriminators
        if not isinstance(self.generator, dict):
            raise TypeError(
                "CycleGAN requires generator to be a dict with 2 generators "
                f"(a_to_b, b_to_a), got {type(self.generator).__name__}"
            )
        if not isinstance(self.discriminator, dict):
            raise TypeError(
                "CycleGAN requires discriminator to be a dict with 2 "
                f"discriminators (disc_a, disc_b), got {type(self.discriminator).__name__}"
            )

        # Validate exactly 2 generators
        if len(self.generator) != 2:
            raise ValueError(
                f"CycleGAN requires exactly 2 generators (a_to_b, b_to_a), "
                f"got {len(self.generator)}"
            )

        # Validate exactly 2 discriminators
        if len(self.discriminator) != 2:
            raise ValueError(
                f"CycleGAN requires exactly 2 discriminators (disc_a, disc_b), "
                f"got {len(self.discriminator)}"
            )

        _validate_named_networks(self.generator, CycleGANGeneratorConfig, "generator")
        _validate_named_networks(self.discriminator, PatchGANDiscriminatorConfig, "discriminator")

        # Validate input shapes
        if len(self.input_shape_a) != 3:
            raise ValueError(
                "input_shape_a must be a tuple of 3 positive integers (height, width, channels)"
            )
        if not all(dim > 0 for dim in self.input_shape_a):
            raise ValueError(
                "input_shape_a must be a tuple of 3 positive integers (height, width, channels)"
            )

        if len(self.input_shape_b) != 3:
            raise ValueError(
                "input_shape_b must be a tuple of 3 positive integers (height, width, channels)"
            )
        if not all(dim > 0 for dim in self.input_shape_b):
            raise ValueError(
                "input_shape_b must be a tuple of 3 positive integers (height, width, channels)"
            )

        # Validate loss weights
        validate_non_negative_float(self.lambda_cycle, "lambda_cycle")
        validate_non_negative_float(self.lambda_identity, "lambda_identity")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DCGANConfig(GANConfig):
    """Configuration for Deep Convolutional GAN (DCGAN).

    Extends base GANConfig with DCGAN-specific defaults following the original paper.
    DCGAN uses convolutional layers for both generator (transposed conv) and
    discriminator (strided conv).

    Uses ConvGeneratorConfig and ConvDiscriminatorConfig for network configurations
    which include convolutional parameters (kernel_size, stride, padding).

    Default hyperparameters from the DCGAN paper:
    - Adam with beta1=0.5, beta2=0.999
    - Learning rate = 0.0002
    - Vanilla (BCE) loss

    Example:
        generator = ConvGeneratorConfig(
            name="dcgan_generator",
            latent_dim=100,
            hidden_dims=(512, 256, 128, 64),
            output_shape=(3, 64, 64),
            activation="relu",
            batch_norm=True,
            kernel_size=(4, 4),
            stride=(2, 2),
            padding="SAME",
        )

        discriminator = ConvDiscriminatorConfig(
            name="dcgan_discriminator",
            hidden_dims=(64, 128, 256, 512),
            input_shape=(3, 64, 64),
            activation="leaky_relu",
            leaky_relu_slope=0.2,
            batch_norm=True,
            kernel_size=(4, 4),
            stride=(2, 2),
            padding="SAME",
        )

        config = DCGANConfig(
            name="dcgan",
            generator=generator,
            discriminator=discriminator,
        )
    """

    model_type: Literal["dcgan"] = dataclasses.field(default="dcgan", init=False)

    generator: ConvGeneratorConfig
    discriminator: ConvDiscriminatorConfig

    # DCGAN uses vanilla (BCE) loss by default (from the paper)
    loss_type: str = "vanilla"

    # DCGAN default hyperparameters (from the paper)
    generator_lr: float = 0.0002
    discriminator_lr: float = 0.0002
    beta1: float = 0.5  # Lower beta1 for stability with batch norm
    beta2: float = 0.999

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Call parent validation first
        super(DCGANConfig, self).__post_init__()

        _validate_network(self.generator, ConvGeneratorConfig, "generator")
        _validate_network(self.discriminator, ConvDiscriminatorConfig, "discriminator")
