"""Flow model configuration classes.

This module provides dataclass-based configuration for normalizing flow models,
following the established pattern from GAN, VAE, and Diffusion configs.

Flow models have swappable coupling network architectures (MLP, ResNet, Attention, CNN)
which are configured through the CouplingNetworkConfig class.
"""

import dataclasses
from typing import Any, Literal

from .base_dataclass import BaseConfig
from .base_network import BaseNetworkConfig
from .validation import (
    validate_non_negative_float,
    validate_positive_float,
    validate_positive_int,
    validate_positive_tuple,
)


# Valid options for validation
VALID_NETWORK_TYPES = ("mlp", "resnet", "attention", "cnn")
VALID_SCALE_ACTIVATIONS = ("tanh", "sigmoid", "exp", "softplus")
VALID_BASE_DISTRIBUTIONS = ("normal", "uniform")
VALID_MASK_TYPES = ("checkerboard", "channel-wise")
VALID_FLOW_MATCHING_SOLVERS = ("euler", "midpoint", "rk4")
VALID_FLOW_PREDICTION_TYPES = ("velocity", "x_start", "noise")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class CouplingNetworkConfig(BaseNetworkConfig):
    """Configuration for coupling layer networks in normalizing flows.

    The coupling network is the neural network that computes the scale and shift
    parameters in coupling layers. Different network architectures can be used:
    - MLP: Simple feedforward network for tabular data
    - ResNet: Residual networks for better gradient flow (images)
    - Attention: Self-attention for long-range dependencies
    - CNN: Convolutional networks for image data

    This extends BaseNetworkConfig to inherit hidden_dims, activation, etc.

    Attributes:
        network_type: Type of network architecture ("mlp", "resnet", "attention", "cnn")
        scale_activation: Activation for scale output ("tanh", "sigmoid", "exp", "softplus")
        num_residual_blocks: Number of residual blocks (for resnet type)
        num_attention_heads: Number of attention heads (for attention type)
    """

    # Coupling-specific fields
    network_type: str = "mlp"
    scale_activation: str = "tanh"
    num_residual_blocks: int = 0
    num_attention_heads: int = 4

    def __post_init__(self) -> None:
        """Validate coupling network configuration."""
        super(CouplingNetworkConfig, self).__post_init__()

        # Validate network_type
        if self.network_type not in VALID_NETWORK_TYPES:
            raise ValueError(
                f"network_type must be one of {VALID_NETWORK_TYPES}, got '{self.network_type}'"
            )

        # Validate scale_activation
        if self.scale_activation not in VALID_SCALE_ACTIVATIONS:
            raise ValueError(
                f"scale_activation must be one of {VALID_SCALE_ACTIVATIONS}, "
                f"got '{self.scale_activation}'"
            )

        # Validate num_residual_blocks
        if self.num_residual_blocks < 0:
            raise ValueError(
                f"num_residual_blocks must be non-negative, got {self.num_residual_blocks}"
            )

        # Validate num_attention_heads
        if self.num_attention_heads <= 0:
            raise ValueError(
                f"num_attention_heads must be positive, got {self.num_attention_heads}"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class FlowConfig(BaseConfig):
    """Base configuration for normalizing flow models.

    This is the base class for all flow model configurations.
    It contains a nested CouplingNetworkConfig for the coupling layer networks.

    Attributes:
        coupling_network: Configuration for the coupling layer networks
        input_dim: Dimension of input data
        latent_dim: Dimension of latent space (defaults to input_dim)
        base_distribution: Type of base distribution ("normal", "uniform")
        base_distribution_params: Parameters for the base distribution
    """

    model_type: Literal["flow"] = dataclasses.field(default="flow", init=False)

    # Required field - coupling network configuration
    coupling_network: CouplingNetworkConfig | None = None

    # Flow-specific fields
    input_dim: int = 0
    latent_dim: int = 0  # Defaults to input_dim in __post_init__
    base_distribution: str = "normal"
    base_distribution_params: dict[str, Any] = dataclasses.field(
        default_factory=lambda: {"loc": 0.0, "scale": 1.0}
    )

    def __post_init__(self) -> None:
        """Validate flow configuration."""
        super(FlowConfig, self).__post_init__()

        # Validate coupling_network is provided
        if self.coupling_network is None:
            raise ValueError("coupling_network is required and cannot be None")

        # Validate coupling_network type
        if not isinstance(self.coupling_network, CouplingNetworkConfig):
            raise TypeError(
                f"coupling_network must be CouplingNetworkConfig, "
                f"got {type(self.coupling_network).__name__}"
            )

        # Validate input_dim
        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {self.input_dim}")

        # Default latent_dim to input_dim if not set
        if self.latent_dim == 0:
            object.__setattr__(self, "latent_dim", self.input_dim)
        elif self.latent_dim < 0:
            raise ValueError(f"latent_dim must be non-negative, got {self.latent_dim}")

        # Validate base_distribution
        if self.base_distribution not in VALID_BASE_DISTRIBUTIONS:
            raise ValueError(
                f"base_distribution must be one of {VALID_BASE_DISTRIBUTIONS}, "
                f"got '{self.base_distribution}'"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalFlowConfig(FlowConfig):
    """Configuration for conditional normalizing flow models."""

    model_type: Literal["conditional_flow"] = dataclasses.field(
        default="conditional_flow", init=False
    )

    condition_dim: int = 0
    num_coupling_layers: int = 8
    mask_type: str = "checkerboard"

    def __post_init__(self) -> None:
        """Validate conditional flow configuration."""
        super(ConditionalFlowConfig, self).__post_init__()

        if self.condition_dim <= 0:
            raise ValueError(f"condition_dim must be positive, got {self.condition_dim}")
        if self.num_coupling_layers <= 0:
            raise ValueError(
                f"num_coupling_layers must be positive, got {self.num_coupling_layers}"
            )
        if self.mask_type not in VALID_MASK_TYPES:
            raise ValueError(f"mask_type must be one of {VALID_MASK_TYPES}, got '{self.mask_type}'")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class RealNVPConfig(FlowConfig):
    """Configuration for RealNVP (Real-valued Non-Volume Preserving) flow.

    RealNVP uses affine coupling layers with alternating masks.

    Attributes:
        num_coupling_layers: Number of coupling layers in the flow
        mask_type: Type of mask pattern ("checkerboard", "channel-wise")
    """

    model_type: Literal["real_nvp"] = dataclasses.field(default="real_nvp", init=False)

    num_coupling_layers: int = 8
    mask_type: str = "checkerboard"

    def __post_init__(self) -> None:
        """Validate RealNVP configuration."""
        super(RealNVPConfig, self).__post_init__()

        # Validate num_coupling_layers
        if self.num_coupling_layers <= 0:
            raise ValueError(
                f"num_coupling_layers must be positive, got {self.num_coupling_layers}"
            )

        # Validate mask_type
        if self.mask_type not in VALID_MASK_TYPES:
            raise ValueError(f"mask_type must be one of {VALID_MASK_TYPES}, got '{self.mask_type}'")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class GlowConfig(FlowConfig):
    """Configuration for the retained single-scale Glow baseline.

    The current Glow runtime keeps one image-scale block stack built from
    ActNorm, invertible 1x1 convolutions, and affine coupling layers.

    Attributes:
        image_shape: Shape of input images (H, W, C)
        blocks_per_scale: Number of Glow blocks in the retained stack
    """

    model_type: Literal["glow"] = dataclasses.field(default="glow", init=False)

    image_shape: tuple[int, ...] | None = None
    blocks_per_scale: int = 6

    def __post_init__(self) -> None:
        """Validate Glow configuration."""
        super(GlowConfig, self).__post_init__()

        # Validate image_shape is provided
        if self.image_shape is None:
            raise ValueError("image_shape is required for GlowConfig")

        # Validate blocks_per_scale
        if self.blocks_per_scale <= 0:
            raise ValueError(f"blocks_per_scale must be positive, got {self.blocks_per_scale}")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MAFConfig(FlowConfig):
    """Configuration for MAF (Masked Autoregressive Flow).

    MAF uses autoregressive transformations for fast density estimation
    but slow sampling.

    Attributes:
        num_layers: Number of MAF layers
        reverse_ordering: Whether to alternate variable ordering between layers
    """

    model_type: Literal["maf"] = dataclasses.field(default="maf", init=False)

    num_layers: int = 5
    reverse_ordering: bool = True

    def __post_init__(self) -> None:
        """Validate MAF configuration."""
        super(MAFConfig, self).__post_init__()

        # Validate num_layers
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class IAFConfig(FlowConfig):
    """Configuration for IAF (Inverse Autoregressive Flow).

    IAF uses inverse autoregressive transformations for fast sampling
    but slow density estimation.

    Attributes:
        num_layers: Number of IAF layers
        reverse_ordering: Whether to alternate variable ordering between layers
    """

    model_type: Literal["iaf"] = dataclasses.field(default="iaf", init=False)

    num_layers: int = 5
    reverse_ordering: bool = True

    def __post_init__(self) -> None:
        """Validate IAF configuration."""
        super(IAFConfig, self).__post_init__()

        # Validate num_layers
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class NeuralSplineConfig(FlowConfig):
    """Configuration for Neural Spline Flow.

    Neural Spline Flows use rational quadratic spline transformations
    for highly expressive yet tractable flows.

    Attributes:
        num_layers: Number of spline coupling layers
        num_bins: Number of spline bins/segments
        tail_bound: Spline domain bounds [-tail_bound, tail_bound]
    """

    model_type: Literal["neural_spline"] = dataclasses.field(default="neural_spline", init=False)

    num_layers: int = 8
    num_bins: int = 8
    tail_bound: float = 3.0

    def __post_init__(self) -> None:
        """Validate Neural Spline configuration."""
        super(NeuralSplineConfig, self).__post_init__()

        # Validate num_layers
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")

        # Validate num_bins
        if self.num_bins <= 0:
            raise ValueError(f"num_bins must be positive, got {self.num_bins}")

        # Validate tail_bound
        if self.tail_bound <= 0:
            raise ValueError(f"tail_bound must be positive, got {self.tail_bound}")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class FlowMatchingConfig(BaseConfig):
    """Configuration for continuous-time Flow Matching models (Lipman et al., ICLR 2023).

    Attributes:
        input_shape: Unbatched sample tensor shape.
        solver: Fixed-step ODE solver ('euler', 'midpoint', or 'rk4').
        num_steps: Number of ODE integration steps on [0, 1].
        prediction_type: Model target parameterization ('velocity', 'x_start', or 'noise').
        guidance_scale: Classifier-free guidance scale (1.0 disables guidance).
        sample_temperature: Standard deviation multiplier for Gaussian base samples.
        time_eps: Endpoint denominator floor for x_start and noise velocity conversion.
    """

    input_shape: tuple[int, ...] = ()
    solver: Literal["euler", "midpoint", "rk4"] = "midpoint"
    num_steps: int = 32
    prediction_type: Literal["velocity", "x_start", "noise"] = "velocity"
    guidance_scale: float = 1.0
    sample_temperature: float = 1.0
    time_eps: float = 1e-5

    def __post_init__(self) -> None:
        """Validate FlowMatchingConfig fields.

        Raises:
            ValueError: If any field violates its domain constraint.
        """
        super(FlowMatchingConfig, self).__post_init__()

        if isinstance(self.input_shape, list):
            object.__setattr__(self, "input_shape", tuple(self.input_shape))
        if len(self.input_shape) == 0:
            raise ValueError("input_shape cannot be empty")
        validate_positive_tuple(self.input_shape, "input_shape")

        if self.solver not in VALID_FLOW_MATCHING_SOLVERS:
            raise ValueError(
                f"solver must be one of {VALID_FLOW_MATCHING_SOLVERS}, got '{self.solver}'"
            )
        if self.prediction_type not in VALID_FLOW_PREDICTION_TYPES:
            raise ValueError(
                f"prediction_type must be one of {VALID_FLOW_PREDICTION_TYPES}, "
                f"got '{self.prediction_type}'"
            )

        validate_positive_int(self.num_steps, "num_steps")
        validate_non_negative_float(self.guidance_scale, "guidance_scale")
        validate_positive_float(self.sample_temperature, "sample_temperature")
        validate_positive_float(self.time_eps, "time_eps")
        if self.time_eps >= 0.5:
            raise ValueError(f"time_eps must be < 0.5, got {self.time_eps}")
