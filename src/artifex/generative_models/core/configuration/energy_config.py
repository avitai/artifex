"""Energy-Based Model configuration classes.

This module provides dataclass-based configuration for energy-based models
(EBM, DeepEBM), following the established pattern from other config modules.

Energy-based models define an energy function E(x) and use MCMC sampling
(typically Langevin dynamics) to generate samples from the learned distribution.
"""

import dataclasses
from typing import Literal

from .base_dataclass import BaseConfig
from .base_network import BaseNetworkConfig
from .validation import (
    validate_positive_float,
    validate_positive_int,
    validate_probability,
)


# Valid options for validation
VALID_NETWORK_TYPES = ("mlp", "cnn")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EnergyNetworkConfig(BaseNetworkConfig):
    """Configuration for energy network architecture.

    This configures the neural network that computes the energy function E(x).
    It extends BaseNetworkConfig to inherit hidden_dims, activation, etc.

    Attributes:
        network_type: Type of network architecture ("mlp" or "cnn")
        use_bias: Whether to use bias in linear layers
        use_residual: Whether to use residual connections
    """

    # Energy network-specific fields
    network_type: str = "mlp"
    use_bias: bool = True
    use_residual: bool = False

    def __post_init__(self) -> None:
        """Validate energy network configuration."""
        super(EnergyNetworkConfig, self).__post_init__()

        # Validate network_type
        if self.network_type not in VALID_NETWORK_TYPES:
            raise ValueError(
                f"network_type must be one of {VALID_NETWORK_TYPES}, got '{self.network_type}'"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MCMCConfig(BaseConfig):
    """Configuration for MCMC sampling parameters.

    This configures the Langevin dynamics MCMC sampler used for
    generating samples during training and inference.

    Attributes:
        n_steps: Number of MCMC steps per sample
        step_size: Step size for Langevin dynamics
        noise_scale: Scale of noise added during sampling
        clip_value: Largest magnitude of each gradient entry in a sampling step
        temperature: Temperature for energy scaling (higher = more exploration)
    """

    # MCMC parameters
    n_steps: int = 60
    step_size: float = 0.01
    noise_scale: float = 0.005
    clip_value: float = 0.03
    temperature: float = 1.0

    def __post_init__(self) -> None:
        """Validate MCMC configuration."""
        super(MCMCConfig, self).__post_init__()

        # Validate n_steps
        validate_positive_int(self.n_steps, "n_steps")

        # Validate step_size
        validate_positive_float(self.step_size, "step_size")

        # Validate noise_scale (can be 0 for deterministic)
        if self.noise_scale < 0.0:
            raise ValueError(f"noise_scale must be non-negative, got {self.noise_scale}")

        # Validate clip_value
        validate_positive_float(self.clip_value, "clip_value")

        # Validate temperature
        validate_positive_float(self.temperature, "temperature")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SampleBufferConfig(BaseConfig):
    """Configuration for replay buffer (sample buffer).

    The sample buffer stores past generated samples to stabilize
    training and improve sample diversity.

    Attributes:
        capacity: Maximum number of samples to store in buffer
        reinit_prob: Probability of reinitializing a sample from scratch
    """

    # Buffer parameters
    capacity: int = 8192
    reinit_prob: float = 0.05

    def __post_init__(self) -> None:
        """Validate sample buffer configuration."""
        super(SampleBufferConfig, self).__post_init__()

        # Validate capacity
        validate_positive_int(self.capacity, "capacity")

        # Validate reinit_prob
        validate_probability(self.reinit_prob, "reinit_prob")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EBMConfig(BaseConfig):
    """Configuration for Energy-Based Models.

    This is the main configuration class for standard EBMs operating
    on flattened input data (like MNIST vectors).

    Attributes:
        input_dim: Dimensionality of input data (flattened)
        energy_network: Configuration for the energy network
        mcmc: Configuration for MCMC sampling
        sample_buffer: Configuration for the replay buffer
        alpha: Regularization coefficient for energy magnitude
    """

    model_type: Literal["ebm"] = dataclasses.field(default="ebm", init=False)

    # Required fields
    input_dim: int = 0

    # Nested configurations (required)
    energy_network: EnergyNetworkConfig | None = None
    mcmc: MCMCConfig | None = None
    sample_buffer: SampleBufferConfig | None = None

    # Regularization
    alpha: float = 0.01

    def __post_init__(self) -> None:
        """Validate EBM configuration."""
        super(EBMConfig, self).__post_init__()

        # Validate input_dim
        validate_positive_int(self.input_dim, "input_dim")

        # Validate required nested configs
        if self.energy_network is None:
            raise ValueError("energy_network is required and cannot be None")

        if self.mcmc is None:
            raise ValueError("mcmc is required and cannot be None")

        if self.sample_buffer is None:
            raise ValueError("sample_buffer is required and cannot be None")

        # Validate nested config types
        if not isinstance(self.energy_network, EnergyNetworkConfig):
            raise TypeError(
                f"energy_network must be EnergyNetworkConfig, "
                f"got {type(self.energy_network).__name__}"
            )

        if not isinstance(self.mcmc, MCMCConfig):
            raise TypeError(f"mcmc must be MCMCConfig, got {type(self.mcmc).__name__}")

        if not isinstance(self.sample_buffer, SampleBufferConfig):
            raise TypeError(
                f"sample_buffer must be SampleBufferConfig, got {type(self.sample_buffer).__name__}"
            )

        # Validate alpha
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha}")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DeepEBMConfig(EBMConfig):
    """Configuration for Deep Energy-Based Models.

    DeepEBM is designed for high-dimensional structured data like images,
    using CNN architectures for the energy network.

    Attributes:
        input_shape: Shape of input data (H, W, C)
        alpha: Regularization coefficient (defaults lower than EBM)
    """

    model_type: Literal["deep_ebm"] = dataclasses.field(default="deep_ebm", init=False)

    # Image-specific fields
    input_shape: tuple[int, int, int] | None = None

    # Override alpha default for deep models (lower regularization)
    alpha: float = 0.001

    # Placeholder — derived from input_shape in __post_init__
    input_dim: int = 0

    def __post_init__(self) -> None:
        """Validate DeepEBM configuration."""
        # Validate input_shape before calling parent
        if self.input_shape is None:
            raise ValueError("input_shape is required and cannot be None")

        if len(self.input_shape) != 3:
            raise ValueError(
                f"input_shape must have 3 dimensions (H, W, C), "
                f"got {len(self.input_shape)} dimensions"
            )

        # Validate all dimensions are positive
        for i, dim in enumerate(self.input_shape):
            if dim <= 0:
                raise ValueError(
                    f"All input_shape dimensions must be positive, got {self.input_shape}"
                )

        # Set input_dim from input_shape for parent validation
        # We need to bypass frozen to set this derived value
        object.__setattr__(self, "input_dim", self.derived_input_dim)

        # Now call parent validation
        super(DeepEBMConfig, self).__post_init__()

    @property
    def derived_input_dim(self) -> int:
        """Get flattened input dimension from input_shape."""
        if self.input_shape is None:
            return 0
        h, w, c = self.input_shape
        return h * w * c
