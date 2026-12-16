"""Energy-Based Model implementations.

This module provides concrete implementations of energy-based models
for different data types and use cases.

Uses dataclass-based configuration following Principle #4:
Methods Take Configs, NOT Individual Parameters.
"""

import itertools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.core.layers import get_activation_function
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.models.energy.base import (
    EnergyBasedModel,
    EnergyFunction,
)
from artifex.generative_models.models.energy.blocks import conv_block, EnergyBlockOptions
from artifex.generative_models.models.energy.builder import create_energy_function
from artifex.generative_models.models.energy.mcmc import (
    persistent_contrastive_divergence,
    SampleBuffer,
)


class EBM(EnergyBasedModel):
    """Standard Energy-Based Model implementation.

    This class provides a complete EBM implementation with support for
    different energy function types and training with persistent contrastive
    divergence.

    Uses nested EBMConfig with:
    - energy_network: EnergyNetworkConfig for the energy function
    - mcmc: MCMCConfig for MCMC sampling parameters
    - sample_buffer: SampleBufferConfig for the replay buffer
    - alpha: Regularization coefficient

    Energy function type is determined by energy_network.network_type discriminator.
    """

    def __init__(
        self,
        config: EBMConfig,
        *,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ) -> None:
        """Initialize EBM.

        Args:
            config: EBMConfig with nested energy_network, mcmc, and sample_buffer configs.
                    The energy function is created based on energy_network.network_type.
            rngs: Random number generators
            precision: Numerical precision

        Raises:
            TypeError: If config is not an EBMConfig
        """
        # Validate config type
        if not isinstance(config, EBMConfig):
            raise TypeError(
                f"config must be EBMConfig, got {type(config).__name__}. "
                "Use EBMConfig(...) to create the configuration."
            )

        # Store config
        self.config = config
        assert config.energy_network is not None
        assert config.sample_buffer is not None
        assert config.mcmc is not None

        # Create energy function from config using factory
        energy_fn = create_energy_function(
            config.energy_network,
            input_dim=config.input_dim,
            rngs=rngs,
        )

        super().__init__(
            energy_fn=energy_fn,
            rngs=rngs,
            precision=precision,
        )

        # Initialize sample buffer from config
        self.sample_buffer = SampleBuffer(
            capacity=config.sample_buffer.capacity,
            reinit_prob=config.sample_buffer.reinit_prob,
        )

        # MCMC hyperparameters from config
        self.mcmc_steps = config.mcmc.n_steps
        self.mcmc_step_size = config.mcmc.step_size
        self.mcmc_noise_scale = config.mcmc.noise_scale
        self.mcmc_clip_value = config.mcmc.clip_value
        self.mcmc_temperature = config.mcmc.temperature

        # Regularization from config
        self.alpha = config.alpha

    def train_step(
        self,
        batch: dict[str, jax.Array],
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, Any]:
        """Perform one training step with persistent contrastive divergence.

        Args:
            batch: Training batch
            rngs: Dropout keys for the loss; required to train with dropout.
                The MCMC chains draw from the model's ``noise`` and ``sample`` streams.

        Returns:
            Dictionary containing loss and metrics
        """
        # Extract real data
        real_data = self._extract_data_from_batch(batch)

        # Extract raw JAX keys from internal rngs BEFORE any traced operations
        # This is critical: nnx.Rngs mutation inside traced functions causes TraceContextError
        noise_key = self.rngs.noise()
        sample_key = self.rngs.sample()

        # Add small amount of noise to real data (training trick)
        small_noise = jax.random.normal(noise_key, real_data.shape) * 0.005
        real_data = real_data + small_noise
        real_data = jnp.clip(real_data, -1.0, 1.0)

        # The chains run in inference mode; the loss below runs in the model's own mode
        _, fake_data = persistent_contrastive_divergence(
            energy_fn=inference_view(self).energy,
            real_samples=real_data,
            sample_buffer=self.sample_buffer,
            rng_key=sample_key,
            n_mcmc_steps=self.mcmc_steps,
            step_size=self.mcmc_step_size,
            noise_scale=self.mcmc_noise_scale,
            grad_clip=self.mcmc_clip_value,
            temperature=self.mcmc_temperature,
        )

        # Compute loss
        loss_dict = self.contrastive_divergence_loss(
            real_data=real_data,
            fake_data=fake_data,
            alpha=self.alpha,
            rngs=rngs,
        )

        return loss_dict

    def sample_from_buffer(self, n_samples: int) -> jax.Array:
        """Sample from the current sample buffer.

        Args:
            n_samples: Number of samples to return

        Returns:
            Samples from the buffer
        """
        if not self.sample_buffer.buffer:
            raise RuntimeError("Sample buffer is empty")

        # Extract raw JAX key from internal rngs
        sample_key = self.rngs.sample()

        # Get a representative shape from the buffer
        sample_shape = self.sample_buffer.buffer[0].shape[1:]

        return self.sample_buffer.sample_initial(
            batch_size=n_samples,
            rng_key=sample_key,
            sample_shape=sample_shape,
        )

    def get_config(self) -> dict[str, Any]:
        """Get model configuration."""
        base_config = super().get_config()
        base_config.update(
            {
                "sample_buffer_capacity": self.sample_buffer.capacity,
                "sample_buffer_reinit_prob": self.sample_buffer.reinit_prob,
                "mcmc_steps": self.mcmc_steps,
                "mcmc_step_size": self.mcmc_step_size,
                "mcmc_noise_scale": self.mcmc_noise_scale,
                "mcmc_clip_value": self.mcmc_clip_value,
                "mcmc_temperature": self.mcmc_temperature,
                "alpha": self.alpha,
            }
        )
        return base_config


class DeepEBM(EBM):
    """Deep Energy-Based Model for complex data.

    A deeper EBM implementation suitable for complex datasets like images.
    Uses CNN energy function with residual connections and normalization.

    Uses nested DeepEBMConfig with:
    - input_shape: Shape of input images (H, W, C)
    - energy_network: EnergyNetworkConfig with network_type="cnn"
    - mcmc: MCMCConfig for MCMC sampling parameters
    - sample_buffer: SampleBufferConfig for the replay buffer
    """

    def __init__(
        self,
        config: DeepEBMConfig,
        *,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ) -> None:
        """Initialize Deep EBM.

        Args:
            config: DeepEBMConfig with nested energy_network, mcmc, sample_buffer configs.
                    Uses CNN energy function for image data.
            rngs: Random number generators
            precision: Numerical precision

        Raises:
            TypeError: If config is not a DeepEBMConfig
        """
        # Validate config type
        if not isinstance(config, DeepEBMConfig):
            raise TypeError(
                f"config must be DeepEBMConfig, got {type(config).__name__}. "
                "Use DeepEBMConfig(...) to create the configuration."
            )

        # Store config
        self.config = config
        assert config.input_shape is not None
        assert config.energy_network is not None
        assert config.sample_buffer is not None
        assert config.mcmc is not None

        network = config.energy_network
        if network.network_type == "cnn":
            energy_fn = DeepCNNEnergyFunction(
                hidden_dims=list(network.hidden_dims),
                input_channels=config.input_shape[2] if len(config.input_shape) == 3 else 1,
                use_residual=network.use_residual,
                activation=get_activation_function(network.activation),
                use_bias=network.use_bias,
                dropout_rate=network.dropout_rate,
                batch_norm=network.batch_norm,
                rngs=rngs,
            )
        else:
            energy_fn = create_energy_function(
                network, input_dim=math.prod(config.input_shape), rngs=rngs
            )

        # Initialize base class (EnergyBasedModel, not EBM to avoid double init)
        EnergyBasedModel.__init__(
            self,
            energy_fn=energy_fn,
            rngs=rngs,
            precision=precision,
        )

        # Initialize sample buffer from config
        self.sample_buffer = SampleBuffer(
            capacity=config.sample_buffer.capacity,
            reinit_prob=config.sample_buffer.reinit_prob,
        )

        # MCMC hyperparameters from config
        self.mcmc_steps = config.mcmc.n_steps
        self.mcmc_step_size = config.mcmc.step_size
        self.mcmc_noise_scale = config.mcmc.noise_scale
        self.mcmc_clip_value = config.mcmc.clip_value
        self.mcmc_temperature = config.mcmc.temperature

        # Regularization from config
        self.alpha = config.alpha


class DeepCNNEnergyFunction(EnergyFunction):
    """Deep CNN energy function with residual connections.

    A more sophisticated CNN energy function suitable for complex image data.
    """

    def __init__(
        self,
        hidden_dims: list[int],
        *,
        input_channels: int = 1,
        use_residual: bool = True,
        activation: Callable = nnx.silu,
        kernel_size: int = 3,
        use_bias: bool = True,
        dropout_rate: float = 0.0,
        batch_norm: bool = False,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize deep CNN energy function.

        Args:
            hidden_dims: Channel dimensions for conv layers
            input_channels: Number of input channels
            use_residual: Whether each convolutional layer adds its input to its output
            activation: Activation function
            kernel_size: Convolution kernel size
            use_bias: Whether the convolutions and the linear layers have a bias
            dropout_rate: Dropout rate of the convolutional layers (0.0 to disable)
            batch_norm: Whether to normalize over the batch instead of over channel groups
            rngs: Random number generators
        """
        super().__init__(rngs=rngs)

        self.hidden_dims = hidden_dims
        self.input_channels = input_channels
        self.use_residual = use_residual
        self.activation = activation
        self.kernel_size = kernel_size

        options = EnergyBlockOptions(
            activation=activation,
            use_bias=use_bias,
            norm="batch" if batch_norm else "group",
            dropout_rate=dropout_rate,
            use_residual=use_residual,
        )
        # Every layer but the last halves the resolution
        strides = [2] * (len(hidden_dims) - 1) + [1]
        channels = itertools.pairwise([input_channels, *hidden_dims])
        self.layers = nnx.List(
            [
                conv_block(pair, options, kernel_size=kernel_size, stride=stride, rngs=rngs)
                for pair, stride in zip(channels, strides, strict=True)
            ]
        )

        # Fully connected layers after global average pooling
        widths = [hidden_dims[-1], hidden_dims[-1] // 2, hidden_dims[-1] // 4]
        self.final_layers = nnx.List(
            [
                nnx.Linear(in_features, out_features, use_bias=use_bias, rngs=rngs)
                for in_features, out_features in itertools.pairwise(widths)
            ]
        )
        self.output_layer = nnx.Linear(widths[-1], 1, use_bias=use_bias, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Forward pass through deep CNN energy function.

        Args:
            x: Input images of shape (batch_size, height, width, channels)
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Energy values of shape (batch_size,)
        """
        for layer in self.layers:
            x = layer(x, rngs=rngs)

        # Global average pooling
        x = jnp.mean(x, axis=(1, 2))

        # Final layers
        for layer in self.final_layers:
            x = layer(x)
            x = self.activation(x)

        # Output
        x = self.output_layer(x)

        return x.squeeze(-1)


# =============================================================================
# Factory Functions for Common Datasets
# =============================================================================


def _reject_removed_energy_kwargs(kwargs: dict[str, Any], factory_name: str) -> None:
    """Reject removed energy factory kwargs that no longer map to real runtime behavior."""
    if "use_spectral_norm" in kwargs:
        raise TypeError(
            f"{factory_name}() no longer supports use_spectral_norm because "
            "DeepEBM does not implement spectral normalization."
        )


def create_mnist_ebm(*, rngs: nnx.Rngs, **kwargs: Any) -> EBM:
    """Create EBM configured for MNIST dataset.

    Args:
        rngs: Random number generators
        **kwargs: Override default config values

    Returns:
        EBM configured for MNIST (28x28x1 images)
    """
    _reject_removed_energy_kwargs(kwargs, "create_mnist_ebm")

    # Create nested configs with sensible defaults for MNIST
    energy_network = EnergyNetworkConfig(
        name="mnist_energy_network",
        hidden_dims=kwargs.pop("hidden_dims", (16, 32, 64)),
        activation=kwargs.pop("activation", "silu"),
        network_type="cnn",
        use_bias=True,
    )

    mcmc = MCMCConfig(
        name="mnist_mcmc",
        n_steps=kwargs.pop("mcmc_steps", 60),
        step_size=kwargs.pop("step_size", 0.01),
        noise_scale=kwargs.pop("noise_scale", 0.005),
    )

    sample_buffer = SampleBufferConfig(
        name="mnist_buffer",
        capacity=kwargs.pop("sample_buffer_capacity", 4096),
        reinit_prob=kwargs.pop("reinit_prob", 0.05),
    )

    config = DeepEBMConfig(
        name="mnist_ebm",
        input_shape=(28, 28, 1),  # MNIST dimensions
        energy_network=energy_network,
        mcmc=mcmc,
        sample_buffer=sample_buffer,
        alpha=kwargs.pop("alpha", 0.01),
    )

    # Use DeepEBM for image data
    return DeepEBM(config=config, rngs=rngs)


def create_cifar_ebm(*, rngs: nnx.Rngs, **kwargs: Any) -> DeepEBM:
    """Create Deep EBM configured for CIFAR dataset.

    Args:
        rngs: Random number generators
        **kwargs: Override default config values

    Returns:
        DeepEBM configured for CIFAR (32x32x3 images)
    """
    _reject_removed_energy_kwargs(kwargs, "create_cifar_ebm")

    # Create nested configs with sensible defaults for CIFAR
    energy_network = EnergyNetworkConfig(
        name="cifar_energy_network",
        hidden_dims=kwargs.pop("hidden_dims", (32, 64, 128, 256)),
        activation=kwargs.pop("activation", "silu"),
        network_type="cnn",
        use_bias=True,
        use_residual=kwargs.pop("use_residual", True),
    )

    mcmc = MCMCConfig(
        name="cifar_mcmc",
        n_steps=kwargs.pop("mcmc_steps", 100),
        step_size=kwargs.pop("step_size", 0.005),
        noise_scale=kwargs.pop("noise_scale", 0.001),
    )

    sample_buffer = SampleBufferConfig(
        name="cifar_buffer",
        capacity=kwargs.pop("sample_buffer_capacity", 8192),
        reinit_prob=kwargs.pop("reinit_prob", 0.05),
    )

    config = DeepEBMConfig(
        name="cifar_ebm",
        input_shape=(32, 32, 3),  # CIFAR dimensions
        energy_network=energy_network,
        mcmc=mcmc,
        sample_buffer=sample_buffer,
        alpha=kwargs.pop("alpha", 0.001),  # Lower regularization for deeper models
    )

    return DeepEBM(config=config, rngs=rngs)


def create_simple_ebm(input_dim: int, *, rngs: nnx.Rngs, **kwargs: Any) -> EBM:
    """Create simple MLP EBM for tabular data.

    Args:
        input_dim: Dimensionality of input data
        rngs: Random number generators
        **kwargs: Override default config values

    Returns:
        EBM with MLP energy function for tabular data
    """
    _reject_removed_energy_kwargs(kwargs, "create_simple_ebm")

    # Create nested configs with sensible defaults for tabular data
    energy_network = EnergyNetworkConfig(
        name="simple_energy_network",
        hidden_dims=kwargs.pop("hidden_dims", (128, 128, 64)),
        activation=kwargs.pop("activation", "gelu"),
        network_type="mlp",
        use_bias=True,
        dropout_rate=kwargs.pop("dropout_rate", 0.1),
    )

    mcmc = MCMCConfig(
        name="simple_mcmc",
        n_steps=kwargs.pop("mcmc_steps", 60),
        step_size=kwargs.pop("step_size", 0.01),
        noise_scale=kwargs.pop("noise_scale", 0.005),
    )

    sample_buffer = SampleBufferConfig(
        name="simple_buffer",
        capacity=kwargs.pop("sample_buffer_capacity", 2048),
        reinit_prob=kwargs.pop("reinit_prob", 0.05),
    )

    config = EBMConfig(
        name="simple_ebm",
        input_dim=input_dim,
        energy_network=energy_network,
        mcmc=mcmc,
        sample_buffer=sample_buffer,
        alpha=kwargs.pop("alpha", 0.01),
    )

    return EBM(config=config, rngs=rngs)
