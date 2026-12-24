"""Energy-Based Model implementations.

This module provides concrete implementations of energy-based models
for different data types and use cases.

Uses dataclass-based configuration following Principle #4:
Methods Take Configs, NOT Individual Parameters.
"""

import itertools
import math
from collections.abc import Callable
from typing import Any, TypedDict, Unpack

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.base import require_rngs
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

        # Create energy function from config using factory
        energy_fn = create_energy_function(
            config.energy_network,
            input_dim=config.input_dim,
            rngs=rngs,
        )

        self._initialize(
            config, energy_fn, sample_shape=(config.input_dim,), rngs=rngs, precision=precision
        )

    def _initialize(
        self,
        config: EBMConfig,
        energy_fn: EnergyFunction,
        *,
        sample_shape: tuple[int, ...],
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None,
    ) -> None:
        """Set up the model around its energy function, from the rest of its configuration."""
        EnergyBasedModel.__init__(self, energy_fn, mcmc=config.mcmc, rngs=rngs, precision=precision)
        self.config = config
        self.sample_buffer = SampleBuffer(
            sample_shape,
            capacity=config.sample_buffer.capacity,
            reinit_prob=config.sample_buffer.reinit_prob,
        )
        self.alpha = config.alpha

    def train_step(
        self,
        batch: dict[str, jax.Array],
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, Any]:
        """Compute the losses of a batch with persistent contrastive divergence.

        The chains start from the sample buffer and their end points go back into it. The
        parameters do not change: an update takes the gradient of
        ``contrastive_divergence_loss`` with the samples held constant.

        Args:
            batch: Training batch
            rngs: Dropout keys for the loss; required for a network with dropout.
                The MCMC chains draw from the model's ``noise`` and ``sample`` streams.

        Returns:
            Dictionary containing loss and metrics
        """
        # Extract real data
        real_data = self._extract_data_from_batch(batch)

        # Extract raw JAX keys from call-time rngs BEFORE any traced operations
        active_rngs = require_rngs(rngs, "EBM.train_step")
        noise_key = stream_key(active_rngs, "noise")
        sample_key = stream_key(active_rngs, "sample")

        # Add small amount of noise to real data (training trick)
        small_noise = jax.random.normal(noise_key, real_data.shape) * 0.005
        real_data = real_data + small_noise
        real_data = jnp.clip(real_data, -1.0, 1.0)

        # The chains run in inference mode; the loss below runs in the model's own mode
        chain_options = self._chain_options()
        _, fake_data = persistent_contrastive_divergence(
            energy_fn=inference_view(self).energy,
            real_samples=real_data,
            sample_buffer=self.sample_buffer,
            key=sample_key,
            n_mcmc_steps=chain_options.pop("n_steps"),
            **chain_options,
        )

        # Compute loss
        loss_dict = self.contrastive_divergence_loss(
            real_data=real_data,
            fake_data=fake_data,
            alpha=self.alpha,
            rngs=rngs,
        )

        return loss_dict

    def sample_from_buffer(
        self,
        n_samples: int,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Draw samples that the training chains left in the buffer, with replacement.

        Whether the buffer is empty is known only outside a compiled function. Inside one, use
        ``sample_buffer.sample``.

        Args:
            n_samples: Number of samples to return
            rngs: Call-time random number generators

        Returns:
            Samples of shape (n_samples, *sample_shape)

        Raises:
            RuntimeError: If the buffer is empty
        """
        if self.sample_buffer.num_samples == 0:
            raise RuntimeError("Sample buffer is empty")

        sample_key = stream_key(require_rngs(rngs, "EBM.sample_from_buffer"), "sample")
        return self.sample_buffer.sample(n_samples, key=sample_key)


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

        self._initialize(
            config, energy_fn, sample_shape=config.input_shape, rngs=rngs, precision=precision
        )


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


class EnergyModelSettings(TypedDict, total=False):
    """Settings a ready-made energy model lets its caller replace."""

    hidden_dims: tuple[int, ...]
    activation: str
    use_residual: bool
    dropout_rate: float
    mcmc_steps: int
    step_size: float
    noise_scale: float
    sample_buffer_capacity: int
    reinit_prob: float
    alpha: float


_MNIST: EnergyModelSettings = {
    "hidden_dims": (16, 32, 64),
    "activation": "silu",
    "sample_buffer_capacity": 4096,
    "alpha": 0.01,
}
_CIFAR: EnergyModelSettings = {
    "hidden_dims": (32, 64, 128, 256),
    "activation": "silu",
    "use_residual": True,
    "mcmc_steps": 100,
    "step_size": 0.005,
    "noise_scale": 0.001,
    "sample_buffer_capacity": 8192,
    "alpha": 0.001,
}
_SIMPLE: EnergyModelSettings = {
    "hidden_dims": (128, 128, 64),
    "activation": "gelu",
    "sample_buffer_capacity": 2048,
}


def _config_parts(
    name: str, network_type: str, defaults: EnergyModelSettings, overrides: EnergyModelSettings
) -> dict[str, Any]:
    """Return the configuration of a ready-made model, without the shape of its input.

    Args:
        name: Name of the model; its factory is ``create_<name>``
        network_type: Energy network to build, ``"mlp"`` or ``"cnn"``
        defaults: The model's own settings
        overrides: The caller's settings, which replace the defaults

    Returns:
        Keyword arguments of ``EBMConfig`` or ``DeepEBMConfig``

    Raises:
        TypeError: If an override is not one of ``EnergyModelSettings``
    """
    unknown = sorted(overrides.keys() - EnergyModelSettings.__annotations__.keys())
    if unknown:
        raise TypeError(
            f"create_{name}() got unknown settings {unknown}; "
            f"it takes {sorted(EnergyModelSettings.__annotations__)}"
        )
    settings = {**defaults, **overrides}

    def chosen(**fields: str) -> dict[str, Any]:
        """Return the fields that have a setting; the others keep the configuration's default."""
        return {field: settings[key] for field, key in fields.items() if key in settings}

    return {
        "name": name,
        "energy_network": EnergyNetworkConfig(
            name=f"{name}_network",
            network_type=network_type,
            **chosen(
                hidden_dims="hidden_dims",
                activation="activation",
                use_residual="use_residual",
                dropout_rate="dropout_rate",
            ),
        ),
        "mcmc": MCMCConfig(
            name=f"{name}_mcmc",
            **chosen(n_steps="mcmc_steps", step_size="step_size", noise_scale="noise_scale"),
        ),
        "sample_buffer": SampleBufferConfig(
            name=f"{name}_buffer",
            **chosen(capacity="sample_buffer_capacity", reinit_prob="reinit_prob"),
        ),
        **chosen(alpha="alpha"),
    }


def create_mnist_ebm(*, rngs: nnx.Rngs, **overrides: Unpack[EnergyModelSettings]) -> DeepEBM:
    """Create an energy model for MNIST images of shape (28, 28, 1).

    Args:
        rngs: Random number generators
        **overrides: Settings to replace, see ``EnergyModelSettings``; any other name raises
            ``TypeError``

    Returns:
        The model
    """
    parts = _config_parts("mnist_ebm", "cnn", _MNIST, overrides)
    return DeepEBM(DeepEBMConfig(input_shape=(28, 28, 1), **parts), rngs=rngs)


def create_cifar_ebm(*, rngs: nnx.Rngs, **overrides: Unpack[EnergyModelSettings]) -> DeepEBM:
    """Create an energy model for CIFAR images of shape (32, 32, 3).

    Args:
        rngs: Random number generators
        **overrides: Settings to replace, see ``EnergyModelSettings``; any other name raises
            ``TypeError``

    Returns:
        The model
    """
    parts = _config_parts("cifar_ebm", "cnn", _CIFAR, overrides)
    return DeepEBM(DeepEBMConfig(input_shape=(32, 32, 3), **parts), rngs=rngs)


def create_simple_ebm(
    input_dim: int, *, rngs: nnx.Rngs, **overrides: Unpack[EnergyModelSettings]
) -> EBM:
    """Create an energy model with a fully connected network for tabular data.

    Args:
        input_dim: Number of features of a sample
        rngs: Random number generators
        **overrides: Settings to replace, see ``EnergyModelSettings``; any other name raises
            ``TypeError``

    Returns:
        The model
    """
    parts = _config_parts("simple_ebm", "mlp", _SIMPLE, overrides)
    return EBM(EBMConfig(input_dim=input_dim, **parts), rngs=rngs)
