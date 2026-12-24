"""Enhanced base neural network abstractions for Flax NNX.

This module provides improved base classes that work optimally with both
diffusion models, flow models, and other generative model types.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
from flax import nnx

from artifex.generative_models.core.layers._utils import (
    get_activation_function as _get_activation_function,
)


# Type aliases
PyTree = Any


def require_rngs(rngs: nnx.Rngs | None, method_name: str) -> nnx.Rngs:
    """Return call-time ``rngs`` or raise ``ValueError`` when omitted.

    Args:
        rngs: Caller-provided ``nnx.Rngs`` instance or ``None``.
        method_name: Fully qualified method name included in the error message.

    Returns:
        The provided ``nnx.Rngs`` instance.

    Raises:
        ValueError: If ``rngs`` is ``None``.
    """
    if rngs is None:
        raise ValueError(f"{method_name} requires call-time rngs (pass rngs=nnx.Rngs(...)).")
    return rngs


class GenerativeModule(nnx.Module):
    """Base class for all generative model components."""

    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ):
        """Initialize the module.

        Args:
            rngs: Random number generators.
            precision: Numerical precision for computations.
        """
        super().__init__()
        del rngs  # Backbone modules stay stateless with respect to RNG streams.
        self.precision = precision

    def _get_default_activation(self) -> Callable[[jax.Array], jax.Array]:
        """Return a default activation function."""
        return nnx.gelu

    def __call__(self, x: PyTree) -> PyTree:
        """Call method to be implemented by subclasses.

        Args:
            x: Input data.

        Returns:
            Module outputs.
        """
        raise NotImplementedError("Implement __call__ method")


class GenerativeModel(GenerativeModule):
    """Enhanced base class for all generative models.

    This class provides shared runtime helpers for generative models without
    forcing one universal low-level objective contract across incompatible
    families.

    Artifex treats `generate(...)` as the ergonomic user-facing generation
    surface. Family-native mathematical capabilities such as `sample(...)`,
    `log_prob(...)`, `encode(...)`, `decode(...)`, or explicit adversarial
    objectives remain on the concrete model families that meaningfully support
    them.
    """

    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ):
        """Initialize the generative model.

        Args:
            rngs: Random number generators (required).

            precision: Numerical precision for computations.
        """
        super().__init__(
            rngs=rngs,
            precision=precision,
        )

    def __call__(self, x: PyTree, *args, **kwargs) -> dict[str, Any]:
        """Forward pass through the model.

        Note: Use model.train() for training mode and model.eval() for evaluation mode.
        Do not pass explicit training flags - NNX manages mode automatically.
        Pass call-time ``rngs`` for any stochastic operations.

        Args:
            x: Input data.
            *args: Additional positional arguments (model-specific, e.g., timesteps for diffusion).
            **kwargs: Additional keyword arguments (model-specific).

        Returns:
            dictionary containing model outputs. Common keys include:
            - For diffusion models: {"predicted_noise": ..., "total_loss": ...}
            - For flow models: {"z": ..., "logdet": ..., "log_prob": ...}
            - For VAEs: {"reconstructed": ..., "z": ..., "kl_loss": ...}
            - For GANs: {"generated": ..., "discriminator_logits": ...}

        Example:
            >>> model = DiffusionModel(config, rngs=nnx.Rngs(0))
            >>> # Training
            >>> model.train()
            >>> outputs = model(x, timesteps)
            >>> # Inference
            >>> model.eval()
            >>> outputs = model(x, timesteps)
        """
        raise NotImplementedError("Subclasses must implement __call__ method")

    def generate(self, n_samples: int = 1, **kwargs) -> PyTree:
        """Generate samples from the model.

        Note: Pass call-time ``rngs`` for sampling.

        Args:
            n_samples: Number of samples to generate.
            **kwargs: Additional keyword arguments (model-specific).
                Common kwargs include:
                - condition: Conditioning information for conditional models
                - shape: Target shape for generated samples
                - steps: Number of generation steps (for diffusion models)
                - temperature: Sampling temperature

        Returns:
            Generated samples as JAX arrays.
        """
        raise NotImplementedError("Subclasses must implement generate method")

    def loss_fn(
        self,
        batch: PyTree,
        model_outputs: dict[str, Any],
        **kwargs,
    ) -> dict[str, Any]:
        """Compute a model-owned objective when the family has one.

        Note: Pass call-time ``rngs`` for any stochastic operations.

        Args:
            batch: Batch of training data. Can be:
                - JAX array for simple data
                - dictionary with keys like {'x': data, 'condition': cond}
            model_outputs: dictionary of outputs from the forward pass.
            **kwargs: Additional keyword arguments for loss computation.

        Returns:
            dictionary containing loss terms. Single-objective models must include:
            - "total_loss": Primary loss value for optimization
            Additional keys may include component losses and metrics.

        Notes:
            Multi-objective families such as GANs may intentionally reject this
            entrypoint and expose explicit family-local objective helpers or
            trainer-owned objectives instead.
        """
        raise NotImplementedError("Subclasses must implement loss_fn method")

    # Additional utility methods that can be overridden by specific model types

    def encode(self, x: PyTree, **kwargs) -> PyTree:
        """Encode input to latent representation (for VAEs, flow models).

        Note: Pass call-time ``rngs`` for any stochastic operations.

        Args:
            x: Input data to encode.
            **kwargs: Additional keyword arguments.

        Returns:
            Latent representation.

        Raises:
            NotImplementedError: If the model doesn't support encoding.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support encoding")

    def decode(self, z: PyTree, **kwargs) -> PyTree:
        """Decode latent representation to data space (for VAEs, flow models).

        Note: Pass call-time ``rngs`` for any stochastic operations.

        Args:
            z: Latent representation to decode.
            **kwargs: Additional keyword arguments.

        Returns:
            Decoded data.

        Raises:
            NotImplementedError: If the model doesn't support decoding.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support decoding")

    def log_prob(self, x: PyTree, **kwargs) -> jax.Array:
        """Compute log probability of data (for flow models, VAEs).

        Note: Pass call-time ``rngs`` for any stochastic operations.

        Args:
            x: Input data.
            **kwargs: Additional keyword arguments.

        Returns:
            Log probability of each data point.

        Raises:
            NotImplementedError: If the model doesn't support log probability computation.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support log probability computation"
        )

    def sample(self, n_samples: int = 1, **kwargs) -> PyTree:
        """Default sampling entrypoint that forwards to `generate(...)`.

        Families with richer sampling semantics should override this method
        directly. The shared base does not treat `sample(...)` as a universal
        backward-compatibility alias in the public interface story.

        Args:
            n_samples: Number of samples to generate.
            **kwargs: Additional keyword arguments.

        Returns:
            Generated samples.
        """
        return self.generate(n_samples, **kwargs)

    def interpolate(self, x1: PyTree, x2: PyTree, alpha: float, **kwargs) -> PyTree:
        """Interpolate between two data points (when supported).

        Note: Pass call-time ``rngs`` for any stochastic operations.

        Args:
            x1: First data point.
            x2: Second data point.
            alpha: Interpolation factor (0 = x1, 1 = x2).
            **kwargs: Additional keyword arguments.

        Returns:
            Interpolated result.

        Raises:
            NotImplementedError: If the model doesn't support interpolation.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support interpolation")

    def reconstruct(self, x: PyTree, **kwargs) -> PyTree:
        """Reconstruct input through encode-decode cycle (for VAEs, autoencoders).

        Note: Pass call-time ``rngs`` for any stochastic operations.

        Args:
            x: Input data to reconstruct.
            **kwargs: Additional keyword arguments.

        Returns:
            Reconstructed data.

        Raises:
            NotImplementedError: If the model doesn't support reconstruction.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support reconstruction")

    # Configuration and utility methods

    def get_config(self) -> dict[str, Any]:
        """Get model configuration.

        Returns:
            dictionary containing model configuration.
        """
        config = getattr(self, "config", None)
        if config is not None:
            if dataclasses.is_dataclass(config) and not isinstance(config, type):
                return dataclasses.asdict(config)
            if isinstance(config, dict):
                return config.copy()
        return {}

    def _extract_data_from_batch(
        self, batch: PyTree, keys: tuple[str, ...] = ("x", "data", "input", "image")
    ) -> PyTree:
        """Return the data of a batch.

        Args:
            batch: The data itself, or a dict that holds it.
            keys: The keys to look for in a dict, in order.

        Returns:
            The data under the first key the dict has.

        Raises:
            ValueError: If the dict has none of the keys.
        """
        if not isinstance(batch, dict):
            return batch
        for key in keys:
            if key in batch:
                return batch[key]
        raise ValueError(
            f"Could not find data in batch. Available keys: {list(batch)}. Expected one of {keys}"
        )

    # Removed manual RNG key extraction - let NNX handle RNG state automatically


class _DepthwiseSeparableConv(nnx.Module):
    """Container for depthwise + pointwise convolution pair."""

    def __init__(self, depthwise: nnx.Conv, pointwise: nnx.Conv) -> None:
        super().__init__()
        self.depthwise = depthwise
        self.pointwise = pointwise

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.pointwise(self.depthwise(x))


class CNN(nnx.Module):
    """Enhanced Convolutional Neural Network (CNN) module.

    This implements a configurable CNN with arbitrary hidden dimensions
    and improved flexibility.
    """

    def __init__(
        self,
        hidden_dims: list[int],
        *,
        in_features: int,
        activation: str | Callable = "relu",
        kernel_size: int | tuple[int, int] = (3, 3),
        strides: int | tuple[int, int] = (2, 2),
        padding: str | int | tuple[int, int] = "SAME",
        use_transpose: bool = False,
        use_batch_norm: bool = False,
        dropout_rate: float = 0.0,
        use_depthwise_separable: bool = False,
        groups: int = 1,
        rngs: nnx.Rngs,
    ):
        """Initialize the CNN.

        Args:
            hidden_dims: list of output channels for each convolutional layer.
            in_features: Input features/channels for the first layer.
            activation: Activation function or name of activation.
            kernel_size: Kernel size for convolutions.
            strides: Strides for convolutions.
            padding: Padding for convolutions.
            use_transpose: Whether to use transpose convolutions (for decoder).
            use_batch_norm: Whether to use batch normalization.
            dropout_rate: Dropout probability.
            use_depthwise_separable: Whether to use depthwise separable convolutions.
            groups: Number of groups for grouped convolutions.
            rngs: Random number generators.

        """
        super().__init__()

        # Store structural hyperparameters as static Python attributes (never nnx.Variable).
        self.hidden_dims = list(hidden_dims)
        self.dropout_rate = dropout_rate
        self.use_transpose = use_transpose
        self.use_batch_norm = use_batch_norm
        self.use_depthwise_separable = use_depthwise_separable
        self.groups = groups

        # Set up activation function using shared utility
        self.activation = _get_activation_function(activation)

        # Initialize layers - handle both regular and depthwise separable convolutions
        self.layers = nnx.List([])
        self.batch_norms = nnx.List([]) if use_batch_norm else None
        current_in_features = in_features

        for dim in hidden_dims:
            # Convolutional layer with advanced options
            if use_depthwise_separable and not use_transpose:
                # Depthwise separable convolution (depthwise + pointwise)
                # Depthwise convolution
                depthwise = nnx.Conv(
                    in_features=current_in_features,
                    out_features=current_in_features,
                    kernel_size=kernel_size,
                    strides=strides,
                    padding=padding,
                    feature_group_count=current_in_features,
                    rngs=rngs,
                )
                # Pointwise convolution
                pointwise = nnx.Conv(
                    in_features=current_in_features,
                    out_features=dim,
                    kernel_size=(1, 1),
                    strides=(1, 1),
                    padding="SAME",
                    rngs=rngs,
                )
                self.layers.append(_DepthwiseSeparableConv(depthwise, pointwise))
            elif use_transpose:
                transpose_layer = nnx.ConvTranspose(
                    in_features=current_in_features,
                    out_features=dim,
                    kernel_size=kernel_size,
                    strides=strides,
                    padding=padding,
                    rngs=rngs,
                )
                self.layers.append(transpose_layer)
            else:
                # Regular or grouped convolution
                conv_layer = nnx.Conv(
                    in_features=current_in_features,
                    out_features=dim,
                    kernel_size=kernel_size,
                    strides=strides,
                    padding=padding,
                    feature_group_count=groups if groups > 1 else 1,
                    rngs=rngs,
                )
                self.layers.append(conv_layer)

            # Batch normalization if requested
            if use_batch_norm:
                bn = nnx.BatchNorm(num_features=dim, rngs=rngs, use_fast_variance=False)
                if self.batch_norms is not None:  # Add check before appending
                    self.batch_norms.append(bn)

            current_in_features = dim

        # Initialize dropout if needed following critical guidelines
        # Note: No type annotation here to avoid making it a static attribute
        if dropout_rate > 0:
            self.dropout = nnx.Dropout(rate=dropout_rate)
        else:
            self.dropout = None

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply CNN to input.

        Args:
            x: Input tensor.
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Output tensor.
        """
        for i, layer in enumerate(self.layers):
            x = layer(x)

            # Apply batch normalization if used - NNX handles training/eval mode automatically
            if self.batch_norms is not None and i < len(self.batch_norms):
                x = self.batch_norms[i](x)

            # Apply activation
            x = self.activation(x)

            # Apply dropout if needed - NNX handles training/eval mode automatically
            if self.dropout is not None:
                x = self.dropout(x, rngs=rngs)

        return x
