"""WaveNet implementation for autoregressive sequence generation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.base import require_rngs
from artifex.generative_models.core.configuration.autoregressive_config import WaveNetConfig
from artifex.generative_models.core.layers import Conv1DResidualBlock
from artifex.generative_models.core.layers._utils import get_activation_function
from artifex.generative_models.models.autoregressive.base import AutoregressiveModel


class CausalConv1D(nnx.Module):
    """Causal 1D convolution that ensures no future information leakage."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kernel_size: int,
        dilation: int = 1,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize causal convolution.

        Args:
            in_features: Number of input channels
            out_features: Number of output channels
            kernel_size: Size of the convolution kernel
            dilation: Dilation factor
            rngs: Random number generators
        """
        super().__init__()

        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation

        self.conv = nnx.Conv(
            in_features=in_features,
            out_features=out_features,
            kernel_size=(kernel_size,),
            strides=(1,),
            padding="CAUSAL",
            kernel_dilation=dilation,
            feature_group_count=1,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        """Apply causal convolution.

        Args:
            x: Input tensor [batch, length, channels]
            **kwargs: Additional keyword arguments

        Returns:
            Output tensor with causal padding applied
        """
        return self.conv(x)


class GatedActivationUnit(nnx.Module):
    """Gated activation unit as used in WaveNet."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize gated activation unit.

        Args:
            channels: Number of channels
            kernel_size: Convolution kernel size
            dilation: Dilation factor
            rngs: Random number generators
        """
        super().__init__()

        self.tanh_conv = CausalConv1D(
            in_features=channels,
            out_features=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            rngs=rngs,
        )

        self.sigmoid_conv = CausalConv1D(
            in_features=channels,
            out_features=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        """Apply gated activation.

        Args:
            x: Input tensor
            **kwargs: Additional keyword arguments

        Returns:
            Output with gated activation applied
        """
        tanh_out = jnp.tanh(self.tanh_conv(x))
        sigmoid_out = nnx.sigmoid(self.sigmoid_conv(x))
        return tanh_out * sigmoid_out


def _without_padding(hidden: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Zero the hidden states [batch, length, channels] of padded positions."""
    return hidden if mask is None else hidden * mask[..., None].astype(hidden.dtype)


class WaveNet(AutoregressiveModel):
    """WaveNet model for autoregressive sequence generation.

    Uses dilated convolutions to capture long-range dependencies
    while maintaining the autoregressive property.

    This model follows the config-based signature pattern:
    __init__(self, config: WaveNetConfig, *, rngs: nnx.Rngs)
    """

    def __init__(
        self,
        config: WaveNetConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize WaveNet model from config.

        Args:
            config: WaveNet configuration dataclass
            rngs: Random number generators
        """
        super().__init__(
            vocab_size=config.vocab_size,
            sequence_length=config.sequence_length,
            rngs=rngs,
        )

        # Store config
        self.config = config

        # Extract parameters from config
        self.residual_channels = config.residual_channels
        self.skip_channels = config.skip_channels
        self.num_blocks = config.num_blocks
        self.num_layers = config.layers_per_block
        self.kernel_size = config.kernel_size
        self.dilation_base = config.dilation_base
        self.use_gated_activation = config.use_gated_activation
        self.activation_fn = get_activation_function(config.activation)

        # Input embedding
        self.input_embedding = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=self.residual_channels,
            rngs=rngs,
        )

        # Initial causal convolution
        self.initial_conv = CausalConv1D(
            in_features=self.residual_channels,
            out_features=self.residual_channels,
            kernel_size=self.kernel_size,
            rngs=rngs,
        )

        # Applied to the input of each residual block
        self.dropout = nnx.Dropout(rate=config.dropout_rate)

        # Residual blocks with increasing dilation
        self.residual_blocks = nnx.List([])
        for block in range(self.num_blocks):
            for layer in range(self.num_layers):
                dilation = self.dilation_base**layer

                residual_block = Conv1DResidualBlock(
                    residual_channels=self.residual_channels,
                    skip_channels=self.skip_channels,
                    kernel_size=self.kernel_size,
                    dilation=dilation,
                    use_gated_activation=self.use_gated_activation,
                    rngs=rngs,
                )
                self.residual_blocks.append(residual_block)

        # Post-processing layers
        self.post_conv1 = nnx.Conv(
            in_features=self.skip_channels,
            out_features=self.skip_channels,
            kernel_size=(1,),
            rngs=rngs,
        )

        self.post_conv2 = nnx.Conv(
            in_features=self.skip_channels,
            out_features=config.vocab_size,
            kernel_size=(1,),
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        mask: jax.Array | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass through WaveNet.

        A padded position is a zero in every hidden layer, as the positions before the start
        of the sequence are, so padding on the left changes no prediction.

        Args:
            x: Input sequences [batch, length]
            rngs: Dropout keys, required to train with dropout
            mask: Boolean padding mask [batch, length], True for a real token
            **kwargs: Additional keyword arguments

        Returns:
            dictionary containing logits and intermediate outputs
        """
        outputs = self.get_intermediate_outputs(x, rngs=rngs, mask=mask)
        return {
            "logits": outputs["logits"],
            "skip_connections": outputs["skip_outputs"],
            "embedded": outputs["embedded"],
        }

    def generate_fast(
        self,
        n_samples: int = 1,
        max_length: int | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        temperature: float = 1.0,
        **kwargs,
    ) -> jax.Array:
        """Fast generation using incremental convolution.

        This is more efficient than the base class implementation
        as it caches intermediate convolution results.

        Args:
            n_samples: Number of samples to generate
            max_length: Maximum generation length
            rngs: Random number generators
            temperature: Sampling temperature
            **kwargs: Additional keyword arguments

        Returns:
            Generated sequences [n_samples, max_length]
        """
        raise NotImplementedError(
            "Incremental cached WaveNet generation is not implemented; use generate(...) instead."
        )

    def compute_receptive_field(self) -> int:
        """Compute the receptive field of the model.

        Returns:
            Size of the receptive field
        """
        return self.config.receptive_field

    def loss_fn(
        self,
        batch: Any,
        model_outputs: dict[str, Any],
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Compute loss for WaveNet.

        Args:
            batch: Input batch
            model_outputs: Model outputs
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Dictionary containing canonical loss terms.
        """
        losses = super().loss_fn(batch, model_outputs, rngs=rngs, **kwargs)
        return {**losses, "receptive_field": self.compute_receptive_field()}

    def get_intermediate_outputs(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        mask: jax.Array | None = None,
    ) -> dict[str, Any]:
        """Run the model and return the activations of every layer.

        Args:
            x: Input sequences [batch, length]
            rngs: Dropout keys, required to train with dropout
            mask: Boolean padding mask [batch, length], True for a real token

        Returns:
            dictionary with intermediate activations
        """
        embedded = self.input_embedding(x)  # [batch, length, residual_channels]
        residual = self.initial_conv(_without_padding(embedded, mask))

        residual_outputs = [residual]
        skip_outputs = []
        for block in self.residual_blocks:
            residual, skip = block(_without_padding(self.dropout(residual, rngs=rngs), mask))
            residual_outputs.append(residual)
            skip_outputs.append(skip)

        skip_sum = jnp.sum(jnp.stack(skip_outputs, axis=0), axis=0)
        post1 = self.post_conv1(self.activation_fn(skip_sum))
        post2 = self.activation_fn(post1)

        return {
            "embedded": embedded,
            "residual_outputs": residual_outputs,
            "skip_outputs": skip_outputs,
            "skip_sum": skip_sum,
            "post1": post1,
            "post2": post2,
            "logits": self.post_conv2(post2),
        }

    def conditional_generate(
        self,
        conditioning: jax.Array,
        n_samples: int = 1,
        max_new_tokens: int = 100,
        *,
        rngs: nnx.Rngs | None = None,
        temperature: float = 1.0,
        **kwargs,
    ) -> jax.Array:
        """Generate sequences conditioned on a prefix.

        Args:
            conditioning: Conditioning sequence [conditioning_length]
            n_samples: Number of samples to generate
            max_new_tokens: Maximum number of new tokens to generate
            rngs: Random number generators
            temperature: Sampling temperature
            **kwargs: Additional keyword arguments

        Returns:
            Generated sequences [n_samples, total_length]
        """
        active_rngs = require_rngs(rngs, "WaveNet.generate_with_conditioning")

        conditioning_length = len(conditioning)
        total_length = conditioning_length + max_new_tokens

        # Initialize sequences with conditioning
        sequences = jnp.zeros((n_samples, total_length), dtype=jnp.int32)
        sequences = sequences.at[:, :conditioning_length].set(
            jnp.tile(conditioning[None, :], (n_samples, 1))
        )

        return self._continue(
            sequences, conditioning_length, rngs=active_rngs, temperature=temperature, **kwargs
        )
