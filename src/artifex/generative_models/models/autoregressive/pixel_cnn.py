"""PixelCNN implementation for autoregressive image generation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import PixelCNNConfig
from artifex.generative_models.core.layers._utils import get_activation_function
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.tokens import sample_token
from artifex.generative_models.models.autoregressive.base import AutoregressiveModel


def _draw_in_raster_order(
    model: nnx.Module,
    images: jax.Array,
    is_missing: jax.Array,
    key: jax.Array,
    forward_arguments: dict[str, Any],
    **options: Any,
) -> jax.Array:
    """Draw the missing pixels one channel at a time; ``options`` are those of sample_token."""
    batch_size, height, width, channels = images.shape

    def draw(values: jax.Array, position: jax.Array) -> jax.Array:
        logits = model(values.reshape(images.shape), **forward_arguments)["logits"][:, position]
        drawn = sample_token(logits, jax.random.fold_in(key, position), **options)
        return values.at[:, position].set(drawn.astype(values.dtype))

    def visit(values: jax.Array, position: jax.Array) -> tuple[jax.Array, None]:
        missing = is_missing.reshape(-1)[position // channels]
        return jax.lax.cond(missing, draw, lambda kept, _: kept, values, position), None

    values = images.reshape(batch_size, -1)
    positions = jnp.arange(height * width * channels)
    return jax.lax.scan(visit, values, positions)[0].reshape(images.shape)


def _follows_channel_order(
    in_features: int, out_features: int, image_channels: int, *, include_own: bool
) -> jax.Array:
    """Which input features an output feature may read inside one pixel.

    The features of a layer are split into one group per image channel, and a group reads the
    groups of the earlier channels (van den Oord et al. 2016, section 3.4,
    https://arxiv.org/abs/1601.06759).

    Args:
        in_features: Number of input features
        out_features: Number of output features
        image_channels: Number of channels of the image
        include_own: Whether a group also reads its own channel's group

    Returns:
        Boolean array [in_features, out_features]
    """
    in_group = jnp.arange(in_features) * image_channels // in_features
    out_group = jnp.arange(out_features) * image_channels // out_features
    last_group = out_group if include_own else out_group - 1
    return in_group[:, None] <= last_group[None, :]


class MaskedConv2D(nnx.Module):
    """Masked 2D convolution for autoregressive image modeling.

    An output pixel reads the pixels before it in raster order. Inside its own pixel a feature
    reads those of the earlier image channels, and with mask type "B" of its own channel.
    """

    def __init__(  # noqa: PLR0913  # the options of a convolution and those of its mask
        self,
        in_features: int,
        out_features: int,
        kernel_size: tuple[int, int] = (3, 3),
        mask_type: str = "A",
        image_channels: int = 1,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize masked convolution.

        Args:
            in_features: Number of input channels
            out_features: Number of output channels
            kernel_size: Size of the convolution kernel
            mask_type: Type of mask ("A" for first layer, "B" for subsequent layers)
            image_channels: Number of image channels that the features are divided between
            rngs: Random number generators
        """
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.kernel_size = kernel_size
        self.mask_type = mask_type
        self.image_channels = image_channels

        # The kernel's element ``size // 2`` is the output's own pixel. "SAME" places an even
        # kernel one pixel later.
        self.conv = nnx.Conv(
            in_features=in_features,
            out_features=out_features,
            kernel_size=kernel_size,
            padding=[(size // 2, (size - 1) // 2) for size in kernel_size],
            mask=self.mask,
            rngs=rngs,
        )

    @property
    def mask(self) -> jax.Array:
        """The mask of the kernel, 1 where a weight is used.

        Returns:
            Mask array with same shape as kernel
        """
        kh, kw = self.kernel_size
        mask = jnp.ones((kh, kw, self.in_features, self.out_features))

        # Center of the kernel
        center_h, center_w = kh // 2, kw // 2

        # Mask future pixels (below and to the right)
        # Mask all pixels below center
        mask = mask.at[center_h + 1 :, :, :, :].set(0)

        # Mask pixels to the right of center on center row
        mask = mask.at[center_h, center_w + 1 :, :, :].set(0)

        return mask.at[center_h, center_w].set(
            _follows_channel_order(
                self.in_features,
                self.out_features,
                self.image_channels,
                include_own=self.mask_type == "B",
            )
        )

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        """Apply masked convolution.

        Args:
            x: Input tensor [batch, height, width, channels]
            **kwargs: Additional keyword arguments

        Returns:
            Output tensor after masked convolution
        """
        return self.conv(x)


class PixelCNNResidualBlock(nnx.Module):
    """Residual block of two masked convolutions, for features that mask type "A" has passed."""

    def __init__(  # noqa: PLR0913
        self,
        channels: int,
        kernel_size: tuple[int, int] = (3, 3),
        image_channels: int = 1,
        dropout_rate: float = 0.0,
        *,
        activation: str | Callable[[jax.Array], jax.Array] = "relu",
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the PixelCNN residual block.

        Args:
            channels: Number of input and output channels
            kernel_size: Size of the convolution kernels
            image_channels: Number of image channels that the features are divided between
            dropout_rate: Dropout rate between the two convolutions, as in PixelCNN++
            activation: Activation function or name (default ``"relu"``)
            rngs: Random number generators
        """
        super().__init__()
        self.dropout = nnx.Dropout(rate=dropout_rate)
        self.activation_fn = get_activation_function(activation)
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv1 = MaskedConv2D(
            in_features=channels,
            out_features=channels,
            kernel_size=kernel_size,
            mask_type="B",
            image_channels=image_channels,
            rngs=rngs,
        )
        self.conv2 = MaskedConv2D(
            in_features=channels,
            out_features=channels,
            kernel_size=kernel_size,
            mask_type="B",
            image_channels=image_channels,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Apply the residual block to inputs."""
        residual = x
        x = self.activation_fn(self.conv1(x))
        x = self.conv2(self.dropout(x, rngs=rngs))
        return residual + x


class PixelCNN(AutoregressiveModel):
    """PixelCNN model for autoregressive image generation.

    Generates images value by value, in raster order and channel by channel inside a pixel,
    using masked convolutions (van den Oord et al. 2016, https://arxiv.org/abs/1601.06759).
    """

    def __init__(
        self,
        config: PixelCNNConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize PixelCNN model.

        Args:
            config: PixelCNNConfig with model configuration
            rngs: Random number generators

        Raises:
            TypeError: If config is not a PixelCNNConfig or rngs is not an nnx.Rngs
        """
        if not isinstance(config, PixelCNNConfig):
            raise TypeError(f"config must be PixelCNNConfig, got {type(config).__name__}")
        if not isinstance(rngs, nnx.Rngs):
            raise TypeError(f"rngs must be nnx.Rngs, got {type(rngs).__name__}")

        # Extract config values
        image_shape = config.image_shape
        height, width, channels = image_shape

        # For discrete pixel values, vocab_size is typically 256 per channel
        vocab_size = 256
        sequence_length = height * width * channels

        super().__init__(
            vocab_size=vocab_size,
            sequence_length=sequence_length,
            rngs=rngs,
        )

        # Store config
        self.config = config

        # Extract values from config for convenience
        self.image_shape = image_shape
        self.num_layers = config.num_layers
        self.hidden_channels = config.hidden_channels
        self.num_residual_blocks = config.num_residual_blocks
        self.activation_fn = get_activation_function(config.activation)

        # First layer with mask type A
        self.first_conv = MaskedConv2D(
            in_features=channels,
            out_features=self.hidden_channels,
            kernel_size=(7, 7),
            mask_type="A",
            image_channels=channels,
            rngs=rngs,
        )

        kernel_size = (config.kernel_size, config.kernel_size)

        # Hidden layers with mask type B
        self.hidden_convs = nnx.List([])
        for _ in range(self.num_layers - 1):
            self.hidden_convs.append(
                MaskedConv2D(
                    in_features=self.hidden_channels,
                    out_features=self.hidden_channels,
                    kernel_size=kernel_size,
                    mask_type="B",
                    image_channels=channels,
                    rngs=rngs,
                )
            )

        # Residual blocks
        self.residual_blocks = nnx.List([])
        for _ in range(self.num_residual_blocks):
            self.residual_blocks.append(
                PixelCNNResidualBlock(
                    channels=self.hidden_channels,
                    kernel_size=kernel_size,
                    image_channels=channels,
                    dropout_rate=config.dropout_rate,
                    activation=config.activation,
                    rngs=rngs,
                )
            )

        # One output layer for each channel, which reads the features of the channels up to it.
        feature_channel = jnp.arange(self.hidden_channels) * channels // self.hidden_channels
        self.output_convs = nnx.List([])
        for channel in range(channels):
            self.output_convs.append(
                nnx.Conv(
                    in_features=self.hidden_channels,
                    out_features=vocab_size,  # 256 possible values per channel
                    kernel_size=(1, 1),
                    mask=jnp.broadcast_to(
                        (feature_channel <= channel)[None, None, :, None],
                        (1, 1, self.hidden_channels, vocab_size),
                    ),
                    rngs=rngs,
                )
            )

    def __call__(
        self, x: jax.Array, *, rngs: nnx.Rngs | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Forward pass through PixelCNN.

        Args:
            x: Input images [batch, height, width, channels] with integer values [0, 255]
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            dictionary containing logits for each pixel and channel
        """
        # Convert to float and normalize to [0, 1]
        x_float = x / 255.0

        # First masked convolution
        h = self.first_conv(x_float)
        h = self.activation_fn(h)

        # Hidden layers
        for conv in self.hidden_convs:
            h = conv(h)
            h = self.activation_fn(h)

        # Residual blocks
        for block in self.residual_blocks:
            h = block(h, rngs=rngs)

        # Output predictions for each channel
        channel_logits = []
        for output_conv in self.output_convs:
            channel_logit = output_conv(h)
            channel_logits.append(channel_logit)

        # Stack channel predictions
        # Output shape: [batch, height, width, channels, vocab_size]
        logits = jnp.stack(channel_logits, axis=-2)

        # Reshape for compatibility with autoregressive base class
        # [batch, height * width * channels, vocab_size]
        batch_size = logits.shape[0]
        logits_flat = logits.reshape(batch_size, -1, self.vocab_size)

        return {
            "logits": logits_flat,
            "logits_spatial": logits,  # Keep spatial format for convenience
        }

    def generate(
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate images value by value, with the model in inference mode.

        Args:
            n_samples: Number of images to generate
            rngs: Random number generators
            temperature: Sampling temperature
            top_k: Number of most likely values to keep
            top_p: Probability the kept values reach
            **kwargs: Additional keyword arguments of the forward pass

        Returns:
            Integer images [n_samples, height, width, channels]
        """
        height, width, _ = self.image_shape
        return self._draw_pixels(
            jnp.zeros((n_samples, *self.image_shape), dtype=jnp.int32),
            jnp.ones((height, width), dtype=jnp.bool_),
            rngs,
            kwargs,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def _draw_pixels(
        self,
        images: jax.Array,
        is_missing: jax.Array,
        rngs: nnx.Rngs | None,
        forward_arguments: dict[str, Any],
        **options: Any,
    ) -> jax.Array:
        """Draw the missing pixels in raster order, channel by channel.

        Each value is drawn given every value before it, so it takes one forward pass.

        Args:
            images: Integer images [batch, height, width, channels]
            is_missing: Boolean mask [height, width] of the pixels to draw
            rngs: Random number generators (the model's own if None)
            forward_arguments: Additional keyword arguments of the forward pass
            **options: The options of ``sample_token``

        Returns:
            The completed images.
        """
        return run_in_inference_mode(
            _draw_in_raster_order,
            self,
            images,
            is_missing,
            self._get_rng_key(rngs, "sample"),
            forward_arguments,
            **options,
        )

    def loss_fn(
        self,
        batch: Any,
        model_outputs: dict[str, Any],
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute loss for PixelCNN.

        Args:
            batch: Batch of images
            model_outputs: Model outputs
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Dictionary containing canonical loss terms.
        """
        images = self._extract_data_from_batch(batch, ("x", "images"))

        # Get logits in spatial format
        logits_spatial = model_outputs["logits_spatial"]

        # Vectorized cross-entropy loss over all pixels
        # logits_spatial: (batch, H, W, C, num_values)
        # images: (batch, H, W, C) with integer pixel values

        # Compute log softmax over the value dimension
        log_probs_all = nnx.log_softmax(logits_spatial)  # (batch, H, W, C, num_values)

        # Gather log-prob of the target pixel values
        targets = images[..., None]  # (batch, H, W, C, 1)
        per_pixel_log_prob = jnp.take_along_axis(log_probs_all, targets, axis=-1)  # (batch,H,W,C,1)
        per_pixel_log_prob = per_pixel_log_prob.squeeze(-1)  # (batch, H, W, C)

        # Cross-entropy loss is negative log probability
        loss = -jnp.mean(per_pixel_log_prob)

        # Compute accuracy
        predictions = jnp.argmax(logits_spatial, axis=-1)
        accuracy = jnp.mean(predictions == images)

        # Compute bits per dimension (common metric for image models)
        bits_per_dim = loss / jnp.log(2.0)

        return {
            "total_loss": loss,
            "nll_loss": loss,
            "accuracy": accuracy,
            "bits_per_dim": bits_per_dim,
        }

    def log_prob(self, x: jax.Array, *, rngs: nnx.Rngs | None = None, **kwargs: Any) -> jax.Array:
        """Compute log probability of images.

        Args:
            x: Input images [batch, height, width, channels]
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Log probabilities [batch]
        """
        # Get model outputs
        outputs = self(x, rngs=rngs, **kwargs)
        logits_spatial = outputs["logits_spatial"]

        # Vectorized log probability over all pixels
        # logits_spatial: (batch, H, W, C, num_values)
        # x: (batch, H, W, C) with integer pixel values
        log_probs_all = nnx.log_softmax(logits_spatial)  # (batch, H, W, C, num_values)

        targets = x[..., None]  # (batch, H, W, C, 1)
        per_pixel_log_prob = jnp.take_along_axis(log_probs_all, targets, axis=-1).squeeze(-1)

        # Sum over spatial and channel dims to get per-image log probability
        image_log_probs = jnp.sum(per_pixel_log_prob, axis=(1, 2, 3))  # (batch,)

        return image_log_probs

    def sample_with_conditioning(self, *args: Any, **kwargs: Any) -> jax.Array:
        """Refuse a token prefix: an image is conditioned on pixels.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Returns:
            Never returns.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("use inpaint(...) to condition an image on known pixels.")

    def inpaint(  # noqa: PLR0913  # the options of sample_token, by the same names
        self,
        conditioning: jax.Array,
        mask: jax.Array,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Draw the missing pixels of an image, with the model in inference mode.

        Each pixel is drawn given the pixels before it in raster order, kept or drawn. Kept
        pixels that come later do not influence it.

        Args:
            conditioning: Conditioning image [height, width, channels]
            mask: Binary mask [height, width] where 1 = keep, 0 = generate
            n_samples: Number of samples to generate
            rngs: Random number generators
            temperature: Sampling temperature
            top_k: Number of most likely values to keep
            top_p: Probability the kept values reach
            **kwargs: Additional keyword arguments of the forward pass

        Returns:
            Integer images [n_samples, height, width, channels]
        """
        return self._draw_pixels(
            jnp.tile(conditioning[None].astype(jnp.int32), (n_samples, 1, 1, 1)),
            mask == 0,
            rngs,
            kwargs,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
