"""Hidden layers shared by the energy networks.

Each layer applies its linear map, then an optional normalization, the activation and optional
dropout. A residual layer adds its input to the result, through a projection where the two shapes
differ, as in He et al. 2016, "Deep Residual Learning for Image Recognition",
https://arxiv.org/abs/1512.03385 (option B). Dropout keys are call-time arguments, so every layer
runs in Flax's tree mode.
"""

import dataclasses
import functools
from collections.abc import Callable
from typing import Literal

import jax
from flax import nnx


_MAX_GROUPS = 32


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EnergyBlockOptions:
    """What every hidden layer of an energy network has in common.

    Attributes:
        activation: Activation function.
        use_bias: Whether the linear map and the projection have a bias.
        norm: Normalization after the linear map. Batch normalization makes the energy of a
            training sample depend on its batch; group normalization does not.
        dropout_rate: Share of activations dropped in training mode.
        use_residual: Whether the layer adds its input to its output.
    """

    activation: Callable[[jax.Array], jax.Array] = nnx.silu
    use_bias: bool = True
    norm: Literal["none", "group", "batch"] = "none"
    dropout_rate: float = 0.0
    use_residual: bool = False


def _norm(options: EnergyBlockOptions, num_features: int, rngs: nnx.Rngs) -> nnx.Module | None:
    """Build the normalization the options name."""
    if options.norm == "group":
        num_groups = min(_MAX_GROUPS, num_features)
        return nnx.GroupNorm(
            num_groups=num_groups, num_features=num_features, rngs=rngs, use_fast_variance=False
        )
    if options.norm == "batch":
        return nnx.BatchNorm(num_features, rngs=rngs, use_fast_variance=False)
    return None


class EnergyBlock(nnx.Module):
    """A hidden layer of an energy network, with an optional shortcut."""

    def __init__(
        self,
        linear: nnx.Module,
        projection: nnx.Module | None,
        options: EnergyBlockOptions,
        *,
        num_features: int,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the layer.

        Args:
            linear: Linear map from the input to ``num_features`` features.
            projection: Map of the shortcut to the shape of the output, ``None`` where the shapes
                agree or the layer has no shortcut.
            options: Options of the layer.
            num_features: Number of output features.
            rngs: Keys that initialize the normalizations.
        """
        super().__init__()
        self.activation = options.activation
        self.use_residual = options.use_residual
        self.linear = linear
        self.norm = _norm(options, num_features, rngs)
        self.dropout = nnx.Dropout(options.dropout_rate) if options.dropout_rate > 0.0 else None
        self.projection = projection
        self.projection_norm = None if projection is None else _norm(options, num_features, rngs)

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Apply the layer.

        Args:
            x: Input with its features on the last axis.
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Output with ``num_features`` features on the last axis.
        """
        hidden = self.linear(x)
        if self.norm is not None:
            hidden = self.norm(hidden)
        hidden = self.activation(hidden)
        if self.dropout is not None:
            hidden = self.dropout(hidden, rngs=rngs)
        if not self.use_residual:
            return hidden
        return hidden + self._shortcut(x)

    def _shortcut(self, x: jax.Array) -> jax.Array:
        """Return the input in the shape of the output."""
        if self.projection is None:
            return x
        x = self.projection(x)
        return x if self.projection_norm is None else self.projection_norm(x)


def _block(
    linear: Callable[..., nnx.Module],
    features: tuple[int, int],
    options: EnergyBlockOptions,
    *,
    projection: Callable[..., nnx.Module] | None,
    rngs: nnx.Rngs,
) -> EnergyBlock:
    """Build a block from the constructors of its linear map and its projection."""
    in_features, out_features = features
    return EnergyBlock(
        linear(in_features, out_features, use_bias=options.use_bias, rngs=rngs),
        None
        if projection is None
        else projection(in_features, out_features, use_bias=options.use_bias, rngs=rngs),
        options,
        num_features=out_features,
        rngs=rngs,
    )


def dense_block(
    features: tuple[int, int], options: EnergyBlockOptions, *, rngs: nnx.Rngs
) -> EnergyBlock:
    """Build a fully connected block.

    Args:
        features: Number of input and of output features.
        options: Options of the block.
        rngs: Keys that initialize the parameters.

    Returns:
        The block.
    """
    needs_projection = options.use_residual and features[0] != features[1]
    return _block(
        nnx.Linear,
        features,
        options,
        projection=nnx.Linear if needs_projection else None,
        rngs=rngs,
    )


def conv_block(
    features: tuple[int, int],
    options: EnergyBlockOptions,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    rngs: nnx.Rngs,
) -> EnergyBlock:
    """Build a convolutional block for images of shape ``(batch, height, width, channels)``.

    Args:
        features: Number of input and of output channels.
        options: Options of the block.
        kernel_size: Side of the convolution kernel.
        stride: Stride of the convolution.
        rngs: Keys that initialize the parameters.

    Returns:
        The block.
    """

    def conv(kernel: int) -> Callable[..., nnx.Module]:
        return functools.partial(
            nnx.Conv, kernel_size=(kernel, kernel), strides=(stride, stride), padding="SAME"
        )

    needs_projection = options.use_residual and (features[0] != features[1] or stride != 1)
    return _block(
        conv(kernel_size),
        features,
        options,
        projection=conv(1) if needs_projection else None,
        rngs=rngs,
    )
