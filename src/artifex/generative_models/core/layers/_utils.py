"""Shared utility functions for neural network layers.

Provides reusable normalization and parameter processing utilities
used across ResNet, Clifford, and other layer implementations.
"""

import functools
from collections.abc import Callable, Sequence

import jax
from flax import nnx


@functools.lru_cache(maxsize=32)
def get_activation_function(
    activation: str | Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], jax.Array]:
    """Get activation function from string or callable.

    Args:
        activation: Activation function or registered name.

    Returns:
        Callable activation function.

    Raises:
        ValueError: If activation string is not recognized.
    """
    if callable(activation):
        return activation

    activations: dict[str, Callable[[jax.Array], jax.Array]] = {
        "relu": nnx.relu,
        "gelu": nnx.gelu,
        "elu": nnx.elu,
        "leaky_relu": lambda x: nnx.leaky_relu(x, negative_slope=0.01),
        "silu": nnx.silu,
        "swish": nnx.swish,
        "tanh": nnx.tanh,
        "sigmoid": nnx.sigmoid,
        "softmax": nnx.softmax,
        "log_softmax": nnx.log_softmax,
        "identity": lambda x: x,
    }

    if activation not in activations:
        raise ValueError(f"Unknown activation: {activation}. Available: {list(activations.keys())}")

    return activations[activation]


def normalize_size_param(
    size_param: int | Sequence[int],
    spatial_ndim: int,
    param_name: str,
) -> tuple[int, ...]:
    """Normalize kernel_size/stride/dilation to an N-dimensional tuple.

    Args:
        size_param: Integer or sequence of integers.
        spatial_ndim: Number of spatial dimensions.
        param_name: Name of parameter for error messages.

    Returns:
        Tuple of integers with length ``spatial_ndim``.

    Raises:
        ValueError: If size_param has the wrong type or length.
    """
    if isinstance(size_param, int):
        return (size_param,) * spatial_ndim
    if isinstance(size_param, Sequence) and len(size_param) == spatial_ndim:
        return tuple(int(s) for s in size_param)
    raise ValueError(f"{param_name} must be an int or a sequence of {spatial_ndim} ints.")


def create_norm_layer(
    norm_type: str,
    num_features: int,
    *,
    group_norm_num_groups: int = 32,
    rngs: nnx.Rngs,
) -> nnx.Module:
    """Create a single normalization layer.

    Args:
        norm_type: Type of normalization (``'batch'``, ``'layer'``, or ``'group'``).
        num_features: Number of features for the normalization layer.
        group_norm_num_groups: Number of groups for GroupNorm.
        rngs: Random number generators.

    Returns:
        Normalization layer instance.

    Raises:
        ValueError: If norm_type is unknown or features are incompatible with group norm.
    """
    if norm_type == "batch":
        return nnx.BatchNorm(
            num_features=num_features, use_running_average=False, rngs=rngs, use_fast_variance=False
        )
    if norm_type == "layer":
        return nnx.LayerNorm(num_features=num_features, rngs=rngs, use_fast_variance=False)
    if norm_type == "group":
        if num_features % group_norm_num_groups != 0:
            raise ValueError(
                f"Features ({num_features}) must be divisible by "
                f"group_norm_num_groups ({group_norm_num_groups})"
            )
        return nnx.GroupNorm(
            num_groups=group_norm_num_groups,
            num_features=num_features,
            rngs=rngs,
            use_fast_variance=False,
        )
    raise ValueError(f"Unknown norm_type: {norm_type}")


def apply_norm(
    x: jax.Array,
    norm_layer: nnx.Module | None,
    norm_type: str,
    *,
    deterministic: bool | None = None,
) -> jax.Array:
    """Apply a normalization layer with proper dispatch for batch vs. layer/group norm.

    Args:
        x: Input tensor.
        norm_layer: Normalization layer instance, or ``None`` to skip.
        norm_type: Type of normalization (``'batch'``, ``'layer'``, or ``'group'``).
        deterministic: If ``True``, use running averages for batch norm; if ``None``,
            defer to the layer's ``use_running_average`` mode set by ``.train()`` / ``.eval()``.

    Returns:
        Normalized tensor, or input unchanged if ``norm_layer`` is ``None``.
    """
    if norm_layer is None:
        return x
    if norm_type == "batch":
        return norm_layer(x, use_running_average=deterministic)
    return norm_layer(x)
