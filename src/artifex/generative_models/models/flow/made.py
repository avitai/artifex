"""Masked Autoencoder for Distribution Estimation (MADE).

This implementation is shared between MAF and IAF models and is based on
the reference implementations from benchmark_VAE and other sources.
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


class MADE(nnx.Module):
    """Masked Autoencoder for Distribution Estimation.

    This is a core building block for autoregressive flows like MAF and IAF.
    It implements an autoregressive neural network with masked weights to
    ensure the autoregressive property.

    Based on the paper "MADE: Masked Autoencoder for Distribution Estimation"
    by Germain et al.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_multiplier: int = 2,
        *,
        rngs: nnx.Rngs,
        order: Sequence[int] | jax.Array | None = None,
        activation: str = "relu",
    ):
        """Initialize MADE.

        Args:
            input_dim: Input dimension
            hidden_dims: Hidden layer dimensions
            output_multiplier: Output dimension multiplier (2 for mean/log_scale)
            rngs: Random number generators
            order: Variable ordering (if None, uses natural ordering)
            activation: Activation function name

        Raises:
            ValueError: If ``order`` is not a 1D integer permutation of ``0..input_dim - 1``.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.output_multiplier = output_multiplier
        self.output_dim = input_dim * output_multiplier

        # Validate and store one host-side variable ordering (permutation of 0..input_dim-1).
        if order is None:
            order_np = np.arange(input_dim, dtype=np.int32)
        else:
            order_np = np.asarray(order)
            if order_np.ndim != 1 or order_np.shape[0] != input_dim:
                raise ValueError(
                    f"order must be a 1D permutation of 0..{input_dim - 1}, "
                    f"got shape {order_np.shape}"
                )
            if not np.issubdtype(order_np.dtype, np.integer):
                raise ValueError(f"order must contain integers, got dtype {order_np.dtype}")
            order_np = order_np.astype(np.int32)
            if not np.array_equal(np.sort(order_np), np.arange(input_dim, dtype=np.int32)):
                raise ValueError(
                    f"order must be a permutation of 0..{input_dim - 1}, got {order_np.tolist()}"
                )
        self.order: tuple[int, ...] = tuple(int(i) for i in order_np.tolist())
        self.inverse_order: tuple[int, ...] = tuple(int(i) for i in np.argsort(order_np).tolist())

        # Build the network with host-computed degrees and masks
        self._build_network(rngs, activation, order_np)

    def _build_network(self, rngs: nnx.Rngs, activation: str, order_np: np.ndarray) -> None:
        """Build the masked network."""
        dims = [self.input_dim, *self.hidden_dims, self.output_dim]
        host_degrees = self._assign_degrees(dims, order_np)
        self.degrees = nnx.List([jnp.asarray(d, dtype=jnp.int32) for d in host_degrees])

        self.layers = nnx.List([])
        for i in range(len(dims) - 1):
            layer = nnx.Linear(
                dims[i],
                dims[i + 1],
                rngs=rngs,
                use_bias=True,
            )
            self.layers.append(layer)

        self.masks = self._create_masks(host_degrees)
        self.activation_name = activation

    def _assign_degrees(self, dims: list[int], order_np: np.ndarray) -> list[np.ndarray]:
        """Assign host NumPy degrees to each unit in the network."""
        degrees: list[np.ndarray] = [order_np]
        min_degree = int(order_np.min())
        max_degree = int(order_np.max()) - 1
        degree_range = max(max_degree - min_degree + 1, 1)
        for dim in dims[1:-1]:
            base = np.arange(min_degree, min_degree + degree_range, dtype=np.int32)
            hidden_degrees = np.tile(base, dim // degree_range + 1)[:dim]
            degrees.append(hidden_degrees)

        output_degrees = np.tile(order_np, self.output_multiplier)
        degrees.append(output_degrees)
        return degrees

    def _create_masks(self, host_degrees: list[np.ndarray]) -> nnx.List:
        """Create masks for each layer to enforce the autoregressive property.

        Following Germain et al. (2015, Eq. 12-13), hidden layers connect
        ``input_degree <= output_degree`` while the output layer enforces the
        strict inequality ``input_degree < output_degree``.
        """
        masks = nnx.List([])
        last_layer = len(host_degrees) - 2

        for i in range(len(host_degrees) - 1):
            input_degrees = host_degrees[i]
            output_degrees = host_degrees[i + 1]
            if i < last_layer:
                mask = input_degrees[:, None] <= output_degrees[None, :]
            else:
                mask = input_degrees[:, None] < output_degrees[None, :]
            masks.append(jnp.asarray(mask, dtype=jnp.float32))

        return masks

    def __call__(self, x: jax.Array, **kwargs) -> tuple[jax.Array, jax.Array]:
        """Forward pass through the masked network.

        Args:
            x: Input tensor of shape (batch_size, input_dim)
            **kwargs: Additional keyword arguments for interface compatibility

        Returns:
            Tuple of (mu, log_alpha) each of shape (batch_size, input_dim)
        """
        h = x

        # Forward through masked layers
        for i, layer in enumerate(self.layers[:-1]):
            # Apply masked linear transformation directly
            masked_weight = layer.kernel * self.masks[i]
            h = h @ masked_weight + layer.bias
            # Apply activation
            if self.activation_name == "relu":
                h = nnx.relu(h)
            elif self.activation_name == "tanh":
                h = jnp.tanh(h)
            elif self.activation_name == "elu":
                h = nnx.elu(h)
            else:
                raise ValueError(f"Unknown activation: {self.activation_name}")

        # Final layer (no activation)
        final_layer = self.layers[-1]
        masked_weight = final_layer.kernel * self.masks[-1]
        h = h @ masked_weight + final_layer.bias

        # Split output into mu and log_alpha
        mu, log_alpha = jnp.split(h, 2, axis=-1)
        return mu, log_alpha


def create_made(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_multiplier: int = 2,
    rngs: nnx.Rngs | None = None,
    **kwargs,
) -> MADE:
    """Factory function to create MADE models.

    Args:
        input_dim: Input dimension
        hidden_dims: Hidden layer dimensions
        output_multiplier: Output dimension multiplier
        rngs: Random number generators
        **kwargs: Additional arguments for MADE

    Returns:
        MADE instance
    """
    if rngs is None:
        rngs = nnx.Rngs(42)

    return MADE(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_multiplier=output_multiplier,
        rngs=rngs,
        **kwargs,
    )
