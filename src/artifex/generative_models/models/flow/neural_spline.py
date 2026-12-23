"""Neural Spline Flows implementation.

Based on the paper:
"Neural Spline Flows" by Durkan et al. (2019)
https://arxiv.org/abs/1906.04032

The coupling layers transform their inputs with the monotone rational-quadratic spline of
``distrax.RationalQuadraticSpline``. Its boundary slopes are fixed at one, so the spline joins the
identity map used outside ``[-tail_bound, tail_bound]`` with a continuous derivative.
"""

from collections.abc import Sequence

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from artifex.generative_models.core.configuration import NeuralSplineConfig

from .base import create_coupling_mask, FlowLayer, NormalizingFlow, parse_coupling_mask


class SplineCouplingLayer(FlowLayer):
    """Coupling layer with rational quadratic spline transformation.

    Similar to RealNVP's CouplingLayer but uses spline transformations
    instead of affine transformations. The conditioning network emits, per
    transformed dimension, ``num_bins`` bin widths, ``num_bins`` bin heights
    and ``num_bins + 1`` knot slopes, all unconstrained. All-zero parameters
    give the identity map.
    """

    def __init__(
        self,
        mask: jax.Array | np.ndarray | Sequence[float | int],
        hidden_dims: list[int] | None = None,
        num_bins: int = 8,
        tail_bound: float = 3.0,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize spline coupling layer.

        Args:
            mask: Binary mask; entries set to one condition the spline and pass through unchanged,
                and entries set to zero are transformed.
            hidden_dims: Hidden layer dimensions for conditioning network
            num_bins: Number of spline bins
            tail_bound: Bounds for spline support [-tail_bound, tail_bound]
            rngs: Random number generators
        """
        super().__init__(rngs=rngs)
        if hidden_dims is None:
            hidden_dims = [128, 128]
        self.num_bins = num_bins
        self.tail_bound = tail_bound

        # Pre-compute static indices without concretizing JAX tracers under eval_shape
        self.mask, self._masked_indices, self._unmasked_indices = parse_coupling_mask(mask)
        self.masked_dim = len(self._masked_indices)
        self.unmasked_dim = len(self._unmasked_indices)

        # Output dimension: 3 parameters per bin + 1 for each transformed dimension
        output_dim = self.unmasked_dim * (3 * num_bins + 1)

        # Build conditioning network similar to RealNVP
        self.conditioning_layers = nnx.List([])
        input_dim = self.masked_dim

        for dim in hidden_dims:
            layer = nnx.Linear(in_features=input_dim, out_features=dim, rngs=rngs)
            self.conditioning_layers.append(layer)
            input_dim = dim

        # Output layer for spline parameters
        self.param_out = nnx.Linear(in_features=input_dim, out_features=output_dim, rngs=rngs)

    def _spline(self, conditioning: jax.Array) -> distrax.RationalQuadraticSpline:
        """Build the spline of the transformed dimensions.

        Args:
            conditioning: Masked entries of the layer input, shape ``(batch, masked_dim)``.

        Returns:
            A scalar bijector with batch shape ``(batch, unmasked_dim)``.
        """
        hidden = conditioning
        for layer in self.conditioning_layers:
            hidden = nnx.relu(layer(hidden))

        # One row of widths, heights and knot slopes per transformed dimension
        params = self.param_out(hidden).reshape(-1, self.unmasked_dim, 3 * self.num_bins + 1)
        return distrax.RationalQuadraticSpline(
            params,
            range_min=-self.tail_bound,
            range_max=self.tail_bound,
            boundary_slopes="identity",
        )

    def _couple(self, x: jax.Array, *, inverse: bool) -> tuple[jax.Array, jax.Array]:
        """Transform the unmasked entries of ``x`` by the spline its masked entries define.

        Args:
            x: Layer input of shape ``(batch, ...)``; trailing axes are flattened for the mask.
            inverse: Whether to apply the inverse spline.

        Returns:
            The transformed array, shaped as ``x``, and the log-determinant of each row.
        """
        flat = x.reshape(x.shape[0], -1)
        masked = jnp.array(self._masked_indices)
        unmasked = jnp.array(self._unmasked_indices)

        spline = self._spline(flat[:, masked])
        apply_spline = spline.inverse_and_log_det if inverse else spline.forward_and_log_det
        transformed, log_det = apply_spline(flat[:, unmasked])

        output = flat.at[:, unmasked].set(transformed).reshape(x.shape)
        return output, jnp.sum(log_det, axis=-1)

    def forward(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Forward transformation."""
        return self._couple(x, inverse=False)

    def inverse(self, y: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Inverse transformation."""
        return self._couple(y, inverse=True)


class NeuralSplineFlow(NormalizingFlow):
    """Neural Spline Flow model.

    Implements a normalizing flow using rational quadratic spline transformations
    in coupling layers as described in "Neural Spline Flows" by Durkan et al.
    """

    def __init__(
        self,
        config: NeuralSplineConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Neural Spline Flow.

        Args:
            config: NeuralSpline configuration.
            rngs: Random number generators.

        Raises:
            TypeError: If config is not a NeuralSplineConfig
            ValueError: If rngs is None
        """
        if not isinstance(config, NeuralSplineConfig):
            raise TypeError(f"config must be NeuralSplineConfig, got {type(config).__name__}")

        if rngs is None:
            raise ValueError("rngs must be provided for NeuralSplineFlow initialization")

        # Extract configuration from NeuralSplineConfig
        self.num_layers = config.num_layers
        self.hidden_dims = list(config.coupling_network.hidden_dims)
        self.num_bins = config.num_bins
        self.tail_bound = config.tail_bound

        super().__init__(config, rngs=rngs)

        for i in range(self.num_layers):
            # layer_index=i+1 preserves even-index masking on layer 0 via create_coupling_mask
            mask = create_coupling_mask(self.input_dim, "checkerboard", i + 1)
            self.flow_layers.append(
                SplineCouplingLayer(
                    mask=mask,
                    hidden_dims=self.hidden_dims,
                    num_bins=self.num_bins,
                    tail_bound=self.tail_bound,
                    rngs=rngs,
                )
            )
