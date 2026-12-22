"""Tree-Mode Multi-Layer Perceptron (MLP) and Pre-Norm Tabular ResNet backbones.

Provides Flax NNX Tree-Mode (``graph=False``, call-time ``rngs``) feedforward
and residual backbones following ``artifex``'s config-driven design:

* :class:`MLPConfig` / :class:`MLP` — configurable feedforward MLP with
  optional LayerNorm or BatchNorm, call-time dropout, and ``nnx.remat``
  gradient checkpointing.
* :class:`TabularResNetBlockConfig` / :class:`TabularResNetBlock` — pre-norm
  residual block following Gorishniy et al. (*NeurIPS* 2021, "Revisiting Deep
  Learning Models for Tabular Data"):
  ``x + Linear2(Dropout2(Act(Dropout1(Linear1(Norm(x))))))``.
* :class:`ResidualMLPConfig` / :class:`ResidualMLP` — input projection,
  stacked :class:`TabularResNetBlock` modules, final pre-head norm/activation,
  and optional output projection.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from flax.typing import PrecisionLike
from jax.typing import DTypeLike

from artifex.generative_models.core.gradient_checkpointing import apply_remat
from artifex.generative_models.core.layers._utils import get_activation_function


NormKind = Literal["layer", "batch", "none"]
ActivationSpec = str | Callable[[jax.Array], jax.Array]


def _count_params(module: nnx.Module) -> int:
    """Count total scalar elements across all ``nnx.Param`` leaves in ``module``."""
    return int(
        sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(nnx.state(module, nnx.Param)))
    )


def _make_norm(
    norm: NormKind,
    num_features: int,
    *,
    dtype: DTypeLike | None = None,
    param_dtype: DTypeLike = jnp.float32,
    rngs: nnx.Rngs,
) -> nnx.Module | None:
    """Construct a LayerNorm, BatchNorm, or ``None`` normalization layer."""
    if norm == "layer":
        return nnx.LayerNorm(
            num_features=num_features,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            use_fast_variance=False,
        )
    if norm == "batch":
        return nnx.BatchNorm(
            num_features=num_features,
            use_running_average=False,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            use_fast_variance=False,
        )
    if norm == "none":
        return None
    msg = f"Unknown norm kind: {norm!r}. Expected 'layer', 'batch', or 'none'."
    raise ValueError(msg)


def _validate_positive(value: int, name: str) -> None:
    """Raise ``ValueError`` when an integer dimension is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}")


def _validate_norm_kind(norm: str) -> None:
    """Raise ``ValueError`` when ``norm`` is not a supported normalization kind."""
    if norm not in ("layer", "batch", "none"):
        raise ValueError(f"Unknown norm kind: {norm!r}. Expected 'layer', 'batch', or 'none'.")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MLPConfig:
    """Immutable configuration for a Tree-Mode :class:`MLP`.

    Attributes:
        hidden_dims: Output feature dimensions for each layer (non-empty).
        in_features: Input feature dimension for the first linear layer.
        activation: Hidden-layer activation name or callable.
        dropout_rate: Call-time dropout probability in ``[0, 1)``.
        use_bias: Whether linear projections include a bias term.
        output_activation: Optional activation applied to the final layer.
        use_batch_norm: Apply ``nnx.BatchNorm`` after every hidden layer.
        use_layer_norm: Apply ``nnx.LayerNorm`` after every hidden layer.
        use_gradient_checkpointing: Rematerialize each layer via ``nnx.remat``.
        checkpoint_policy: Optional named checkpoint policy for ``apply_remat``.
    """

    hidden_dims: tuple[int, ...]
    in_features: int
    activation: ActivationSpec = "gelu"
    dropout_rate: float = 0.0
    use_bias: bool = True
    output_activation: ActivationSpec | None = None
    use_batch_norm: bool = False
    use_layer_norm: bool = False
    use_gradient_checkpointing: bool = False
    checkpoint_policy: str | None = None

    def __post_init__(self) -> None:
        """Normalize ``hidden_dims`` and validate structural invariants."""
        dims = tuple(int(d) for d in self.hidden_dims)
        object.__setattr__(self, "hidden_dims", dims)
        if not dims:
            raise ValueError("hidden_dims must contain at least one dimension")
        _validate_positive(self.in_features, "in_features")
        for dim in dims:
            _validate_positive(dim, "hidden_dims entry")
        if self.use_batch_norm and self.use_layer_norm:
            raise ValueError("Cannot enable both use_batch_norm and use_layer_norm simultaneously")
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0, 1); got {self.dropout_rate}")


def _build_mlp_components(
    config: MLPConfig,
    *,
    rngs: nnx.Rngs,
) -> tuple[nnx.List[nnx.Linear], nnx.List[nnx.Module], nnx.List[nnx.Dropout]]:
    """Build linear, optional normalization, and call-time dropout lists for :class:`MLP`."""
    layers: list[nnx.Linear] = []
    norms: list[nnx.Module] = []
    dropouts: list[nnx.Dropout] = []

    dims = [config.in_features, *config.hidden_dims]
    num_layers = len(config.hidden_dims)
    norm_kind: NormKind = (
        "batch" if config.use_batch_norm else ("layer" if config.use_layer_norm else "none")
    )
    for i in range(num_layers):
        layers.append(
            nnx.Linear(
                in_features=dims[i],
                out_features=dims[i + 1],
                use_bias=config.use_bias,
                rngs=rngs,
            )
        )
        if norm_kind != "none" and i < num_layers - 1:
            norm_layer = _make_norm(norm_kind, dims[i + 1], rngs=rngs)
            if norm_layer is not None:
                norms.append(norm_layer)
        if config.dropout_rate > 0.0:
            dropouts.append(nnx.Dropout(rate=config.dropout_rate))
    return nnx.List(layers), nnx.List(norms), nnx.List(dropouts)


class MLP(nnx.Module):
    """Tree-Mode configurable Multi-Layer Perceptron (MLP).

    Stores all structural hyperparameters as plain static Python attributes so
    ``nnx.state(mlp)`` contains exclusively JAX arrays (full ``graph=False``
    Tree-Mode compliance), and creates dropout layers without held RNG streams
    so stochasticity always follows call-time ``rngs``.
    """

    def __init__(self, config: MLPConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize the MLP from ``config``.

        Args:
            config: Immutable :class:`MLPConfig` specification.
            rngs: Random number generators for parameter initialization only.
        """
        super().__init__()
        self.config: MLPConfig = config
        self.hidden_dims: tuple[int, ...] = config.hidden_dims
        self.in_features: int = config.in_features
        self.dropout_rate: float = config.dropout_rate
        self.use_batch_norm: bool = config.use_batch_norm
        self.use_layer_norm: bool = config.use_layer_norm
        self.use_gradient_checkpointing: bool = config.use_gradient_checkpointing
        self.checkpoint_policy: str | None = config.checkpoint_policy

        self.activation = get_activation_function(config.activation)
        self.output_activation = (
            get_activation_function(config.output_activation)
            if config.output_activation is not None
            else None
        )
        self.layers, self.batch_norms, self.dropouts = _build_mlp_components(config, rngs=rngs)

    def _forward_layer_impl(
        self,
        x: jax.Array,
        layer_idx: int,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply one linear-norm-activation-dropout layer."""
        x = self.layers[layer_idx](x)
        if layer_idx < len(self.batch_norms):
            x = self.batch_norms[layer_idx](x)

        is_last_layer = layer_idx == len(self.layers) - 1
        if is_last_layer:
            if self.output_activation is not None:
                x = self.output_activation(x)
        else:
            x = self.activation(x)

        if layer_idx < len(self.dropouts):
            x = self.dropouts[layer_idx](x, rngs=rngs)
        return x

    def _forward_layer(
        self,
        x: jax.Array,
        layer_idx: int,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Run one layer, optionally wrapped in ``apply_remat``."""
        if not self.use_gradient_checkpointing:
            return self._forward_layer_impl(x, layer_idx, rngs)

        def forward_fn(x_in: jax.Array, rngs_in: nnx.Rngs | None) -> jax.Array:
            return self._forward_layer_impl(x_in, layer_idx, rngs_in)

        remated_fn = apply_remat(forward_fn, policy=self.checkpoint_policy)
        return remated_fn(x, rngs)

    def __call__(
        self,
        x: jax.Array,
        *,
        return_intermediates: bool = False,
        use_scan: bool = False,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array | tuple[jax.Array, list[jax.Array]]:
        """Run the forward pass through all MLP layers.

        Args:
            x: Input tensor of shape ``(..., in_features)``.
            return_intermediates: When ``True``, also return per-layer outputs.
            use_scan: Run the sequential no-intermediate path when ``True``.
            rngs: Call-time RNGs required during training when ``dropout_rate > 0``.

        Returns:
            Output tensor of shape ``(..., hidden_dims[-1])``, or
            ``(output, intermediates)`` when ``return_intermediates=True``.
        """
        if use_scan or (len(self.layers) >= 8 and not return_intermediates):  # noqa: PLR2004
            for i in range(len(self.layers)):
                x = self._forward_layer_impl(x, i, rngs)
            return x

        intermediates: list[jax.Array] = []
        for i in range(len(self.layers)):
            x = self._forward_layer(x, i, rngs)
            if return_intermediates:
                intermediates.append(x)

        if return_intermediates:
            return x, intermediates
        return x

    def get_num_params(self) -> int:
        """Return total number of trainable scalar parameters in this MLP."""
        return _count_params(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TabularResNetBlockConfig:
    """Immutable configuration for :class:`TabularResNetBlock`.

    Attributes:
        features: Residual stream feature width.
        hidden_features: Inner bottleneck/expansion width (defaults to ``features``).
        activation: Activation name or callable.
        norm: Pre-normalization kind (``"layer"``, ``"batch"``, or ``"none"``).
        dropout_rate: Residual-branch output dropout probability in ``[0, 1)``.
        hidden_dropout_rate: Optional post-activation dropout probability
            (defaults to ``dropout_rate``).
        use_bias: Whether linear projections include a bias vector.
        dtype: Optional computation dtype forwarded to linear and norm layers.
        param_dtype: Parameter storage dtype forwarded to linear and norm layers.
        precision: Optional XLA matmul precision forwarded to ``nnx.Linear``.
    """

    features: int
    hidden_features: int | None = None
    activation: ActivationSpec = "silu"
    norm: NormKind = "layer"
    dropout_rate: float = 0.0
    hidden_dropout_rate: float | None = None
    use_bias: bool = True
    dtype: DTypeLike | None = None
    param_dtype: DTypeLike = jnp.float32
    precision: PrecisionLike = None

    def __post_init__(self) -> None:
        """Validate dimensions, normalization kind, and dropout probabilities."""
        _validate_positive(self.features, "features")
        hidden = self.features if self.hidden_features is None else self.hidden_features
        _validate_positive(hidden, "hidden_features")
        _validate_norm_kind(self.norm)
        h_drop = self.dropout_rate if self.hidden_dropout_rate is None else self.hidden_dropout_rate
        if not 0.0 <= self.dropout_rate < 1.0 or not 0.0 <= h_drop < 1.0:
            raise ValueError("dropout_rate and hidden_dropout_rate must lie in [0, 1)")


class TabularResNetBlock(nnx.Module):
    """Pre-normalization residual MLP block (Gorishniy et al., *NeurIPS* 2021).

    Computes ``x + Linear2(Dropout2(Act(Dropout1(Linear1(Norm(x))))))`` with
    static Python hyperparameters and call-time ``rngs`` for full Tree-Mode
    compatibility.
    """

    def __init__(self, config: TabularResNetBlockConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize a pre-norm tabular residual block.

        Args:
            config: Immutable :class:`TabularResNetBlockConfig` specification.
            rngs: Random number generators for parameter initialization only.
        """
        super().__init__()
        self.config: TabularResNetBlockConfig = config
        self.features: int = config.features
        self.hidden_features: int = (
            config.features if config.hidden_features is None else config.hidden_features
        )
        self.norm_kind: NormKind = config.norm
        self.dropout_rate: float = config.dropout_rate
        self.hidden_dropout_rate: float = (
            config.dropout_rate
            if config.hidden_dropout_rate is None
            else config.hidden_dropout_rate
        )

        self.norm = _make_norm(
            config.norm,
            self.features,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.linear1 = nnx.Linear(
            in_features=self.features,
            out_features=self.hidden_features,
            use_bias=config.use_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            rngs=rngs,
        )
        self.activation = get_activation_function(config.activation)
        self.hidden_dropout = (
            nnx.Dropout(rate=self.hidden_dropout_rate) if self.hidden_dropout_rate > 0.0 else None
        )
        self.linear2 = nnx.Linear(
            in_features=self.hidden_features,
            out_features=self.features,
            use_bias=config.use_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            rngs=rngs,
        )
        self.residual_dropout = (
            nnx.Dropout(rate=self.dropout_rate) if self.dropout_rate > 0.0 else None
        )

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Apply the pre-norm residual block.

        Args:
            x: Input tensor of shape ``(..., features)``.
            rngs: Call-time RNGs required during training when dropout is enabled.

        Returns:
            Output tensor of shape ``(..., features)``.
        """
        h = self.norm(x) if self.norm is not None else x
        h = self.activation(self.linear1(h))
        if self.hidden_dropout is not None:
            h = self.hidden_dropout(h, rngs=rngs)
        h = self.linear2(h)
        if self.residual_dropout is not None:
            h = self.residual_dropout(h, rngs=rngs)
        return x + h


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ResidualMLPConfig:
    """Immutable configuration for :class:`ResidualMLP`.

    Attributes:
        in_features: Input feature dimension.
        hidden_dim: Residual stream width across all blocks.
        num_blocks: Number of stacked :class:`TabularResNetBlock` layers (``>= 1``).
        out_features: Optional output projection width. ``None`` returns the
            normalized ``hidden_dim`` representation directly.
        block_hidden_dim: Inner width of each residual block (defaults to ``hidden_dim``).
        activation: Activation name or callable.
        norm: Pre-normalization kind (``"layer"``, ``"batch"``, or ``"none"``).
        dropout_rate: Residual dropout probability inside each block.
        hidden_dropout_rate: Optional post-activation dropout inside each block.
        use_bias: Whether linear projections include a bias vector.
        dtype: Optional computation dtype forwarded to linear and norm layers.
        param_dtype: Parameter storage dtype forwarded to linear and norm layers.
        precision: Optional XLA matmul precision forwarded to ``nnx.Linear``.
    """

    in_features: int
    hidden_dim: int
    num_blocks: int = 2
    out_features: int | None = None
    block_hidden_dim: int | None = None
    activation: ActivationSpec = "silu"
    norm: NormKind = "layer"
    dropout_rate: float = 0.0
    hidden_dropout_rate: float | None = None
    use_bias: bool = True
    dtype: DTypeLike | None = None
    param_dtype: DTypeLike = jnp.float32
    precision: PrecisionLike = None

    def __post_init__(self) -> None:
        """Validate dimensions, block count, and normalization kind."""
        _validate_positive(self.in_features, "in_features")
        _validate_positive(self.hidden_dim, "hidden_dim")
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1; got {self.num_blocks}")
        if self.out_features is not None:
            _validate_positive(self.out_features, "out_features")
        _validate_norm_kind(self.norm)


class ResidualMLP(nnx.Module):
    """Pre-norm Residual MLP / Tabular ResNet backbone (Gorishniy et al., *NeurIPS* 2021).

    Projects inputs to ``hidden_dim``, applies ``num_blocks`` instances of
    :class:`TabularResNetBlock`, applies final pre-head normalization and
    activation, and optionally projects to ``out_features``. When
    ``out_features is None``, returns the normalized ``hidden_dim`` feature
    representation for downstream task or uncertainty heads.
    """

    def __init__(self, config: ResidualMLPConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize the ResidualMLP backbone from ``config``.

        Args:
            config: Immutable :class:`ResidualMLPConfig` specification.
            rngs: Random number generators for parameter initialization only.
        """
        super().__init__()
        self.config: ResidualMLPConfig = config
        self.in_features: int = config.in_features
        self.hidden_dim: int = config.hidden_dim
        self.num_blocks: int = config.num_blocks
        self.out_features: int | None = config.out_features
        self.norm_kind: NormKind = config.norm

        self.input_proj = nnx.Linear(
            in_features=config.in_features,
            out_features=config.hidden_dim,
            use_bias=config.use_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            rngs=rngs,
        )
        block_cfg = TabularResNetBlockConfig(
            features=config.hidden_dim,
            hidden_features=config.block_hidden_dim,
            activation=config.activation,
            norm=config.norm,
            dropout_rate=config.dropout_rate,
            hidden_dropout_rate=config.hidden_dropout_rate,
            use_bias=config.use_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
        )
        self.blocks: nnx.List[TabularResNetBlock] = nnx.List(
            [TabularResNetBlock(block_cfg, rngs=rngs) for _ in range(config.num_blocks)]
        )
        self.final_norm = _make_norm(
            config.norm,
            config.hidden_dim,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.final_activation = get_activation_function(config.activation)
        self.output_proj = (
            nnx.Linear(
                in_features=config.hidden_dim,
                out_features=config.out_features,
                use_bias=config.use_bias,
                dtype=config.dtype,
                param_dtype=config.param_dtype,
                precision=config.precision,
                rngs=rngs,
            )
            if config.out_features is not None
            else None
        )

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Run the ResidualMLP forward pass.

        Args:
            x: Input tensor of shape ``(..., in_features)``.
            rngs: Call-time RNGs required during training when dropout is enabled.

        Returns:
            Output tensor of shape ``(..., out_features)`` when ``out_features``
            is set, else ``(..., hidden_dim)``.
        """
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, rngs=rngs)
        if self.final_norm is not None:
            h = self.final_norm(h)
        h = self.final_activation(h)
        if self.output_proj is not None:
            h = self.output_proj(h)
        return h

    def get_num_params(self) -> int:
        """Return total number of trainable scalar parameters in this ResidualMLP."""
        return _count_params(self)


__all__ = [
    "ActivationSpec",
    "MLP",
    "MLPConfig",
    "NormKind",
    "ResidualMLP",
    "ResidualMLPConfig",
    "TabularResNetBlock",
    "TabularResNetBlockConfig",
]
