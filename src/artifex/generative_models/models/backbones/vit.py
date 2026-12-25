"""Standalone 2D and 3D Vision Transformer (ViT) encoder and patch embedding.

Provides :class:`PatchEmbedding`, :class:`ViTConfig`, and :class:`ViTEncoder`
for spatial and spatiotemporal feature encoding with resolution-adaptive
grid-space positional-embedding interpolation (2D bicubic with antialiasing,
following ``timm``'s ``resample_abs_pos_embed``; 3D trilinear with antialiasing).

References:
    - Dosovitskiy et al. 2021, "An Image is Worth 16x16 Words: Transformers for
      Image Recognition at Scale" (ICLR 2021).
    - Bodnar et al. 2025, "A Foundation Model for the Earth System" (Nature 2025):
      3D patch tokenization across vertical/spatial grids.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument
from artifex.generative_models.core.configuration.validation import (
    validate_dropout_rate,
    validate_positive_float,
    validate_positive_tuple,
)
from artifex.generative_models.core.layers.transformers import TransformerEncoder


PoolingMode = Literal["none", "mean", "cls"]


def _validate_spatial_tuple(values: tuple[int, ...], *, name: str) -> None:
    if len(values) not in (2, 3):
        msg = f"{name} must be a 2D or 3D tuple, got length {len(values)}: {values}"
        raise ValueError(msg)
    validate_positive_tuple(values, name)


class PatchEmbedding(nnx.Module):
    """2D or 3D patch tokenizer with optional spatial-grid positional embeddings.

    Tokenizes channels-last inputs ``(B, H, W, C)`` (2D) or ``(B, D, H, W, C)`` (3D)
    via a strided ``nnx.Conv`` projection. When ``train_grid_shape`` is provided,
    adds a learned spatial positional table stored on the patch grid
    ``(*train_grid_shape, embed_dim)``; at unseen spatial resolutions the table
    is interpolated on the spatial grid in float32/float64 (bicubic for 2D,
    trilinear for 3D, ``antialias=True``) rather than along the flattened token
    sequence. Setting ``train_grid_shape=None`` omits the positional table for
    backbones that supply their own positional encoding (e.g. frozen 2D sincos
    embeddings in :class:`DiffusionTransformer`).
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: tuple[int, int] | tuple[int, int, int],
        train_grid_shape: tuple[int, int] | tuple[int, int, int] | None = None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize 2D or 3D :class:`PatchEmbedding`.

        Args:
            in_channels: Number of input channels ``C``.
            embed_dim: Output token embedding dimension ``D``.
            patch_size: Patch extent per spatial axis (2-tuple or 3-tuple).
            train_grid_shape: Optional patch-grid shape at nominal training
                resolution (matching ``len(patch_size)``). When ``None``, no
                learned positional embedding table is allocated.
            rngs: Flax NNX random number generators.

        Raises:
            ValueError: If ``patch_size`` or ``train_grid_shape`` have invalid
                rank, mismatched rank, or non-positive entries.
        """
        _validate_spatial_tuple(patch_size, name="patch_size")
        if train_grid_shape is not None:
            _validate_spatial_tuple(train_grid_shape, name="train_grid_shape")
            if len(patch_size) != len(train_grid_shape):
                msg = (
                    f"patch_size rank {len(patch_size)} must match "
                    f"train_grid_shape rank {len(train_grid_shape)}"
                )
                raise ValueError(msg)
        in_channels = validate_positive_int(in_channels, "in_channels")
        embed_dim = validate_positive_int(embed_dim, "embed_dim")

        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.train_grid_shape = train_grid_shape
        self.spatial_ndim = len(patch_size)

        self.proj = nnx.Conv(
            in_features=in_channels,
            out_features=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="VALID",
            rngs=rngs,
        )
        self.pos_embed: nnx.Param[jax.Array] | None = (
            nnx.Param(jax.random.normal(rngs.params(), (*train_grid_shape, embed_dim)) * 0.02)
            if train_grid_shape is not None
            else None
        )

    def positional_embedding(self, grid_shape: tuple[int, ...]) -> jax.Array:
        """Return flattened positional embeddings for ``grid_shape``.

        Returns the learned table directly when ``grid_shape == train_grid_shape``
        and applies antialiased spatial interpolation otherwise (bicubic in 2D,
        trilinear in 3D, performed in float32 or float64).

        Args:
            grid_shape: Target patch-grid spatial dimensions.

        Returns:
            Positional embedding array of shape ``(prod(grid_shape), embed_dim)``.

        Raises:
            ValueError: If ``train_grid_shape`` was ``None`` or ``grid_shape`` rank mismatches.
        """
        if self.pos_embed is None:
            msg = "PatchEmbedding was initialized with train_grid_shape=None"
            raise ValueError(msg)
        if len(grid_shape) != self.spatial_ndim:
            msg = f"Expected {self.spatial_ndim}D grid_shape, got {grid_shape}"
            raise ValueError(msg)

        table = self.pos_embed[...]
        num_tokens = math.prod(grid_shape)
        if grid_shape == self.train_grid_shape:
            return table.reshape(num_tokens, self.embed_dim)

        interp_dtype = table.dtype if table.dtype == jnp.float64 else jnp.float32
        method = "bicubic" if self.spatial_ndim == 2 else "linear"
        resized = jax.image.resize(
            table.astype(interp_dtype),
            (*grid_shape, self.embed_dim),
            method=method,
            antialias=True,
        ).astype(table.dtype)
        return resized.reshape(num_tokens, self.embed_dim)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        """Tokenize a 2D ``(B, H, W, C)`` or 3D ``(B, D, H, W, C)`` tensor.

        Args:
            inputs: Channels-last input tensor.

        Returns:
            Patch token sequence of shape ``(B, num_patches, embed_dim)``.

        Raises:
            ValueError: If input rank does not match or spatial dims are not
                divisible by ``patch_size``.
        """
        expected_ndim = self.spatial_ndim + 2
        if inputs.ndim != expected_ndim:
            msg = f"Expected {expected_ndim}D input, got shape {inputs.shape}"
            raise ValueError(msg)
        spatial = inputs.shape[1:-1]
        for dim_size, p_size in zip(spatial, self.patch_size, strict=True):
            if dim_size % p_size != 0:
                msg = (
                    f"Input spatial shape {spatial} must be divisible by "
                    f"patch_size {self.patch_size}"
                )
                raise ValueError(msg)

        patched = self.proj(inputs)
        batch = patched.shape[0]
        grid_shape = patched.shape[1:-1]
        num_tokens = math.prod(grid_shape)
        tokens = patched.reshape(batch, num_tokens, self.embed_dim)
        if self.pos_embed is None:
            return tokens
        pos = self.positional_embedding(grid_shape).astype(tokens.dtype)
        return tokens + pos[None, :, :]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ViTConfig(ConfigDocument):
    """Typed configuration for :class:`ViTEncoder`.

    Attributes:
        in_channels: Input channel count.
        embed_dim: Token embedding dimension.
        depth: Number of Transformer encoder blocks.
        num_heads: Attention head count per block.
        patch_size: 2D or 3D patch dimensions.
        train_grid_shape: Nominal patch-grid shape for learned positional table.
        mlp_ratio: Feed-forward expansion ratio.
        dropout_rate: Feed-forward / residual dropout probability.
        attention_dropout_rate: Attention dropout probability.
        normalize_qk: Enable QK LayerNorm inside attention.
        pooling: Output aggregation mode (``"none"``, ``"mean"``, or ``"cls"``).
    """

    in_channels: int
    embed_dim: int
    depth: int
    num_heads: int
    patch_size: tuple[int, int] | tuple[int, int, int]
    train_grid_shape: tuple[int, int] | tuple[int, int, int]
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    normalize_qk: bool = False
    pooling: PoolingMode = "none"

    def __post_init__(self) -> None:
        """Validate ViT hyperparameters."""
        _validate_spatial_tuple(self.patch_size, name="patch_size")
        _validate_spatial_tuple(self.train_grid_shape, name="train_grid_shape")
        if len(self.patch_size) != len(self.train_grid_shape):
            msg = "patch_size and train_grid_shape must have the same spatial rank"
            raise ValueError(msg)
        object.__setattr__(
            self, "in_channels", validate_positive_int(self.in_channels, "in_channels")
        )
        object.__setattr__(self, "depth", validate_positive_int(self.depth, "depth"))
        object.__setattr__(self, "num_heads", validate_positive_int(self.num_heads, "num_heads"))
        object.__setattr__(self, "embed_dim", validate_positive_int(self.embed_dim, "embed_dim"))
        validate_positive_float(self.mlp_ratio, "mlp_ratio")
        validate_dropout_rate(self.dropout_rate)
        validate_dropout_rate(self.attention_dropout_rate)
        if self.embed_dim % self.num_heads != 0:
            msg = f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            raise ValueError(msg)
        if self.pooling not in ("none", "mean", "cls"):
            msg = f"pooling must be 'none', 'mean', or 'cls', got {self.pooling!r}"
            raise ValueError(msg)


class ViTEncoder(nnx.Module):
    """Standalone 2D/3D Vision Transformer feature encoder.

    Composes :class:`PatchEmbedding` with :class:`TransformerEncoder` (reusing
    Artifex's shared Transformer blocks) and supports dense patch-token output
    (``pooling="none"``), global average pooling (``pooling="mean"``), and
    learned ``[CLS]`` token pooling (``pooling="cls"``). Note: the ``[CLS]``
    token is prepended after spatial positional embedding (``no_embed_class``
    convention as in ``timm``).
    """

    def __init__(self, config: ViTConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize :class:`ViTEncoder`.

        Args:
            config: Typed :class:`ViTConfig`.
            rngs: Flax NNX random number generators.
        """
        self.config = config
        self.patch_embed = PatchEmbedding(
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
            patch_size=config.patch_size,
            train_grid_shape=config.train_grid_shape,
            rngs=rngs,
        )
        self.cls_token = (
            nnx.Param(jax.random.normal(rngs.params(), (1, 1, config.embed_dim)) * 0.02)
            if config.pooling == "cls"
            else None
        )
        self.encoder = TransformerEncoder(
            num_layers=config.depth,
            hidden_dim=config.embed_dim,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
            dropout_rate=config.dropout_rate,
            attention_dropout_rate=config.attention_dropout_rate,
            normalize_qk=config.normalize_qk,
            pos_encoding_type="none",
            rngs=rngs,
        )

    def __call__(
        self,
        inputs: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Encode a 2D or 3D spatial field into patch tokens or pooled features.

        Args:
            inputs: Channels-last tensor ``(B, H, W, C)`` or ``(B, D, H, W, C)``.
            rngs: Optional RNGs forwarded to dropout layers when training.

        Returns:
            Encoded tensor of shape ``(B, num_patches, embed_dim)`` for
            ``pooling="none"`` or ``(B, embed_dim)`` for ``"mean"`` / ``"cls"``.
        """
        tokens = self.patch_embed(inputs)
        if self.cls_token is not None:
            cls_tokens = jnp.broadcast_to(
                self.cls_token[...].astype(tokens.dtype),
                (tokens.shape[0], 1, self.config.embed_dim),
            )
            tokens = jnp.concatenate([cls_tokens, tokens], axis=1)
        encoded = self.encoder(tokens, rngs=rngs)
        if self.config.pooling == "cls":
            return encoded[:, 0, :]
        if self.config.pooling == "mean":
            return jnp.mean(encoded, axis=1)
        return encoded
