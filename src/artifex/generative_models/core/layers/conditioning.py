"""Adaptive conditioning and gated feed-forward backbone layers.

Domain-agnostic transformer and diffusion building blocks:

- :func:`modulate`: Affine adaptive layer-norm modulation ``x * (1 + scale) + shift``.
- :class:`AdaptiveLayerNormModulation`: DiT-style ``adaLN`` / ``adaLN-Zero`` conditioning
  projection producing shift, scale, and gate tensors (Peebles & Xie 2023).
- :class:`AdaLN`: Sigmoid-gated adaptive layer normalization conditioned on an
  auxiliary embedding (Abramson et al. 2024, Algorithm 26).
- :class:`SwiGLU`: SwiGLU gated feed-forward transition block (Shazeer 2020) with
  optional pre-normalization and zero-initialized output projection.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx
from flax.typing import Dtype, PrecisionLike
from substrax.math import promote_dtype


def call_strict_layer_norm(
    norm: nnx.LayerNorm,
    x: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Apply ``nnx.LayerNorm`` safely under ``jax.numpy_dtype_promotion('strict')``.

    Upstream Flax 0.12.12 ``nnx.LayerNorm._compute_stats`` calls unguarded
    ``jnp.promote_types(dtype, jnp.float32)`` for non-float32 inputs.

    Args:
        norm: Flax NNX layer normalization module to invoke.
        x: Input tensor to normalize.
        mask: Optional boolean mask forwarded to ``norm``.

    Returns:
        Normalized tensor with the same shape as ``x``.
    """
    with jax.numpy_dtype_promotion("standard"):
        return norm(x, mask=mask)


class StrictLayerNorm(nnx.Module):
    """Thin adapter invoking an ``nnx.LayerNorm`` under strict JAX dtype promotion."""

    def __init__(self, norm: nnx.LayerNorm) -> None:
        """Initialize the strict-promotion layer normalization adapter.

        Args:
            norm: Flax NNX ``LayerNorm`` instance to wrap without copying attributes.
        """
        super().__init__()
        self.norm = norm

    def __call__(self, x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
        """Apply the wrapped ``LayerNorm`` under scoped standard promotion.

        Args:
            x: Input tensor to normalize.
            mask: Optional boolean mask forwarded to ``self.norm``.

        Returns:
            Normalized tensor with the same shape as ``x``.
        """
        return call_strict_layer_norm(self.norm, x, mask=mask)


def modulate(x: jax.Array, shift: jax.Array, scale: jax.Array) -> jax.Array:
    """Apply affine adaptive layer-norm modulation ``x * (1 + scale) + shift``.

    Args:
        x: Normalized input tensor.
        shift: Additive shift tensor broadcastable to ``x``.
        scale: Multiplicative scale offset broadcastable to ``x``.

    Returns:
        Modulated tensor with the same shape as ``x``.
    """
    x_p, shift_p, scale_p = promote_dtype((x, shift, scale))
    one = jnp.asarray(1.0, dtype=scale_p.dtype)
    return x_p * (one + scale_p) + shift_p


@dataclass(frozen=True)
class AdaptiveLayerNormModulationConfig:
    """Configuration for :class:`AdaptiveLayerNormModulation`."""

    cond_dim: int
    feature_dim: int
    num_chunks: int = 6
    zero_init: bool = True
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    precision: PrecisionLike = None

    def __post_init__(self) -> None:
        """Validate dimensions and chunk count."""
        if self.cond_dim < 1 or self.feature_dim < 1:
            msg = (
                "Dimensions must be >= 1, got "
                f"cond_dim={self.cond_dim}, feature_dim={self.feature_dim}"
            )
            raise ValueError(msg)
        if self.num_chunks < 1:
            msg = f"num_chunks must be >= 1, got {self.num_chunks}"
            raise ValueError(msg)


class AdaptiveLayerNormModulation(nnx.Module):
    """Adaptive layer-norm modulation head (``adaLN`` / ``adaLN-Zero``).

    Maps a conditioning vector ``c`` through ``SiLU -> Linear`` and splits the
    result into ``num_chunks`` equal-width tensors (e.g., 6 chunks for
    ``(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`` in a
    DiT block, or 2 chunks for ``(shift, scale)`` in a final projection).
    """

    def __init__(
        self,
        config: AdaptiveLayerNormModulationConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the adaptive layer-norm modulation projection.

        Args:
            config: Immutable modulation layer configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__()
        self.cond_dim = config.cond_dim
        self.feature_dim = config.feature_dim
        self.num_chunks = config.num_chunks

        kernel_init = (
            nnx.initializers.zeros if config.zero_init else nnx.initializers.lecun_normal()
        )
        self.proj = nnx.Linear(
            config.cond_dim,
            config.num_chunks * config.feature_dim,
            use_bias=True,
            kernel_init=kernel_init,
            bias_init=nnx.initializers.zeros,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )

    def __call__(self, c: jax.Array) -> tuple[jax.Array, ...]:
        """Compute ``num_chunks`` modulation tensors from conditioning ``c``.

        Args:
            c: Conditioning tensor of shape ``(..., cond_dim)``.

        Returns:
            Tuple of ``num_chunks`` arrays each of shape ``(..., feature_dim)``.
        """
        projected = self.proj(nnx.silu(c))
        return tuple(jnp.split(projected, self.num_chunks, axis=-1))


@dataclass(frozen=True)
class AdaLNConfig:
    """Configuration for :class:`AdaLN`."""

    feature_dim: int
    cond_dim: int
    epsilon: float = 1e-5
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    precision: PrecisionLike = None

    def __post_init__(self) -> None:
        """Validate dimensions and epsilon."""
        if self.feature_dim < 1 or self.cond_dim < 1:
            msg = (
                "Dimensions must be >= 1, got "
                f"feature_dim={self.feature_dim}, cond_dim={self.cond_dim}"
            )
            raise ValueError(msg)
        if self.epsilon <= 0.0:
            msg = f"epsilon must be positive, got {self.epsilon}"
            raise ValueError(msg)


class AdaLN(nnx.Module):
    """Sigmoid-gated adaptive layer normalization conditioned on ``c``.

    Computes ``sigmoid(scale_proj(norm_c(c))) * norm_x(x) + shift_proj(norm_c(c))``
    using two-pass variance normalization (``use_fast_variance=False``) for
    numerical stability across mixed precision and ``float64``.
    """

    def __init__(
        self,
        config: AdaLNConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the sigmoid-gated AdaLN module.

        Args:
            config: Immutable AdaLN configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__()
        self.feature_dim = config.feature_dim
        self.cond_dim = config.cond_dim
        self.norm_x = nnx.LayerNorm(
            num_features=config.feature_dim,
            epsilon=config.epsilon,
            use_bias=False,
            use_scale=False,
            use_fast_variance=False,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )
        self.norm_c = nnx.LayerNorm(
            num_features=config.cond_dim,
            epsilon=config.epsilon,
            use_bias=False,
            use_scale=True,
            use_fast_variance=False,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )
        self.scale_proj = nnx.Linear(
            config.cond_dim,
            config.feature_dim,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )
        self.shift_proj = nnx.Linear(
            config.cond_dim,
            config.feature_dim,
            use_bias=False,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, c: jax.Array) -> jax.Array:
        """Normalize ``x`` and modulate it with conditioning ``c``.

        Args:
            x: Primary input tensor of shape ``(..., feature_dim)``.
            c: Conditioning tensor broadcastable to ``(..., cond_dim)``.

        Returns:
            Conditioned tensor of shape ``(..., feature_dim)``.
        """
        x_norm = call_strict_layer_norm(self.norm_x, x)
        c_norm = call_strict_layer_norm(self.norm_c, c)
        scale = jax.nn.sigmoid(self.scale_proj(c_norm))
        shift = self.shift_proj(c_norm)
        scale_p, x_norm_p, shift_p = promote_dtype((scale, x_norm, shift))
        return scale_p * x_norm_p + shift_p


@dataclass(frozen=True)
class SwiGLUConfig:
    """Configuration for :class:`SwiGLU`."""

    in_features: int
    hidden_features: int
    use_pre_norm: bool = True
    use_bias: bool = False
    zero_init_output: bool = False
    epsilon: float = 1e-5
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    precision: PrecisionLike = None

    def __post_init__(self) -> None:
        """Validate dimensions and epsilon."""
        if self.in_features < 1 or self.hidden_features < 1:
            msg = (
                "Feature dimensions must be >= 1, got "
                f"in_features={self.in_features}, hidden_features={self.hidden_features}"
            )
            raise ValueError(msg)
        if self.epsilon <= 0.0:
            msg = f"epsilon must be positive, got {self.epsilon}"
            raise ValueError(msg)


class SwiGLU(nnx.Module):
    """SwiGLU gated feed-forward transition layer (Shazeer 2020).

    Computes ``proj_out(silu(proj_gate(h)) * proj_value(h))`` where ``h`` is
    optionally pre-normalized with two-pass :class:`flax.nnx.LayerNorm`.
    """

    def __init__(
        self,
        config: SwiGLUConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the SwiGLU gated feed-forward block.

        Args:
            config: Immutable SwiGLU configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__()
        self.in_features = config.in_features
        self.hidden_features = config.hidden_features
        self.norm: nnx.LayerNorm | None = (
            nnx.LayerNorm(
                num_features=config.in_features,
                epsilon=config.epsilon,
                use_fast_variance=False,
                dtype=config.dtype,
                param_dtype=config.param_dtype,
                promote_dtype=promote_dtype,
                rngs=rngs,
            )
            if config.use_pre_norm
            else None
        )
        self.proj_gate = nnx.Linear(
            config.in_features,
            config.hidden_features,
            use_bias=config.use_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )
        self.proj_value = nnx.Linear(
            config.in_features,
            config.hidden_features,
            use_bias=config.use_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )
        out_kernel_init = (
            nnx.initializers.zeros if config.zero_init_output else nnx.initializers.lecun_normal()
        )
        self.proj_out = nnx.Linear(
            config.hidden_features,
            config.in_features,
            use_bias=config.use_bias,
            kernel_init=out_kernel_init,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            precision=config.precision,
            promote_dtype=promote_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply the SwiGLU transition to ``x``.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., in_features)``.
        """
        h = call_strict_layer_norm(self.norm, x) if self.norm is not None else x
        return self.proj_out(nnx.silu(self.proj_gate(h)) * self.proj_value(h))
