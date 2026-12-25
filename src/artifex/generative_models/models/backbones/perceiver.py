"""Generic Perceiver cross-attention latent-bottleneck architecture.

Provides :class:`PerceiverCrossAttentionConfig`, :class:`PerceiverCrossAttentionBlock`,
:class:`PerceiverResamplerConfig`, :class:`PerceiverResampler`,
:class:`PerceiverConfig`, and :class:`Perceiver` (Perceiver IO encoder,
latent processor, and arbitrary-query decoder) in Flax NNX.

Design notes relative to the cited references:
    - Unlike the original Perceiver (Jaegle et al. 2021), latent processor
      blocks use independent per-layer weights (no parameter tying) and
      cross-attention runs as an initial ``encoder_depth`` stack rather than
      interleaved across processor blocks.
    - No built-in Fourier positional encoding is appended to inputs or queries,
      so raw token sequences are processed permutation-invariantly unless the
      caller supplies positional features.
    - :class:`PerceiverResampler` defaults to attending to ``context`` only;
      setting ``attend_to_latents=True`` concatenates ``[context, latents]``
      into keys and values as in Flamingo (Alayrac et al. 2022, Algorithm 1).

References:
    - Jaegle et al. 2021, "Perceiver: General Perception with Iterative
      Attention" (ICML 2021).
    - Jaegle et al. 2022, "Perceiver IO: A General Architecture for Structured
      Inputs & Outputs" (ICLR 2022).
    - Alayrac et al. 2022, "Flamingo: a Visual Language Model for Few-Shot
      Learning" (NeurIPS 2022): PerceiverResampler.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import as_bool_mask
from substrax.validation import validate_non_negative_int, validate_positive_int

from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument
from artifex.generative_models.core.configuration.validation import (
    validate_dropout_rate,
    validate_positive_float,
)
from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention
from artifex.generative_models.core.layers.transformers import (
    attention_dropout_rngs,
    FeedForwardNetwork,
    TransformerEncoder,
)


def _require_divisible(dim: int, num_heads: int, dim_name: str) -> tuple[int, int]:
    """Validate that ``dim`` is positive and evenly divisible by ``num_heads``."""
    dim_int = validate_positive_int(dim, dim_name)
    heads_int = validate_positive_int(num_heads, "num_heads")
    if dim_int % heads_int != 0:
        msg = f"{dim_name} ({dim_int}) must be divisible by num_heads ({heads_int})"
        raise ValueError(msg)
    return dim_int, heads_int


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PerceiverCrossAttentionConfig(ConfigDocument):
    """Typed configuration for :class:`PerceiverCrossAttentionBlock`.

    Attributes:
        query_dim: Query (latent) feature dimension.
        context_dim: Key/value context feature dimension.
        num_heads: Number of attention heads.
        qkv_features: Internal attention projection dimension (defaults to
            ``query_dim``). Must be divisible by ``num_heads``.
        out_features: Output feature dimension (defaults to ``query_dim``).
            Must match ``query_dim`` when ``residual_query=True``.
        mlp_ratio: Feed-forward expansion factor.
        dropout_rate: Dropout probability.
        residual_query: Whether to add input queries across attention.
        normalize_qk: Whether to apply QK LayerNorm inside cross-attention.
    """

    query_dim: int
    context_dim: int
    num_heads: int
    qkv_features: int | None = None
    out_features: int | None = None
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0
    residual_query: bool = True
    normalize_qk: bool = False

    def __post_init__(self) -> None:
        """Validate cross-attention hyperparameters."""
        query_dim = validate_positive_int(self.query_dim, "query_dim")
        context_dim = validate_positive_int(self.context_dim, "context_dim")
        object.__setattr__(self, "query_dim", query_dim)
        object.__setattr__(self, "context_dim", context_dim)
        attn_dim = query_dim if self.qkv_features is None else self.qkv_features
        out_dim = query_dim if self.out_features is None else self.out_features
        out_dim = validate_positive_int(out_dim, "out_features")
        if self.out_features is not None:
            object.__setattr__(self, "out_features", out_dim)
        validate_positive_float(self.mlp_ratio, "mlp_ratio")
        validate_dropout_rate(self.dropout_rate)
        attn_dim, heads_int = _require_divisible(attn_dim, self.num_heads, "qkv_features")
        if self.qkv_features is not None:
            object.__setattr__(self, "qkv_features", attn_dim)
        object.__setattr__(self, "num_heads", heads_int)
        if self.residual_query and out_dim != query_dim:
            msg = (
                f"residual_query=True requires out_features ({out_dim}) == query_dim ({query_dim})"
            )
            raise ValueError(msg)


class PerceiverCrossAttentionBlock(nnx.Module):
    """Pre-norm cross-attention block attending queries to variable-length context.

    Follows Artifex's standard NNX dropout contract: attention and residual
    dropout layers hold no internal RNG stream (``keep_rngs=False``) and switch
    mode via ``.train()`` / ``.eval()`` or ``nnx.view(..., deterministic=True)``.
    """

    def __init__(self, config: PerceiverCrossAttentionConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize :class:`PerceiverCrossAttentionBlock`.

        Args:
            config: Typed :class:`PerceiverCrossAttentionConfig`.
            rngs: Flax NNX random number generators.
        """
        self.config = config
        self.residual_query = config.residual_query
        attn_dim = config.query_dim if config.qkv_features is None else config.qkv_features
        out_dim = config.query_dim if config.out_features is None else config.out_features
        self.query_norm = nnx.LayerNorm(config.query_dim, use_fast_variance=False, rngs=rngs)
        self.context_norm = nnx.LayerNorm(config.context_dim, use_fast_variance=False, rngs=rngs)
        self.cross_attn = nnx.MultiHeadAttention(
            num_heads=config.num_heads,
            in_features=config.query_dim,
            in_kv_features=config.context_dim,
            qkv_features=attn_dim,
            out_features=out_dim,
            dropout_rate=config.dropout_rate,
            decode=False,
            normalize_qk=config.normalize_qk,
            attention_fn=flash_dot_product_attention,
            keep_rngs=False,
            # Fresh block trains, matching nnx.Dropout and TransformerEncoderBlock;
            # .eval() and nnx.view(block, deterministic=True) switch it.
            deterministic=False,
            rngs=rngs,
        )
        self.dropout: nnx.Dropout | None = (
            nnx.Dropout(rate=config.dropout_rate) if config.dropout_rate > 0 else None
        )
        self.ffn_norm = nnx.LayerNorm(out_dim, use_fast_variance=False, rngs=rngs)
        self.ffn = FeedForwardNetwork(
            in_features=out_dim,
            hidden_features=int(out_dim * config.mlp_ratio),
            out_features=out_dim,
            dropout_rate=config.dropout_rate,
            rngs=rngs,
        )

    def __call__(
        self,
        queries: jax.Array,
        context: jax.Array,
        *,
        context_mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Cross-attend ``queries`` to ``context``.

        Rows whose ``context_mask`` is entirely ``False`` are safely guarded
        against ``softmax(-inf)`` NaNs in both forward values and gradients,
        producing a zero cross-attention update for those rows.

        Args:
            queries: Query tensor of shape ``(B, Q, query_dim)``.
            context: Context tensor of shape ``(B, N, context_dim)``.
            context_mask: Optional boolean mask of shape ``(B, N)`` where
                ``True`` marks valid context tokens.
            rngs: Optional RNGs forwarded to dropout when training.

        Returns:
            Updated query tensor of shape ``(B, Q, out_features)``.
        """
        if context_mask is not None:
            mask_bool = as_bool_mask(context_mask)
            has_valid = jnp.any(mask_bool, axis=-1, keepdims=True)
            safe_mask = jnp.where(has_valid, mask_bool, jnp.ones_like(mask_bool))
            attn_mask: jax.Array | None = safe_mask[:, None, None, :]
            # Pre-norm double-where prevents masked NaN/Inf tokens from poisoning LayerNorm
            # statistics or leaking non-finite gradients through context_norm.
            safe_context = jnp.where(mask_bool[..., None], context, jnp.zeros_like(context))
        else:
            has_valid = None
            attn_mask = None
            safe_context = context

        q_norm = self.query_norm(queries)
        ctx_norm = self.context_norm(safe_context)
        attn_out = self.cross_attn(
            q_norm,
            ctx_norm,
            ctx_norm,
            mask=attn_mask,
            rngs=attention_dropout_rngs(self.cross_attn, rngs),
        )
        if has_valid is not None:
            attn_out = jnp.where(has_valid[:, :, None], attn_out, jnp.zeros_like(attn_out))
        if self.dropout is not None:
            attn_out = self.dropout(attn_out, rngs=rngs)

        hidden = queries + attn_out if self.residual_query else attn_out
        return hidden + self.ffn(self.ffn_norm(hidden), rngs=rngs)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PerceiverResamplerConfig(ConfigDocument):
    """Typed configuration for :class:`PerceiverResampler`.

    Attributes:
        latent_dim: Latent feature dimension.
        context_dim: Context feature dimension.
        depth: Number of stacked cross-attention layers.
        num_heads: Attention heads per layer.
        mlp_ratio: Feed-forward expansion ratio.
        dropout_rate: Dropout probability.
        residual_query: Whether cross-attention includes a query skip connection.
        attend_to_latents: When ``True``, concatenates ``[context, latents]``
            along the key/value sequence axis in each layer (Flamingo, Alayrac
            et al. 2022, Algorithm 1). When ``False`` (default), attends to
            ``context`` only.
        normalize_qk: Whether to apply QK LayerNorm inside cross-attention.
    """

    latent_dim: int
    context_dim: int
    depth: int = 1
    num_heads: int = 4
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0
    residual_query: bool = True
    attend_to_latents: bool = False
    normalize_qk: bool = False

    def __post_init__(self) -> None:
        """Validate resampler hyperparameters."""
        object.__setattr__(self, "depth", validate_positive_int(self.depth, "depth"))
        object.__setattr__(
            self, "context_dim", validate_positive_int(self.context_dim, "context_dim")
        )
        validate_positive_float(self.mlp_ratio, "mlp_ratio")
        validate_dropout_rate(self.dropout_rate)
        latent_dim, heads_int = _require_divisible(self.latent_dim, self.num_heads, "latent_dim")
        object.__setattr__(self, "latent_dim", latent_dim)
        object.__setattr__(self, "num_heads", heads_int)


class PerceiverResampler(nnx.Module):
    """Stack of cross-attention blocks compressing variable context into fixed latents.

    When ``config.attend_to_latents=True``, projects ``context`` to
    ``latent_dim`` if needed and concatenates ``[context, latents]`` into keys
    and values at every layer, matching the Flamingo PerceiverResampler
    (Alayrac et al. 2022, Algorithm 1).
    """

    def __init__(self, config: PerceiverResamplerConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize :class:`PerceiverResampler`.

        Args:
            config: Typed :class:`PerceiverResamplerConfig`.
            rngs: Flax NNX random number generators.
        """
        self.config = config
        needs_proj = config.attend_to_latents and config.context_dim != config.latent_dim
        self.context_proj: nnx.Linear | None = (
            nnx.Linear(config.context_dim, config.latent_dim, rngs=rngs) if needs_proj else None
        )
        block_context_dim = config.latent_dim if config.attend_to_latents else config.context_dim
        block_cfg = PerceiverCrossAttentionConfig(
            query_dim=config.latent_dim,
            context_dim=block_context_dim,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
            dropout_rate=config.dropout_rate,
            residual_query=config.residual_query,
            normalize_qk=config.normalize_qk,
        )
        self.layers = nnx.List(
            [PerceiverCrossAttentionBlock(block_cfg, rngs=rngs) for _ in range(config.depth)]
        )

    def __call__(
        self,
        latents: jax.Array,
        context: jax.Array,
        *,
        context_mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Resample ``context`` into ``latents``.

        Args:
            latents: Latent array of shape ``(B, M, latent_dim)``.
            context: Context array of shape ``(B, N, context_dim)``.
            context_mask: Optional boolean mask of shape ``(B, N)``.
            rngs: Optional RNGs forwarded to dropout layers.

        Returns:
            Updated latents of shape ``(B, M, latent_dim)``.
        """
        if context_mask is not None:
            ctx_mask_bool = as_bool_mask(context_mask)
            # Sanitize masked context slots before context_proj so NaN/Inf padding cannot
            # leak gradients into context_proj weights.
            safe_context = jnp.where(ctx_mask_bool[..., None], context, jnp.zeros_like(context))
        else:
            ctx_mask_bool = None
            safe_context = context
        ctx = self.context_proj(safe_context) if self.context_proj is not None else safe_context
        latent_mask = (
            jnp.ones((latents.shape[0], latents.shape[1]), dtype=jnp.bool_)
            if (self.config.attend_to_latents and ctx_mask_bool is not None)
            else None
        )
        full_mask = (
            jnp.concatenate([ctx_mask_bool, latent_mask], axis=1)
            if (ctx_mask_bool is not None and latent_mask is not None)
            else ctx_mask_bool
        )

        out = latents
        for layer in self.layers:
            kv = jnp.concatenate([ctx, out], axis=1) if self.config.attend_to_latents else ctx
            out = layer(out, kv, context_mask=full_mask, rngs=rngs)
        return out


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PerceiverConfig(ConfigDocument):
    """Typed configuration for :class:`Perceiver` (Perceiver IO).

    Attributes:
        input_dim: Input token feature dimension.
        latent_dim: Latent bottleneck dimension.
        num_latents: Number of learned latent tokens ``M``.
        num_heads: Attention head count.
        encoder_depth: Number of input-to-latent cross-attention blocks.
        processor_depth: Number of latent self-attention Transformer blocks
            (independent per-layer weights; no weight sharing).
        mlp_ratio: Feed-forward expansion ratio.
        dropout_rate: Dropout probability.
        query_dim: Optional decoder query feature dimension. When set,
            :meth:`Perceiver.decode` cross-attends queries to processed latents.
        output_dim: Optional output projection dimension for decoded queries
            (defaults to ``query_dim``).
        decoder_residual_query: Whether decoder cross-attention uses a residual
            skip from queries. When ``False`` (default), the decoder projects
            attention outputs to ``latent_dim`` before ``output_proj`` to avoid
            narrowing high-dimensional outputs through a small ``query_dim``.
        normalize_qk: Whether to apply QK LayerNorm across encoder, processor,
            and decoder attention layers.
    """

    input_dim: int
    latent_dim: int
    num_latents: int
    num_heads: int
    encoder_depth: int = 1
    processor_depth: int = 2
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0
    query_dim: int | None = None
    output_dim: int | None = None
    decoder_residual_query: bool = False
    normalize_qk: bool = False

    def __post_init__(self) -> None:
        """Validate Perceiver IO hyperparameters."""
        object.__setattr__(self, "input_dim", validate_positive_int(self.input_dim, "input_dim"))
        object.__setattr__(
            self, "num_latents", validate_positive_int(self.num_latents, "num_latents")
        )
        object.__setattr__(
            self, "encoder_depth", validate_positive_int(self.encoder_depth, "encoder_depth")
        )
        object.__setattr__(
            self,
            "processor_depth",
            validate_non_negative_int(self.processor_depth, "processor_depth"),
        )
        validate_positive_float(self.mlp_ratio, "mlp_ratio")
        validate_dropout_rate(self.dropout_rate)
        latent_dim, heads_int = _require_divisible(self.latent_dim, self.num_heads, "latent_dim")
        object.__setattr__(self, "latent_dim", latent_dim)
        object.__setattr__(self, "num_heads", heads_int)
        if self.query_dim is not None:
            object.__setattr__(
                self, "query_dim", validate_positive_int(self.query_dim, "query_dim")
            )
        if self.output_dim is not None:
            object.__setattr__(
                self, "output_dim", validate_positive_int(self.output_dim, "output_dim")
            )


class Perceiver(nnx.Module):
    """Perceiver IO encoder, latent self-attention processor, and query decoder.

    Uses independent weights across latent processor layers and leaves
    positional or Fourier feature construction to the caller (permutation-
    invariant on raw token sets).
    """

    def __init__(self, config: PerceiverConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize :class:`Perceiver`.

        Args:
            config: Typed :class:`PerceiverConfig`.
            rngs: Flax NNX random number generators.
        """
        self.config = config
        self.latents = nnx.Param(
            jax.random.normal(rngs.params(), (1, config.num_latents, config.latent_dim)) * 0.02
        )
        self.encoder = PerceiverResampler(
            PerceiverResamplerConfig(
                latent_dim=config.latent_dim,
                context_dim=config.input_dim,
                depth=config.encoder_depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout_rate=config.dropout_rate,
                residual_query=True,
                normalize_qk=config.normalize_qk,
            ),
            rngs=rngs,
        )
        self.processor = (
            TransformerEncoder(
                num_layers=config.processor_depth,
                hidden_dim=config.latent_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout_rate=config.dropout_rate,
                attention_dropout_rate=config.dropout_rate,
                normalize_qk=config.normalize_qk,
                pos_encoding_type="none",
                rngs=rngs,
            )
            if config.processor_depth > 0
            else None
        )
        self.decoder: PerceiverCrossAttentionBlock | None
        self.output_proj: nnx.Linear | None
        if config.query_dim is not None:
            decoder_out_dim = (
                config.query_dim if config.decoder_residual_query else config.latent_dim
            )
            self.decoder = PerceiverCrossAttentionBlock(
                PerceiverCrossAttentionConfig(
                    query_dim=config.query_dim,
                    context_dim=config.latent_dim,
                    num_heads=config.num_heads,
                    qkv_features=config.latent_dim,
                    out_features=decoder_out_dim,
                    mlp_ratio=config.mlp_ratio,
                    dropout_rate=config.dropout_rate,
                    residual_query=config.decoder_residual_query,
                    normalize_qk=config.normalize_qk,
                ),
                rngs=rngs,
            )
            out_dim = config.output_dim if config.output_dim is not None else config.query_dim
            self.output_proj = nnx.Linear(decoder_out_dim, out_dim, rngs=rngs)
        else:
            self.decoder = None
            self.output_proj = None

    def encode(
        self,
        inputs: jax.Array,
        *,
        input_mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Encode variable-length ``inputs`` into processed latent tokens.

        Args:
            inputs: Input array of shape ``(B, N, input_dim)``.
            input_mask: Optional boolean mask of shape ``(B, N)``.
            rngs: Optional RNGs for dropout.

        Returns:
            Processed latent array of shape ``(B, num_latents, latent_dim)``.
        """
        batch = inputs.shape[0]
        latents = jnp.broadcast_to(
            self.latents[...].astype(inputs.dtype),
            (batch, self.config.num_latents, self.config.latent_dim),
        )
        latents = self.encoder(latents, inputs, context_mask=input_mask, rngs=rngs)
        if self.processor is not None:
            latents = self.processor(latents, rngs=rngs)
        return latents

    def decode(
        self,
        latents: jax.Array,
        queries: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Decode arbitrary ``queries`` from processed ``latents``.

        Args:
            latents: Processed latents of shape ``(B, num_latents, latent_dim)``.
            queries: Output query array of shape ``(B, Q, query_dim)``.
            rngs: Optional RNGs for dropout.

        Returns:
            Decoded outputs of shape ``(B, Q, output_dim)``.

        Raises:
            ValueError: If the model was configured without ``query_dim``.
        """
        if self.decoder is None or self.output_proj is None:
            msg = "Perceiver was configured with query_dim=None and has no decoder"
            raise ValueError(msg)
        decoded = self.decoder(queries, latents, rngs=rngs)
        return self.output_proj(decoded)

    def __call__(
        self,
        inputs: jax.Array,
        *,
        queries: jax.Array | None = None,
        input_mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Run Perceiver IO forward pass.

        Args:
            inputs: Input token tensor ``(B, N, input_dim)``.
            queries: Optional decoder queries ``(B, Q, query_dim)``. When
                omitted, returns the processed latents ``(B, M, latent_dim)``.
            input_mask: Optional boolean mask ``(B, N)``.
            rngs: Optional RNGs for dropout.

        Returns:
            Decoded outputs ``(B, Q, output_dim)`` if ``queries`` is provided,
            otherwise processed latents ``(B, num_latents, latent_dim)``.
        """
        latents = self.encode(inputs, input_mask=input_mask, rngs=rngs)
        if queries is None:
            return latents
        return self.decode(latents, queries, rngs=rngs)
