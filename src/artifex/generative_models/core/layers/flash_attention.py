"""Multi-head attention that dispatches to NVIDIA's fused cuDNN kernel.

:class:`FlashMultiHeadAttention` is a drop-in replacement for
:class:`flax.nnx.MultiHeadAttention`. It subclasses it rather than reimplementing
it, so projections, the decode cache, sown weights and dropout are the reference
implementations. The only thing this module adds is the choice of attention
kernel, plus a ``causal`` convenience flag.

Two capabilities always take the portable XLA path, for reasons documented in
:mod:`artifex.generative_models.core.layers.attention_backend`: sown attention
weights, which a fused kernel never materialises, and live dropout, whose seed
the fused kernel bakes into the compiled executable.

Float64 attention keeps float64. flax's ``dot_product_attention`` delegates to
:func:`jax.nn.dot_product_attention` when dropout is off and no weights are sown,
and that function computes its softmax in float32 whatever the input dtype. The
rule float64-preserving implementations follow is a softmax in
``promote_types(dtype, float32)`` (AlphaFold 3, ``jax/attention/xla_attention.py``;
equinox, ``nn/_attention.py``), so a compute dtype wider than float32 takes flax's
own weights path, whose softmax runs in the input dtype.

Based on:
- Flash Attention paper: https://arxiv.org/abs/2205.14135
- Flash Attention 2: https://arxiv.org/abs/2307.08691
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx.nn.attention import (
    combine_masks,
    dot_product_attention as _nnx_attention,
    dot_product_attention_weights,
)
from flax.typing import Dtype, PrecisionLike, PromoteDtypeFn
from substrax.control_flow import check_batch_size, map_in_chunks
from substrax.math import (
    as_bool_mask,
    promote_dtype as _promote_dtype,
    promote_dtypes,
    working_float_dtype,
)
from substrax.validation import validate_non_negative_int

from artifex.generative_models.core.layers.attention_backend import (
    AttentionBackend,
    local_device_profile,
    select_attention_backend,
    xla_score_matrix_bytes,
)
from artifex.generative_models.core.layers.conditioning import StrictLayerNorm


Array = jax.Array

#: Axis holding the sequence length in ``[batch..., length, heads, depth]``.
SEQUENCE_AXIS = -3


def _sequence_length_mask(
    lengths: Array,
    max_length: int,
) -> Array:
    """Build a ``[batch, length]`` validity mask from per-example lengths."""
    return jnp.arange(max_length, dtype=lengths.dtype)[None, :] < lengths[:, None]


def _padding_mask(
    query_seq_lengths: Array | None,
    key_value_seq_lengths: Array | None,
    query_length: int,
    key_length: int,
) -> Array | None:
    """Express sequence lengths as a broadcastable attention mask.

    The fused kernel consumes the lengths directly; the portable path needs them
    as a mask, because :func:`flax.nnx.nn.attention.dot_product_attention` has no
    sequence-length argument.

    Args:
        query_seq_lengths: Unpadded query lengths, shape ``[batch]``.
        key_value_seq_lengths: Unpadded key/value lengths, shape ``[batch]``.
        query_length: Padded query length.
        key_length: Padded key/value length.

    Returns:
        A ``[batch, 1, query_length, key_length]`` boolean mask, or ``None`` when
        no lengths were supplied.
    """
    if query_seq_lengths is None and key_value_seq_lengths is None:
        return None

    query_valid = (
        _sequence_length_mask(query_seq_lengths, query_length)
        if query_seq_lengths is not None
        else jnp.ones((1, query_length), dtype=bool)
    )
    key_valid = (
        _sequence_length_mask(key_value_seq_lengths, key_length)
        if key_value_seq_lengths is not None
        else jnp.ones((1, key_length), dtype=bool)
    )
    return query_valid[:, None, :, None] & key_valid[:, None, None, :]


def _resolve_causal(is_causal: bool, query_length: int, key_length: int) -> bool:
    """Decide whether ``is_causal`` may be applied to these shapes.

    A causal mask is only meaningful when queries and keys index the same
    positions. During cached decoding a single query attends to the whole cache,
    and ``nnx`` already supplies an ``arange(max_length) <= cache_index`` mask
    that enforces causality; applying ``is_causal`` on top would build a
    ``tril`` of shape ``(1, max_length)`` and wrongly restrict the token to
    position zero.

    Args:
        is_causal: Whether causal masking was requested.
        query_length: Number of query positions.
        key_length: Number of key positions.

    Returns:
        Whether to apply causal masking in the attention kernel.

    Raises:
        ValueError: If causal masking is requested for mismatched lengths that
            are not the cached-decoding case.
    """
    if not is_causal or query_length == key_length:
        return is_causal
    if query_length == 1:
        # Cached decoding: causality already comes from the cache mask.
        return False
    raise ValueError(
        f"Causal masking needs equal query and key lengths, got {query_length} "
        f"and {key_length}. Pass an explicit `mask` for cross-attention."
    )


def _is_wider_than_float32(dtype: Dtype) -> bool:
    """Whether ``jax.nn.dot_product_attention``'s float32 softmax would lose precision."""
    return working_float_dtype(dtype) != jnp.float32


def _uses_flax_weights_path(compute_dtype: Dtype, precision: PrecisionLike) -> bool:
    """Whether XLA attention must bypass ``jax.nn.dot_product_attention``.

    Required for an explicit ``precision``, which ``jax.nn.dot_product_attention`` does not
    accept: flax's ``dot_product_attention`` calls it whenever dropout is off and no weights
    are sown and drops the argument there (``flax/nnx/nn/attention.py`` at flax 0.12.12), so
    float32 matmuls would run at the default precision, TF32 on GPUs from Ampere on. Required
    too for dtypes wider than ``float32`` (to keep ``float64`` softmax) and for narrow dtypes
    (``bfloat16``/``float16``) under ``jax_numpy_dtype_promotion="strict"``, where JAX's XLA
    ``dot_product_attention`` reverse-mode transpose lowers a mixed ``(f32, bf16)``
    ``dot_general`` that raises ``TypePromotionError`` during outer ``jit(grad(...))``.
    """
    if precision is not None or _is_wider_than_float32(compute_dtype):
        return True
    return jax.config.jax_numpy_dtype_promotion == "strict" and compute_dtype != jnp.float32


def _check_dropout_arguments(
    dropout_rate: float, *, deterministic: bool, dropout_rng: Array | None
) -> None:
    """Refuse a dropout rate outside ``[0, 1)`` and live dropout without a key.

    The checks and messages of flax's ``dot_product_attention_weights`` (flax 0.12.9 and
    later), made once before a backend is chosen so that every backend refuses the same
    arguments.

    Args:
        dropout_rate: Attention dropout rate.
        deterministic: Whether dropout is disabled.
        dropout_rng: Key for the dropout mask, or ``None``.

    Raises:
        ValueError: If ``dropout_rate`` is outside ``[0, 1)`` (NaN included), or if dropout
            is live (``deterministic=False`` and a nonzero rate) and ``dropout_rng`` is None.
    """
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in the range [0, 1), got {dropout_rate!r}.")
    if not deterministic and dropout_rate > 0.0 and dropout_rng is None:
        raise ValueError("dropout_rng is required when dropout_rate > 0 and deterministic=False.")


def _check_chunk_size_arguments(
    chunk_size: int | None,
    *,
    module: nnx.Module | None,
    deterministic: bool,
    dropout_rate: float,
) -> int | None:
    """Validate ``chunk_size`` via ``check_batch_size`` and require stateless attention."""
    validated = check_batch_size(chunk_size)
    if validated is not None and (module is not None or (not deterministic and dropout_rate > 0.0)):
        raise ValueError(
            "chunk_size requires stateless attention (no sown weights or live dropout)."
        )
    return validated


def _pad_leading_to_batch(tensor: Array, batch_ndim: int) -> Array:
    """Left-pad a bias/mask tensor with size-1 leading axes up to ``batch_ndim + 3``."""
    target_ndim = batch_ndim + 3
    if tensor.ndim >= target_ndim:
        return tensor
    return tensor.reshape((1,) * (target_ndim - tensor.ndim) + tensor.shape)


def _factored_axis_for_tensor(
    tensor: Array | None,
    batch_shape: tuple[int, ...],
) -> int | None:
    """Return a shared non-unit leading axis when ``tensor`` broadcasts another batch axis."""
    n_lead = len(batch_shape)
    if tensor is None or tensor.ndim > n_lead + 3:
        return None
    lead = _pad_leading_to_batch(tensor, n_lead).shape[:-3]
    pairs = tuple(zip(lead, batch_shape, strict=True))
    if not any(d == 1 < b for d, b in pairs):
        return None
    return next((ax for ax, (d, b) in enumerate(pairs) if d == b > 1), None)


def _first_factored_batch_axis(
    batch_shape: tuple[int, ...],
    bias: Array | None,
    mask: Array | None,
) -> int | None:
    """Return a leading batch axis whose peeling avoids ``O(B*N*H*Q*K)`` bias tiling."""
    if len(batch_shape) < 2:
        return None
    bias_axis = _factored_axis_for_tensor(bias, batch_shape)
    return bias_axis if bias_axis is not None else _factored_axis_for_tensor(mask, batch_shape)


def _resolve_chunked_qkv_dtypes(
    qkv: tuple[Array, Array, Array],
) -> tuple[Array, Array, Array, Dtype, Dtype]:
    """Promote Q/K/V dtypes and float32+ accumulation dtype under strict promotion."""
    query, key, value = qkv
    compute_dtype = promote_dtypes(query.dtype, key.dtype, value.dtype)
    acc_dtype = working_float_dtype(compute_dtype)
    q = query if query.dtype == compute_dtype else jnp.asarray(query, dtype=compute_dtype)
    k = key if key.dtype == compute_dtype else jnp.asarray(key, dtype=compute_dtype)
    v = value if value.dtype == compute_dtype else jnp.asarray(value, dtype=compute_dtype)
    return q, k, v, compute_dtype, acc_dtype


def _can_peel_axis(
    tensor: Array | None,
    batch_shape: tuple[int, ...],
    axis: int,
) -> bool:
    """Whether ``tensor`` can be sliced or squeezed along ``axis`` without invalid shapes."""
    if tensor is None:
        return True
    if tensor.ndim > len(batch_shape) + 3:
        return False
    padded = _pad_leading_to_batch(tensor, len(batch_shape))
    return padded.shape[axis] in (1, batch_shape[axis])


def _unit_batch_axes_to_squeeze(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
) -> tuple[int, ...]:
    """Return compatible unit leading batch axes that can be squeezed safely."""
    query, key, value = qkv
    batch_shape = query.shape[:-3]
    if len(batch_shape) < 2 or key.shape[:-3] != batch_shape or value.shape[:-3] != batch_shape:
        return ()
    unit_axes = tuple(ax for ax, dim in enumerate(batch_shape) if dim == 1)
    if len(unit_axes) == len(batch_shape):
        unit_axes = unit_axes[1:]
    if not unit_axes:
        return ()
    if _tensors_allow_unit_squeeze((bias, mask), batch_shape, unit_axes):
        return unit_axes
    return ()


def _tensors_allow_unit_squeeze(
    tensors: tuple[Array | None, ...],
    batch_shape: tuple[int, ...],
    unit_axes: tuple[int, ...],
) -> bool:
    """Whether every optional broadcast tensor has size 1 on every axis in ``unit_axes``."""
    max_ndim = len(batch_shape) + 3
    for tensor in tensors:
        if tensor is None:
            continue
        if tensor.ndim > max_ndim:
            return False
        padded = _pad_leading_to_batch(tensor, len(batch_shape))
        if any(padded.shape[ax] != 1 for ax in unit_axes):
            return False
    return True


def _squeeze_unit_batch_axes(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
) -> tuple[tuple[Array, Array, Array], Array | None, Array | None, tuple[int, ...] | None]:
    """Squeeze redundant unit leading batch axes while keeping at least one batch axis."""
    unit_axes = _unit_batch_axes_to_squeeze(qkv, bias, mask)
    if not unit_axes:
        return qkv, bias, mask, None
    query, key, value = qkv
    batch_shape = query.shape[:-3]
    q_s = jnp.squeeze(query, axis=unit_axes)
    k_s = jnp.squeeze(key, axis=unit_axes)
    v_s = jnp.squeeze(value, axis=unit_axes)
    b_s = (
        jnp.squeeze(_pad_leading_to_batch(bias, len(batch_shape)), axis=unit_axes)
        if bias is not None
        else None
    )
    m_s = (
        jnp.squeeze(_pad_leading_to_batch(mask, len(batch_shape)), axis=unit_axes)
        if mask is not None
        else None
    )
    return (q_s, k_s, v_s), b_s, m_s, batch_shape


def _prepare_factored_operand(
    tensor: Array | None,
    batch_shape: tuple[int, ...],
    axis: int,
) -> tuple[Array | None, int | None]:
    """Prepare ``bias`` or ``mask`` for mapping over ``axis`` without broadcasting it."""
    if tensor is None:
        return None, None
    padded = _pad_leading_to_batch(tensor, len(batch_shape))
    if padded.shape[axis] == batch_shape[axis]:
        return padded, axis
    return jnp.squeeze(padded, axis=axis), None


def _peelable_factored_axis(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
) -> int | None:
    """Return a peelable factored batch axis when all operands have valid broadcast shapes."""
    query, key, value = qkv
    batch_shape = query.shape[:-3]
    if len(batch_shape) < 2 or key.shape[:-3] != batch_shape or value.shape[:-3] != batch_shape:
        return None
    factored_axis = _first_factored_batch_axis(batch_shape, bias, mask)
    if factored_axis is None:
        return None
    if _can_peel_axis(bias, batch_shape, factored_axis) and _can_peel_axis(
        mask, batch_shape, factored_axis
    ):
        return factored_axis
    return None


def _move_optional_axis(
    tensor: Array | None, axis: int | None
) -> tuple[Array | None, Array | None]:
    """Split an optional operand into ``(mapped_array, constant_array)`` for ``jax.lax.map``."""
    if tensor is None:
        return None, None
    if axis is None:
        return None, tensor
    return jnp.moveaxis(tensor, axis, 0), None


def _split_chunked_operand(
    tensor: Array | None,
    batch_shape: tuple[int, ...],
    flat_batch: int,
) -> tuple[Array | None, Array | None]:
    """Split ``bias`` or ``mask`` into ``(per_batch_mapped, shared_batch_1)`` for chunking."""
    if tensor is None:
        return None, None
    padded = _pad_leading_to_batch(tensor, len(batch_shape))
    if all(dim == 1 for dim in padded.shape[:-3]):
        return None, padded.reshape((1, *padded.shape[-3:]))
    expanded = jnp.broadcast_to(padded, (*batch_shape, *padded.shape[-3:]))
    return expanded.reshape((flat_batch, *padded.shape[-3:])), None


def _promote_shared_bias(bias: Array) -> tuple[Array, Dtype]:
    """Promote a narrow floating shared bias to float32 for float32 scan cotangent accumulation."""
    orig_dtype = bias.dtype
    if jnp.issubdtype(orig_dtype, jnp.floating):
        accum_dtype = working_float_dtype(bias)
        if accum_dtype != orig_dtype:
            return bias.astype(accum_dtype), orig_dtype
    return bias, orig_dtype


def _map_chunked_attention(
    qkv: tuple[Array, Array, Array],
    modifiers: tuple[Array | None, Array | None],
    leaf_fn: Callable[
        [tuple[Array, Array, Array], Array | None, Array | None, tuple[Array | None, ...]],
        Array,
    ],
    *,
    chunk_size: int | None,
    per_batch_extras: tuple[Array | None, ...] = (),
) -> Array:
    """Subbatch attention operands with ``map_in_chunks``, keeping batch-1 inputs whole.

    When a shared batch-1 floating ``bias`` is narrower than ``float32`` (such as
    ``bfloat16`` or ``float16``), it is promoted to ``float32`` via
    :func:`substrax.math.working_float_dtype` before :func:`map_in_chunks` and cast back
    to its compute dtype inside each chunk. Because ``jax.lax.scan``'s transpose carries
    closed-over constant cotangents in the constant's own dtype (``jax-ml/jax#27144``),
    promoting above the loop accumulates the shared bias gradient across chunks in
    ``float32`` (matching ``optax.MultiSteps``' ``float32`` accumulator) and casts once
    back to the bias dtype on exit. The boolean ``mask`` has no cotangent and is left
    unchanged.
    """
    query, key, value = qkv
    bias, mask = modifiers
    batch_shape = query.shape[:-3]
    flat_batch = math.prod(batch_shape)
    if chunk_size is None or flat_batch <= chunk_size:
        return leaf_fn(qkv, bias, mask, per_batch_extras)
    q_flat = query.reshape((flat_batch, *query.shape[-3:]))
    k_flat = key.reshape((flat_batch, *key.shape[-3:]))
    v_flat = value.reshape((flat_batch, *value.shape[-3:]))
    b_map, b_shared = _split_chunked_operand(bias, batch_shape, flat_batch)
    m_map, m_shared = _split_chunked_operand(mask, batch_shape, flat_batch)
    b_shared_pair = None if b_shared is None else _promote_shared_bias(b_shared)

    def _chunk_item(
        item: tuple[Array, Array, Array, Array | None, Array | None, tuple[Array | None, ...]],
    ) -> Array:
        qi, ki, vi, bi, mi, extras_i = item
        shared_bias = None if b_shared_pair is None else b_shared_pair[0].astype(b_shared_pair[1])
        return leaf_fn(
            (qi[None], ki[None], vi[None]),
            shared_bias if bi is None else bi[None],
            m_shared if mi is None else mi[None],
            tuple(None if ex is None else ex[None] for ex in extras_i),
        )[0]

    mapped = map_in_chunks(
        _chunk_item,
        (q_flat, k_flat, v_flat, b_map, m_map, per_batch_extras),
        batch_size=chunk_size,
    )
    return mapped.reshape((*batch_shape, *mapped.shape[-3:]))


def _dispatch_with_factored_batch(
    qkv: tuple[Array, Array, Array],
    modifiers: tuple[Array | None, Array | None],
    fn: Callable[[tuple[Array, Array, Array], Array | None, Array | None], Array],
    *,
    use_lax_map: bool = False,
    chunk_size: int | None = None,
) -> Array:
    """Squeeze unit batch axes and peel factored batch axes without tiling bias/mask.

    Eliminates ``O(B_0 * B_1 * H * T * S)`` bias/mask broadcast materialization across all
    stateless attention backends (cuDNN, chunked XLA, Flax weights, and standard XLA),
    including unit outer batch shapes such as ``B=(1,)`` and ``B=(1, 2)``. Uses ``jax.vmap``
    on XLA and chunked paths to preserve batch parallelism, and ``jax.lax.map`` on cuDNN where
    JAX's cuDNN batcher rejects a batched broadcast bias. When ``chunk_size`` is set, leaves
    with ``flat_batch > chunk_size`` are subbatched via :func:`substrax.control_flow.map_in_chunks`
    while keeping batch-1 ``bias`` and ``mask`` inputs whole.
    """
    bias, mask = modifiers
    qkv_s, bias_s, mask_s, orig_batch = _squeeze_unit_batch_axes(qkv, bias, mask)
    if orig_batch is not None:
        out = _dispatch_with_factored_batch(
            qkv_s,
            (bias_s, mask_s),
            fn,
            use_lax_map=use_lax_map,
            chunk_size=chunk_size,
        )
        return out.reshape((*orig_batch, *out.shape[-3:]))

    factored_axis = _peelable_factored_axis(qkv, bias, mask)
    if factored_axis is None:
        return _map_chunked_attention(
            qkv,
            (bias, mask),
            lambda sub_qkv, sub_b, sub_m, _extras: fn(sub_qkv, sub_b, sub_m),
            chunk_size=chunk_size,
        )

    query, key, value = qkv
    batch_shape = query.shape[:-3]
    b_op, b_axis = _prepare_factored_operand(bias, batch_shape, factored_axis)
    m_op, m_axis = _prepare_factored_operand(mask, batch_shape, factored_axis)

    if not use_lax_map:
        return jax.vmap(
            lambda qi, ki, vi, bi, mi: _dispatch_with_factored_batch(
                (qi, ki, vi), (bi, mi), fn, use_lax_map=False, chunk_size=chunk_size
            ),
            in_axes=(factored_axis, factored_axis, factored_axis, b_axis, m_axis),
            out_axes=factored_axis,
        )(query, key, value, b_op, m_op)

    b_m, b_const = _move_optional_axis(b_op, b_axis)
    m_m, m_const = _move_optional_axis(m_op, m_axis)

    def _slice_fn(
        item: tuple[Array, Array, Array, Array | None, Array | None],
    ) -> Array:
        qi, ki, vi, bi, mi = item
        return _dispatch_with_factored_batch(
            (qi, ki, vi),
            (bi if bi is not None else b_const, mi if mi is not None else m_const),
            fn,
            use_lax_map=True,
            chunk_size=chunk_size,
        )

    mapped = jax.lax.map(
        _slice_fn,
        (
            jnp.moveaxis(query, factored_axis, 0),
            jnp.moveaxis(key, factored_axis, 0),
            jnp.moveaxis(value, factored_axis, 0),
            b_m,
            m_m,
        ),
    )
    return jnp.moveaxis(mapped, 0, factored_axis)


def _contract_with_values(
    weights: Array,
    value: Array,
    precision: PrecisionLike,
    *,
    preferred_element_type: Dtype | None = None,
) -> Array:
    """Weight the values by attention weights, as flax's ``dot_product_attention`` does.

    A port of the contraction flax uses when dropout is on or weights are sown
    (``flax/nnx/nn/attention.py:316-343`` at flax 0.12.12), grouped-query attention
    included: there the weights carry more heads than the values, a whole multiple of them.
    """
    query_heads, value_heads = weights.shape[-3], value.shape[-2]
    if query_heads == value_heads:
        return jnp.einsum(
            "...hqk,...khd->...qhd",
            weights,
            value,
            precision=precision,
            preferred_element_type=preferred_element_type,
        )
    if query_heads % value_heads != 0:
        raise ValueError(
            f"Query heads ({query_heads}) must be multiple of Value heads ({value_heads})"
        )
    repeats = query_heads // value_heads
    weights = weights.reshape((*weights.shape[:-3], value_heads, repeats, *weights.shape[-2:]))
    out = jnp.einsum(
        "...hgqk,...khd->...qhgd",
        weights,
        value,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
    return out.reshape((*out.shape[:-3], query_heads, out.shape[-1]))


def _broadcast_bias_or_mask_seq(
    tensor: Array,
    *,
    batch_shape: tuple[int, ...],
    q_len: int,
    kv_len: int,
) -> Array:
    """Broadcast leading batch dims and ``(q_len, kv_len)`` to match cuDNN layout checks."""
    head_dim = tensor.shape[-3]
    leading = tensor.shape[:-3]
    if leading and leading != batch_shape:
        # Preserve broadcastable batch-1 if every leading axis is 1; else broadcast to batch_shape.
        if all(d == 1 for d in leading):
            target_lead: tuple[int, ...] = (1,)
            tensor = tensor.reshape((1, head_dim, tensor.shape[-2], tensor.shape[-1]))
        else:
            target_lead = batch_shape
            tensor = jnp.broadcast_to(
                tensor, (*batch_shape, head_dim, tensor.shape[-2], tensor.shape[-1])
            )
    else:
        target_lead = leading
    flat_batch = 1
    for d in target_lead:
        flat_batch *= d
    tensor = tensor.reshape((flat_batch, head_dim, tensor.shape[-2], tensor.shape[-1]))
    return jnp.broadcast_to(tensor, (flat_batch, head_dim, q_len, kv_len))


def _pad_odd_cudnn_inputs(
    q: Array,
    k: Array,
    v: Array,
    b: Array,
    m: Array | None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pad odd query or key lengths by 1 with masked key slots for cuDNN biased backward."""
    orig_q_len, orig_kv_len = q.shape[1], k.shape[1]
    pad_q, pad_k = orig_q_len % 2, orig_kv_len % 2
    if pad_q:
        q = jnp.pad(q, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
    if pad_k:
        k = jnp.pad(k, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
    b_pad = jnp.pad(b, ((0, 0), (0, 0), (0, pad_q), (0, pad_k)))
    if m is None:
        valid_k = jnp.arange(orig_kv_len + pad_k) < orig_kv_len
        m_pad = jnp.broadcast_to(
            valid_k[None, None, None, :],
            (1, 1, orig_q_len + pad_q, orig_kv_len + pad_k),
        )
    else:
        m_pad = jnp.pad(m, ((0, 0), (0, 0), (0, pad_q), (0, pad_k)), constant_values=False)
    return q, k, v, b_pad, m_pad


def _prepare_cudnn_inputs(
    query: Array,
    key: Array,
    value: Array,
    bias: Array | None,
    mask: Array | None,
) -> tuple[Array, Array, Array, Array | None, Array | None, tuple[int, ...], int]:
    """Adapt arbitrary-batch, broadcast-mask, and odd-length biased inputs for cuDNN.

    Guards three constraints in ``jax._src.cudnn.fused_attention_stablehlo``:
    1. Flattens arbitrary leading batch dims ``*B`` into 4D ``(B_flat, T, H, D)``.
    2. Broadcasts ``bias`` and ``mask`` along ``(T, S)`` (cuDNN rejects ``bT != qT``
       or ``bS != vS``).
    3. Pads odd ``T`` or ``S`` by 1 when ``bias is not None`` and masks out the
       padded key slot with ``False`` so cuDNN backward accepts arbitrary odd
       sequence lengths without raising ``NotImplementedError``.
    """
    batch_shape = query.shape[:-3]
    orig_q_len, orig_kv_len = query.shape[-3], key.shape[-3]
    flat_batch = 1
    for d in batch_shape:
        flat_batch *= d

    q = query.reshape((flat_batch, orig_q_len, query.shape[-2], query.shape[-1]))
    k = key.reshape((flat_batch, orig_kv_len, key.shape[-2], key.shape[-1]))
    v = value.reshape((flat_batch, orig_kv_len, value.shape[-2], value.shape[-1]))

    b = (
        _broadcast_bias_or_mask_seq(
            bias, batch_shape=batch_shape, q_len=orig_q_len, kv_len=orig_kv_len
        )
        if bias is not None
        else None
    )
    m = (
        _broadcast_bias_or_mask_seq(
            as_bool_mask(mask),
            batch_shape=batch_shape,
            q_len=orig_q_len,
            kv_len=orig_kv_len,
        )
        if mask is not None
        else None
    )
    if b is not None and (orig_q_len % 2 != 0 or orig_kv_len % 2 != 0):
        q, k, v, b, m = _pad_odd_cudnn_inputs(q, k, v, b, m)

    return q, k, v, b, m, batch_shape, orig_q_len


@dataclass(frozen=True)
class _ChunkSpec:
    """Static tiling geometry for chunked online-softmax attention."""

    batch_shape: tuple[int, ...]
    flat_batch: int
    q_heads: int
    q_len: int
    kv_len: int
    q_cs: int
    k_cs: int
    pad_q: int
    pad_k: int
    acc_dtype: Dtype


def _tile_chunked_qkv(
    q: Array,
    k: Array,
    v: Array,
    spec: _ChunkSpec,
    scale: float | None,
) -> tuple[Array, Array, Array]:
    """Scale, repeat GQA heads, pad, and tile Q/K/V into scan-major chunk sequences."""
    head_dim = q.shape[-1]
    kv_heads, val_dim = k.shape[-2], v.shape[-1]
    if spec.q_heads % kv_heads != 0:
        msg = f"Query heads ({spec.q_heads}) must be a multiple of KV heads ({kv_heads})"
        raise ValueError(msg)
    if kv_heads != spec.q_heads:
        repeats = spec.q_heads // kv_heads
        k = jnp.repeat(k, repeats, axis=-2)
        v = jnp.repeat(v, repeats, axis=-2)

    logit_scale = (1.0 / (head_dim**0.5)) if scale is None else float(scale)
    q_flat = (q * jnp.asarray(logit_scale, dtype=q.dtype)).reshape(
        (spec.flat_batch, spec.q_len, spec.q_heads, head_dim)
    )
    k_flat = k.reshape((spec.flat_batch, spec.kv_len, spec.q_heads, head_dim))
    v_flat = v.reshape((spec.flat_batch, spec.kv_len, spec.q_heads, val_dim))

    if spec.pad_q:
        q_flat = jnp.pad(q_flat, ((0, 0), (0, spec.pad_q), (0, 0), (0, 0)))
    if spec.pad_k:
        k_flat = jnp.pad(k_flat, ((0, 0), (0, spec.pad_k), (0, 0), (0, 0)))
        v_flat = jnp.pad(v_flat, ((0, 0), (0, spec.pad_k), (0, 0), (0, 0)))

    num_q = (spec.q_len + spec.pad_q) // spec.q_cs
    num_k = (spec.kv_len + spec.pad_k) // spec.k_cs
    q_seq = jnp.swapaxes(
        q_flat.reshape((spec.flat_batch, num_q, spec.q_cs, spec.q_heads, head_dim)), 0, 1
    )
    k_seq = jnp.swapaxes(
        k_flat.reshape((spec.flat_batch, num_k, spec.k_cs, spec.q_heads, head_dim)), 0, 1
    )
    v_seq = jnp.swapaxes(
        v_flat.reshape((spec.flat_batch, num_k, spec.k_cs, spec.q_heads, val_dim)), 0, 1
    )
    return q_seq, k_seq, v_seq


@dataclass(frozen=True)
class _TiledBroadcast:
    """Tiled bias or mask preserving size-1 broadcast axes without ``O(B*H*Q*S)`` expansion."""

    array: Array
    scan_q: bool
    scan_k: bool


def _normalize_broadcast_4d(
    tensor: Array,
    spec: _ChunkSpec,
) -> tuple[Array, int, int]:
    """Validate and normalize a broadcastable bias/mask tensor to 4D ``(B', H', Q', K')``."""
    target_ndim = len(spec.batch_shape) + 3
    if tensor.ndim > target_ndim:
        msg = (
            f"Attention bias/mask rank {tensor.ndim} exceeds target rank {target_ndim} "
            f"for batch_shape={spec.batch_shape}"
        )
        raise ValueError(msg)
    padded = tensor.reshape((1,) * (target_ndim - tensor.ndim) + tensor.shape)
    if all(dim == 1 for dim in padded.shape[:-3]):
        batch_dim = 1
        arr = padded.reshape((1, *padded.shape[-3:]))
    else:
        arr = jnp.broadcast_to(padded, (*spec.batch_shape, *padded.shape[-3:])).reshape(
            (spec.flat_batch, *padded.shape[-3:])
        )
        batch_dim = spec.flat_batch

    head_dim, q_dim, k_dim = arr.shape[1], arr.shape[2], arr.shape[3]
    axis_checks = (
        ("head", head_dim, spec.q_heads),
        ("query", q_dim, spec.q_len),
        ("key", k_dim, spec.kv_len),
    )
    for label, dim, expected in axis_checks:
        if dim not in (1, expected):
            msg = f"Attention bias/mask {label} axis {dim} incompatible with size {expected}"
            raise ValueError(msg)
    return arr, batch_dim, head_dim


def _tile_broadcast_4d(
    tensor: Array,
    spec: _ChunkSpec,
    *,
    pad_value: float | bool,
) -> _TiledBroadcast:
    """Pad and tile only non-unit query/key axes, keeping broadcast axes at size 1."""
    arr, batch_dim, head_dim = _normalize_broadcast_4d(tensor, spec)
    scan_q = arr.shape[2] != 1
    scan_k = arr.shape[3] != 1
    pad_q = spec.pad_q if scan_q else 0
    pad_k = spec.pad_k if scan_k else 0
    if pad_q or pad_k:
        arr = jnp.pad(
            arr,
            ((0, 0), (0, 0), (0, pad_q), (0, pad_k)),
            constant_values=pad_value,
        )

    num_q = (spec.q_len + spec.pad_q) // spec.q_cs
    num_k = (spec.kv_len + spec.pad_k) // spec.k_cs
    if scan_q and scan_k:
        tiled = jnp.transpose(
            arr.reshape((batch_dim, head_dim, num_q, spec.q_cs, num_k, spec.k_cs)),
            (2, 4, 0, 1, 3, 5),
        )
    elif scan_q:
        tiled = jnp.transpose(
            arr.reshape((batch_dim, head_dim, num_q, spec.q_cs, 1)),
            (2, 0, 1, 3, 4),
        )
    elif scan_k:
        tiled = jnp.transpose(
            arr.reshape((batch_dim, head_dim, 1, num_k, spec.k_cs)),
            (3, 0, 1, 2, 4),
        )
    else:
        tiled = arr
    return _TiledBroadcast(array=tiled, scan_q=scan_q, scan_k=scan_k)


def _tile_chunked_bias_and_mask(
    bias: Array | None,
    mask: Array | None,
    spec: _ChunkSpec,
) -> tuple[_TiledBroadcast | None, _TiledBroadcast | None]:
    """Pad and tile optional additive bias and boolean mask preserving size-1 broadcast axes."""
    b_tiled = (
        _tile_broadcast_4d(jnp.asarray(bias, dtype=spec.acc_dtype), spec, pad_value=0.0)
        if bias is not None
        else None
    )
    m_tiled = (
        _tile_broadcast_4d(as_bool_mask(mask), spec, pad_value=False) if mask is not None else None
    )
    return b_tiled, m_tiled


@dataclass(frozen=True)
class ChunkedAttentionConfig:
    """Configuration for memory-bounded online-softmax chunked XLA attention."""

    scale: float | None = None
    is_causal: bool = False
    precision: PrecisionLike = None
    query_chunk_size: int = 128
    key_chunk_size: int = 128

    def __post_init__(self) -> None:
        """Validate chunk sizes are strictly positive."""
        if self.query_chunk_size < 1 or self.key_chunk_size < 1:
            msg = (
                "Chunk sizes must be positive, got "
                f"query_chunk_size={self.query_chunk_size}, key_chunk_size={self.key_chunk_size}"
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class _KvStepCtx:
    """Static and query-tile context for one online-softmax KV-tile step."""

    q_c: Array
    q_pos: Array
    kv_len: int
    has_pad_k: bool
    is_causal: bool
    precision: PrecisionLike
    acc_dtype: Dtype
    neg_large: Array


def _combine_active_masks(*masks: Array | None) -> Array | None:
    """Intersect any present boolean masks while keeping broadcast dimensions intact."""
    active: Array | None = None
    for mask in masks:
        if mask is not None:
            active = mask if active is None else (active & mask)
    return active


def _chunked_kv_step(
    carry: tuple[Array, Array, Array],
    kv_inputs: tuple[Array, Array, Array, Array | None, Array | None],
    ctx: _KvStepCtx,
) -> tuple[tuple[Array, Array, Array], None]:
    """Perform one rematerialized KV-tile update of Milakov-Gimelshein online softmax."""
    acc, row_max, row_sum = carry
    k_c, v_c, k_pos, b_qk, m_qk = kv_inputs

    logits = jnp.einsum(
        "bqhd,bkhd->bhqk",
        ctx.q_c,
        k_c,
        precision=ctx.precision,
        preferred_element_type=ctx.acc_dtype,
    )
    causal_ok = (k_pos[None, :] <= ctx.q_pos[:, None])[None, None, :, :] if ctx.is_causal else None
    valid_k = (k_pos < ctx.kv_len)[None, None, None, :] if ctx.has_pad_k else None
    active_mask = _combine_active_masks(causal_ok, valid_k, m_qk)

    zero = jnp.asarray(0.0, dtype=ctx.acc_dtype)
    if b_qk is not None:
        logits = logits + b_qk
    if active_mask is not None:
        logits = jnp.where(active_mask, logits, ctx.neg_large)

    new_max = jnp.maximum(row_max, jnp.max(logits, axis=-1))
    exp_scores = jnp.exp(logits - new_max[..., None])
    if active_mask is not None:
        exp_scores = jnp.where(active_mask, exp_scores, zero)

    rescale = jnp.exp(row_max - new_max)
    new_sum = row_sum * rescale + jnp.sum(exp_scores, axis=-1)
    chunk_out = jnp.einsum(
        "bhqk,bkhd->bqhd",
        exp_scores,
        v_c.astype(ctx.acc_dtype),
        precision=ctx.precision,
        preferred_element_type=ctx.acc_dtype,
    )
    new_acc = acc * jnp.swapaxes(rescale, -1, -2)[..., None] + chunk_out
    return (new_acc, new_max, new_sum), None


def _run_chunked_attention_leaf(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    cfg: ChunkedAttentionConfig,
    dtypes: tuple[Dtype, Dtype],
) -> Array:
    """Execute tiled online-softmax attention after factored-batch reduction."""
    q, k, v = qkv
    compute_dtype, acc_dtype = dtypes
    batch_shape = q.shape[:-3]
    flat_batch = 1
    for dim in batch_shape:
        flat_batch *= dim
    q_len, q_heads, val_dim = q.shape[-3], q.shape[-2], v.shape[-1]
    kv_len = k.shape[-3]
    is_causal = _resolve_causal(cfg.is_causal, q_len, kv_len)
    q_cs = min(cfg.query_chunk_size, q_len)
    k_cs = min(cfg.key_chunk_size, kv_len)
    spec = _ChunkSpec(
        batch_shape=batch_shape,
        flat_batch=flat_batch,
        q_heads=q_heads,
        q_len=q_len,
        kv_len=kv_len,
        q_cs=q_cs,
        k_cs=k_cs,
        pad_q=(-q_len) % q_cs,
        pad_k=(-kv_len) % k_cs,
        acc_dtype=acc_dtype,
    )

    q_seq, k_seq, v_seq = _tile_chunked_qkv(q, k, v, spec, cfg.scale)
    b_tiled, m_tiled = _tile_chunked_bias_and_mask(bias, mask, spec)
    b_q_scan = b_tiled.array if (b_tiled is not None and b_tiled.scan_q) else None
    m_q_scan = m_tiled.array if (m_tiled is not None and m_tiled.scan_q) else None
    q_idx = jnp.arange(q_len + spec.pad_q).reshape((q_seq.shape[0], q_cs))
    k_idx = jnp.arange(kv_len + spec.pad_k).reshape((k_seq.shape[0], k_cs))
    neg_large = jnp.asarray(-0.7 * float(jnp.finfo(acc_dtype).max), dtype=acc_dtype)

    def _scan_q(
        carry: Array, q_in: tuple[Array, Array, Array | None, Array | None]
    ) -> tuple[Array, Array]:
        q_c, q_pos, b_q, m_q = q_in
        b_for_q = (
            b_q
            if (b_tiled is not None and b_tiled.scan_q)
            else (b_tiled.array if b_tiled is not None else None)
        )
        m_for_q = (
            m_q
            if (m_tiled is not None and m_tiled.scan_q)
            else (m_tiled.array if m_tiled is not None else None)
        )
        b_k_scan = b_for_q if (b_tiled is not None and b_tiled.scan_k) else None
        m_k_scan = m_for_q if (m_tiled is not None and m_tiled.scan_k) else None
        b_k_const = b_for_q if (b_tiled is not None and not b_tiled.scan_k) else None
        m_k_const = m_for_q if (m_tiled is not None and not m_tiled.scan_k) else None
        init = (
            jnp.zeros((flat_batch, q_cs, q_heads, val_dim), dtype=acc_dtype),
            jnp.full((flat_batch, q_heads, q_cs), neg_large, dtype=acc_dtype),
            jnp.zeros((flat_batch, q_heads, q_cs), dtype=acc_dtype),
        )
        ctx = _KvStepCtx(
            q_c=q_c,
            q_pos=q_pos,
            kv_len=kv_len,
            has_pad_k=spec.pad_k > 0,
            is_causal=is_causal,
            precision=cfg.precision,
            acc_dtype=acc_dtype,
            neg_large=neg_large,
        )

        def _kv_body(
            c: tuple[Array, Array, Array],
            kv_in: tuple[Array, Array, Array, Array | None, Array | None],
        ) -> tuple[tuple[Array, Array, Array], None]:
            k_c, v_c, k_pos, b_k, m_k = kv_in
            return _chunked_kv_step(
                c,
                (
                    k_c,
                    v_c,
                    k_pos,
                    b_k if b_k is not None else b_k_const,
                    m_k if m_k is not None else m_k_const,
                ),
                ctx,
            )

        step = jax.remat(_kv_body)
        (acc_out, _, sum_out), _ = jax.lax.scan(
            step, init, (k_seq, v_seq, k_idx, b_k_scan, m_k_scan)
        )
        denom = jnp.where(sum_out > jnp.zeros((), dtype=acc_dtype), sum_out, jnp.ones_like(sum_out))
        return carry, (acc_out / jnp.swapaxes(denom, -1, -2)[..., None]).astype(compute_dtype)

    _, out_seq = jax.lax.scan(
        _scan_q, jnp.zeros((), dtype=jnp.int32), (q_seq, q_idx, b_q_scan, m_q_scan)
    )
    out_flat = jnp.swapaxes(out_seq, 0, 1).reshape(
        (flat_batch, q_len + spec.pad_q, q_heads, val_dim)
    )
    return out_flat[:, :q_len, :, :].reshape((*batch_shape, q_len, q_heads, val_dim))


def chunked_dot_product_attention(
    qkv: tuple[Array, Array, Array],
    bias: Array | None = None,
    mask: Array | None = None,
    *,
    config: ChunkedAttentionConfig | None = None,
    chunk_size: int | None = None,
) -> Array:
    """Memory-bounded online-softmax XLA attention (Milakov & Gimelshein 2018; Rabe & Staats 2021).

    Computes exact scaled dot-product attention in ``O(query_chunk_size * key_chunk_size)``
    peak intermediate memory using rematerialized ``jax.lax.scan`` tiles. Preserves
    ``float64`` softmax accumulation when inputs are wider than ``float32`` and composes
    cleanly under ``jax.jit``, ``jax.vmap``, ``jax.grad``, and ``jax.shard_map``.

    Args:
        qkv: Tuple ``(query, key, value)`` with shapes ``(*B, T, H_q, D)``,
            ``(*B, S, H_kv, D)``, and ``(*B, S, H_kv, D_v)``.
        bias: Optional additive logit bias broadcastable to ``(*B, H_q, T, S)``.
            Masked entries do not affect outputs or gradients under ``jax.jit``,
            ``jax.grad``, or ``jax.vmap`` (including ``jit`` with ``jax.debug_nans(True)``).
            Under eager ``jax.debug_nans(True)`` (without ``jax.jit``), pre-scan tiling and
            dtype conversion raise ``FloatingPointError`` on caller-supplied masked ``NaN``s
            in both ``float32`` and narrow dtypes under standard and strict promotion
            (pinned by ``test_eager_debug_nans_behavior_matches_documented_attention_paths``).
            Callers needing clean eager ``debug_nans`` or differentiating through a non-finite
            bias producer should zero masked entries at the producer.
        mask: Optional boolean attention mask broadcastable to ``(*B, H_q, T, S)``
            where ``True`` marks valid positions.
        config: Optional :class:`ChunkedAttentionConfig` controlling scale, causality,
            precision, and tile sizes.
        chunk_size: Optional positive batch chunk size forwarded to
            :func:`substrax.control_flow.map_in_chunks` while keeping batch-1 ``bias``
            and ``mask`` inputs whole. ``None`` keeps the batch unchunked.

    Returns:
        Attention output of shape ``(*B, T, H_q, D_v)``.
    """
    validated_chunk_size = check_batch_size(chunk_size)
    cfg = ChunkedAttentionConfig() if config is None else config
    q, k, v, compute_dtype, acc_dtype = _resolve_chunked_qkv_dtypes(qkv)
    return _dispatch_with_factored_batch(
        (q, k, v),
        (bias, mask),
        lambda sub_qkv, sub_b, sub_m: _run_chunked_attention_leaf(
            sub_qkv,
            sub_b,
            sub_m,
            cfg=cfg,
            dtypes=(compute_dtype, acc_dtype),
        ),
        chunk_size=validated_chunk_size,
    )


def _align_leading_batch(tensor: Array | None, batch_shape: tuple[int, ...]) -> Array | None:
    """Broadcast leading batch axes on >4D bias/mask tensors before Flax flattening."""
    if tensor is None or len(batch_shape) <= 1 or tensor.ndim <= 3:
        return tensor
    leading = tensor.shape[:-3]
    if leading == batch_shape:
        return tensor
    if all(dim == 1 for dim in leading):
        return tensor.reshape((1,) * len(batch_shape) + tensor.shape[-3:])
    return jnp.broadcast_to(tensor, (*batch_shape, *tensor.shape[-3:]))


def _chunked_sizes_if_eligible(
    query_chunk_size: int | None,
    key_chunk_size: int | None,
    *,
    dropout_active: bool,
    sow_weights: bool,
) -> tuple[int, int] | None:
    """Return resolved ``(query_chunk_size, key_chunk_size)`` when chunked XLA applies."""
    if (query_chunk_size is None and key_chunk_size is None) or dropout_active or sow_weights:
        return None
    return (query_chunk_size or 128, key_chunk_size or 128)


def _run_cudnn_attention_leaf(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    kwargs: dict[str, Any],
) -> Array:
    """Execute guarded cuDNN FlashAttention after factored-batch reduction."""
    query, key, value = qkv
    q_c, k_c, v_c, b_c, m_c, batch_shape, orig_q_len = _prepare_cudnn_inputs(
        query, key, value, bias, mask
    )
    if b_c is not None and m_c is not None:
        b_c = jnp.where(m_c, b_c, jnp.zeros((), b_c.dtype))
    with jax.numpy_dtype_promotion("standard"):
        out = jax.nn.dot_product_attention(
            q_c, k_c, v_c, bias=b_c, mask=m_c, implementation="cudnn", **kwargs
        )
    return out[:, :orig_q_len, :, :].reshape(
        (*batch_shape, orig_q_len, query.shape[-2], value.shape[-1])
    )


def _dispatch_cudnn_attention(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    kwargs: dict[str, Any],
    chunk_size: int | None = None,
) -> Array:
    """Run guarded cuDNN FlashAttention and restore original leading batch and query shapes."""
    q_lens = kwargs.get("query_seq_lengths")
    kv_lens = kwargs.get("key_value_seq_lengths")
    if q_lens is not None or kv_lens is not None:
        base_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("query_seq_lengths", "key_value_seq_lengths")
        }
        return _map_chunked_attention(
            qkv,
            (bias, mask),
            lambda sub_qkv, sub_b, sub_m, extras: _run_cudnn_attention_leaf(
                sub_qkv,
                sub_b,
                sub_m,
                kwargs={
                    **base_kwargs,
                    "query_seq_lengths": extras[0],
                    "key_value_seq_lengths": extras[1],
                },
            ),
            chunk_size=chunk_size,
            per_batch_extras=(q_lens, kv_lens),
        )
    return _dispatch_with_factored_batch(
        qkv,
        (bias, mask),
        lambda sub_qkv, sub_b, sub_m: _run_cudnn_attention_leaf(
            sub_qkv, sub_b, sub_m, kwargs=kwargs
        ),
        use_lax_map=True,
        chunk_size=chunk_size,
    )


def _compute_qk_logits(
    query: Array,
    key: Array,
    *,
    precision: PrecisionLike,
    acc_dtype: Dtype,
) -> Array:
    """Compute scaled ``Q @ K^T`` logits in ``acc_dtype`` while keeping operands in native dtype."""
    q_scaled = query * jnp.asarray(1.0 / (query.shape[-1] ** 0.5), dtype=query.dtype)
    q_heads, kv_heads = query.shape[-2], key.shape[-2]
    if q_heads == kv_heads:
        return jnp.einsum(
            "...qhd,...khd->...hqk",
            q_scaled,
            key,
            precision=precision,
            preferred_element_type=acc_dtype,
        )
    if q_heads % kv_heads != 0:
        raise ValueError(
            f"Query heads ({q_heads}) must be multiple of Key heads ({kv_heads}) "
            "for Grouped Query Attention."
        )
    repeats = q_heads // kv_heads
    q_gqa = q_scaled.reshape((*q_scaled.shape[:-2], kv_heads, repeats, q_scaled.shape[-1]))
    logits = jnp.einsum(
        "...qhgd,...khd->...hgqk",
        q_gqa,
        key,
        precision=precision,
        preferred_element_type=acc_dtype,
    )
    return logits.reshape((*logits.shape[:-4], q_heads, logits.shape[-2], logits.shape[-1]))


def _apply_narrow_attention_dropout(
    weights: Array,
    *,
    kwargs: dict[str, Any],
    acc_dtype: Dtype,
) -> Array:
    """Apply inverted dropout to narrow-dtype weights; the arguments were checked on entry."""
    dropout_rate = kwargs["dropout_rate"]
    if kwargs["deterministic"] or dropout_rate == 0.0:
        return weights
    keep_prob = 1.0 - dropout_rate
    dropout_shape = (
        (*((1,) * (weights.ndim - 2)), *weights.shape[-2:])
        if kwargs["broadcast_dropout"]
        else weights.shape
    )
    keep = jax.random.bernoulli(kwargs["dropout_rng"], keep_prob, dropout_shape)
    scale_factor = jnp.asarray(1.0 / keep_prob, dtype=acc_dtype)
    multiplier = jnp.where(keep, scale_factor, jnp.zeros((), dtype=acc_dtype)).astype(
        kwargs["dtype"]
    )
    return weights * multiplier


def _bias_live_mask(active_mask: Array, bias_shape: tuple[int, ...]) -> Array:
    """Reduce ``active_mask`` over axes ``bias`` broadcasts so masking never expands ``bias``."""
    ndim = max(active_mask.ndim, len(bias_shape))
    m_shape = (1,) * (ndim - active_mask.ndim) + active_mask.shape
    b_shape = (1,) * (ndim - len(bias_shape)) + bias_shape
    reduce_axes = tuple(
        ax - (ndim - active_mask.ndim) for ax in range(ndim) if m_shape[ax] > 1 and b_shape[ax] == 1
    )
    live = jnp.any(active_mask, axis=reduce_axes, keepdims=True) if reduce_axes else active_mask
    if live.ndim > len(bias_shape):
        live = live.reshape(live.shape[live.ndim - len(bias_shape) :])
    return live


def _active_attention_mask(
    q_len: int,
    k_len: int,
    mask: Array | None,
    *,
    is_causal: bool,
) -> Array | None:
    """Combine optional causal and explicit attention masks."""
    causal_mask = jnp.arange(k_len)[None, :] <= jnp.arange(q_len)[:, None] if is_causal else None
    explicit_mask = None if mask is None else as_bool_mask(mask)
    return _combine_active_masks(causal_mask, explicit_mask)


def _sanitize_bias_to_acc_dtype(
    bias: Array,
    active_mask: Array | None,
    acc_dtype: Dtype,
) -> Array:
    """Zero masked bias entries before casting to ``acc_dtype`` for eager ``debug_nans``."""
    # Kept so eager jax.debug_nans(True) stays quiet on caller-supplied masked NaN bias
    # (pinned by test_strict_narrow_gqa_stateful_and_masked_bias); under jit/grad the
    # post-addition masking where already discards masked entries.
    b_safe = (
        jnp.where(
            _bias_live_mask(active_mask, bias.shape),
            bias,
            jnp.zeros((), dtype=bias.dtype),
        )
        if active_mask is not None
        else bias
    )
    return b_safe if b_safe.dtype == acc_dtype else b_safe.astype(acc_dtype)


def _maybe_promote_strict_shared_bias(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    is_causal: bool,
    acc_dtype: Dtype,
) -> Array | None:
    """Promote a shared batch-1 narrow bias to ``acc_dtype`` before strict-narrow chunking."""
    if bias is None or bias.dtype == acc_dtype:
        return bias
    padded = _pad_leading_to_batch(bias, len(qkv[0].shape[:-3]))
    if not all(dim == 1 for dim in padded.shape[:-3]):
        return bias
    active_mask = _active_attention_mask(
        qkv[0].shape[SEQUENCE_AXIS],
        qkv[1].shape[SEQUENCE_AXIS],
        mask,
        is_causal=is_causal,
    )
    return _sanitize_bias_to_acc_dtype(bias, active_mask, acc_dtype)


def _run_strict_narrow_attention_leaf(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    kwargs: dict[str, Any],
    acc_dtype: Dtype,
) -> Array:
    """Run narrow-dtype attention keeping operands in input dtype with float32+ accumulation.

    Matches ``jax._src.nn.functions._dot_product_attention_core`` by keeping ``query``,
    ``key``, ``value``, and contracted/sown softmax probabilities in the input dtype while
    accumulating logits and softmax in ``acc_dtype``, without triggering XLA's mixed-dtype
    transpose error under ``jax.numpy_dtype_promotion("strict")`` or float16 softmax
    overflow under ``jax.debug_infs(True)``.
    """
    sub_q, sub_k, sub_v = qkv
    compute_dtype = kwargs["dtype"]
    precision = kwargs["precision"]
    logits = _compute_qk_logits(sub_q, sub_k, precision=precision, acc_dtype=acc_dtype)
    active_mask = _active_attention_mask(
        sub_q.shape[-3], sub_k.shape[-3], mask, is_causal=kwargs["is_causal"]
    )
    if bias is not None:
        logits = logits + _sanitize_bias_to_acc_dtype(bias, active_mask, acc_dtype)
    if active_mask is not None:
        neg_large = jnp.asarray(-0.7 * float(jnp.finfo(acc_dtype).max), dtype=acc_dtype)
        logits = jnp.where(active_mask, logits, neg_large)
    weights_acc = jax.nn.softmax(logits, axis=-1)
    if active_mask is not None:
        weights_acc = jnp.where(active_mask, weights_acc, jnp.zeros((), dtype=acc_dtype))
    weights = weights_acc.astype(compute_dtype)
    module = kwargs["module"]
    if module is not None:
        module.sow(nnx.Intermediate, "attention_weights", weights)
    weights = _apply_narrow_attention_dropout(weights, kwargs=kwargs, acc_dtype=acc_dtype)
    out = _contract_with_values(weights, sub_v, precision, preferred_element_type=acc_dtype)
    return out if out.dtype == compute_dtype else out.astype(compute_dtype)


def _dispatch_flax_weights_attention(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    kwargs: dict[str, Any],
    chunk_size: int | None = None,
) -> Array:
    """Run explicit-weights attention without tiling factored leading bias axes."""
    stateless = kwargs["module"] is None and (
        kwargs["deterministic"] or kwargs["dropout_rate"] == 0.0
    )
    compute_dtype = kwargs["dtype"]
    acc_dtype = working_float_dtype(compute_dtype)

    if compute_dtype != acc_dtype:
        if stateless:
            bias = _maybe_promote_strict_shared_bias(
                qkv, bias, mask, is_causal=kwargs["is_causal"], acc_dtype=acc_dtype
            )

        def _narrow_leaf(
            sub_qkv: tuple[Array, Array, Array],
            sub_b: Array | None,
            sub_m: Array | None,
        ) -> Array:
            return _run_strict_narrow_attention_leaf(
                sub_qkv, sub_b, sub_m, kwargs=kwargs, acc_dtype=acc_dtype
            )

        if not stateless:
            return _narrow_leaf(qkv, bias, mask)
        return _dispatch_with_factored_batch(qkv, (bias, mask), _narrow_leaf, chunk_size=chunk_size)

    def _leaf(
        sub_qkv: tuple[Array, Array, Array],
        sub_b: Array | None,
        sub_m: Array | None,
    ) -> Array:
        sub_q, sub_k, sub_v = sub_qkv
        with jax.numpy_dtype_promotion("standard"):
            weights = dot_product_attention_weights(
                sub_q,
                sub_k,
                sub_b,
                sub_m,
                kwargs["broadcast_dropout"],
                kwargs["dropout_rng"],
                kwargs["dropout_rate"],
                kwargs["deterministic"],
                compute_dtype,
                kwargs["precision"],
                kwargs["module"],
                kwargs["promote_dtype"],
                is_causal=kwargs["is_causal"],
            )
        return _contract_with_values(weights, sub_v, kwargs["precision"])

    if not stateless:
        return _leaf(qkv, bias, mask)
    return _dispatch_with_factored_batch(qkv, (bias, mask), _leaf, chunk_size=chunk_size)


def _dispatch_xla_nnx_attention(
    qkv: tuple[Array, Array, Array],
    bias: Array | None,
    mask: Array | None,
    *,
    kwargs: dict[str, Any],
    chunk_size: int | None = None,
) -> Array:
    """Run XLA ``nnx.dot_product_attention`` without tiling factored leading bias axes.

    Reached only without an explicit ``precision``: flax's fast path would drop one, so
    :func:`_uses_flax_weights_path` sends those calls to the weights path instead.
    """
    stateless = kwargs["module"] is None and (
        kwargs["deterministic"] or kwargs["dropout_rate"] == 0.0
    )

    def _leaf(
        sub_qkv: tuple[Array, Array, Array],
        sub_b: Array | None,
        sub_m: Array | None,
    ) -> Array:
        sub_q, sub_k, sub_v = sub_qkv
        batch_shape = sub_q.shape[:-3]
        # Upstream jax._src.nn.functions._dot_product_attention_core calls unguarded
        # jnp.promote_types(query.dtype, np.float32) (jax 0.12.1); inputs are already
        # explicitly promoted above, so scope standard promotion around the upstream call.
        with jax.numpy_dtype_promotion("standard"):
            return _nnx_attention(
                sub_q,
                sub_k,
                sub_v,
                _align_leading_batch(sub_b, batch_shape),
                _align_leading_batch(sub_m, batch_shape),
                **kwargs,
            )

    if not stateless:
        return _leaf(qkv, bias, mask)
    return _dispatch_with_factored_batch(qkv, (bias, mask), _leaf, chunk_size=chunk_size)


def flash_dot_product_attention(
    query: Array,
    key: Array,
    value: Array,
    bias: Array | None = None,
    mask: Array | None = None,
    *,
    broadcast_dropout: bool = True,
    dropout_rng: Array | None = None,
    dropout_rate: float = 0.0,
    deterministic: bool = False,
    dtype: Dtype | None = None,
    precision: PrecisionLike = None,
    module: nnx.Module | None = None,
    promote_dtype: PromoteDtypeFn = _promote_dtype,
    is_causal: bool = False,
    scale: float | None = None,
    query_seq_lengths: Array | None = None,
    key_value_seq_lengths: Array | None = None,
    query_chunk_size: int | None = None,
    key_chunk_size: int | None = None,
    score_matrix_budget_bytes: int | None = None,
    chunk_size: int | None = None,
) -> Array:
    """Compute dot-product attention, fusing the kernel when that is possible.

    The signature satisfies the ``attention_fn`` contract of
    :class:`flax.nnx.MultiHeadAttention`, so this may be passed to any nnx
    attention module.

    Args:
        query: Queries, shape ``[batch..., length, heads, depth]``.
        key: Keys, shape ``[batch..., length, heads, depth]``.
        value: Values, shape ``[batch..., length, heads, depth]``.
        bias: Additive bias broadcastable to ``[batch..., heads, q_len, kv_len]``.
            Masked entries do not affect outputs or gradients under ``jax.jit``,
            ``jax.grad``, or ``jax.vmap`` on any path (including ``jit`` with
            ``jax.debug_nans(True)``). Under eager ``jax.debug_nans(True)`` (without
            ``jax.jit``), behavior depends on the dispatched path (pinned by
            ``test_eager_debug_nans_behavior_matches_documented_attention_paths``):
            the chunked path (``query_chunk_size``/``key_chunk_size``) and the standard XLA
            path (``float32``, or narrow dtypes on CPU/non-cuDNN with ``precision=None`` under
            ``"standard"`` promotion) raise ``FloatingPointError`` eagerly; the guarded dense
            narrow-dtype leaf (``float16``/``bfloat16`` when ``precision`` is explicit or
            ``jax_numpy_dtype_promotion="strict"``, also pinned by
            ``test_strict_narrow_gqa_stateful_and_masked_bias``) and the GPU cuDNN leaf
            pre-zero masked bias entries and stay quiet. Callers needing clean eager
            ``debug_nans`` across every path or differentiating through a non-finite bias
            producer should zero masked entries at the producer.
        mask: Boolean mask broadcastable to ``[batch..., heads, q_len, kv_len]``,
            where ``True`` means the position takes part in attention.
        broadcast_dropout: Share the dropout mask across batch and head axes.
        dropout_rng: Key for attention dropout.
        dropout_rate: Attention dropout rate.
        deterministic: Disable dropout when ``True``.
        dtype: Computation dtype; inferred from the inputs when ``None``.
        precision: Matmul precision. An explicit value selects the portable path, where it
            reaches every matmul.
        module: Module that sows the attention weights, or ``None``.
        promote_dtype: Function promoting the query, key and value dtypes.
        is_causal: Apply causal masking.
        scale: Logit scale; defaults to ``1 / sqrt(depth)``.
        query_seq_lengths: Unpadded query lengths, shape ``[batch]``.
        key_value_seq_lengths: Unpadded key/value lengths, shape ``[batch]``.
        query_chunk_size: Optional query tile size for memory-bounded online-softmax
            chunked XLA attention on the portable path.
        key_chunk_size: Optional key/value tile size for memory-bounded online-softmax
            chunked XLA attention on the portable path.
        score_matrix_budget_bytes: Optional byte threshold compared against one
            forward score matrix at the traced shape (:func:`xla_score_matrix_bytes`,
            which sees per-example shapes under ``jax.vmap`` and does not bound
            compiled ``temp_size_in_bytes``). ``None`` (the default) keeps XLA for
            every call, matching ``jax.nn.dot_product_attention`` and Flax; pass
            ``0`` to opt into cuDNN for any positive eligible half-precision GPU
            shape, or a positive byte threshold to switch above that forward
            score-matrix size.
        chunk_size: Optional batch subbatch size validated via
            :func:`substrax.control_flow.check_batch_size` and mapped via
            :func:`substrax.control_flow.map_in_chunks` on stateless attention leaves
            while keeping batch-1 ``bias`` and ``mask`` inputs whole. ``None`` (the
            default) runs the unchunked path. Typical reference values are ``None``
            for training and ``4`` (OpenFold) or ``128``/``512`` (Boltz) at inference
            for pair-biased triangle attention.

    Returns:
        Attention output with the same shape as ``query``. A ``dropout_rate`` outside
        ``[0, 1)``, or live dropout without ``dropout_rng``, raises ``ValueError`` before a
        backend is chosen.
    """
    _check_dropout_arguments(dropout_rate, deterministic=deterministic, dropout_rng=dropout_rng)
    validated_chunk_size = _check_chunk_size_arguments(
        chunk_size, module=module, deterministic=deterministic, dropout_rate=dropout_rate
    )
    query, key, value = promote_dtype((query, key, value), dtype=dtype)
    compute_dtype = query.dtype
    query_length, key_length = query.shape[SEQUENCE_AXIS], key.shape[SEQUENCE_AXIS]
    is_causal = _resolve_causal(is_causal, query_length, key_length)

    device_kind, compute_capability = local_device_profile()
    score_matrix_bytes = xla_score_matrix_bytes(
        batch_size=math.prod(query.shape[:-3]),
        num_heads=query.shape[-2],
        query_length=query_length,
        key_length=key_length,
        dtype=compute_dtype,
    )
    backend = select_attention_backend(
        dtype=compute_dtype,
        head_dim=query.shape[-1],
        device_kind=device_kind,
        compute_capability=compute_capability,
        deterministic=deterministic,
        dropout_rate=dropout_rate,
        sow_weights=module is not None,
        use_chunked=(query_chunk_size is not None or key_chunk_size is not None),
        has_explicit_precision=precision is not None,
        score_matrix_bytes=score_matrix_bytes,
        score_matrix_budget_bytes=score_matrix_budget_bytes,
    )

    if backend is AttentionBackend.CUDNN:
        return _dispatch_cudnn_attention(
            (query, key, value),
            bias,
            mask,
            kwargs={
                "scale": scale,
                "is_causal": is_causal,
                "query_seq_lengths": query_seq_lengths,
                "key_value_seq_lengths": key_value_seq_lengths,
            },
            chunk_size=validated_chunk_size,
        )

    padding = _padding_mask(query_seq_lengths, key_value_seq_lengths, query_length, key_length)
    if padding is not None:
        mask = padding if mask is None else combine_masks(mask, padding)

    chunk_sizes = _chunked_sizes_if_eligible(
        query_chunk_size,
        key_chunk_size,
        dropout_active=(not deterministic and dropout_rate > 0.0),
        sow_weights=(module is not None),
    )
    if chunk_sizes is not None:
        q_cs, k_cs = chunk_sizes
        return chunked_dot_product_attention(
            (query, key, value),
            bias=bias,
            mask=mask,
            config=ChunkedAttentionConfig(
                scale=scale,
                is_causal=is_causal,
                precision=precision,
                query_chunk_size=q_cs,
                key_chunk_size=k_cs,
            ),
            chunk_size=validated_chunk_size,
        )

    if scale is not None:
        query = query * jnp.asarray(scale * (query.shape[-1] ** 0.5), dtype=compute_dtype)

    if _uses_flax_weights_path(compute_dtype, precision):
        # flax's own weights path honours an explicit precision, preserves float64 softmax
        # and avoids JAX XLA's mixed (f32, bf16) transpose lowering error under
        # jax_numpy_dtype_promotion="strict".
        return _dispatch_flax_weights_attention(
            (query, key, value),
            bias,
            mask,
            kwargs={
                "broadcast_dropout": broadcast_dropout,
                "dropout_rng": dropout_rng,
                "dropout_rate": dropout_rate,
                "deterministic": deterministic,
                "dtype": compute_dtype,
                "precision": precision,
                "module": module,
                "promote_dtype": promote_dtype,
                "is_causal": is_causal,
            },
            chunk_size=validated_chunk_size,
        )

    return _dispatch_xla_nnx_attention(
        (query, key, value),
        bias,
        mask,
        kwargs={
            "broadcast_dropout": broadcast_dropout,
            "dropout_rng": dropout_rng,
            "dropout_rate": dropout_rate,
            "deterministic": deterministic,
            "dtype": compute_dtype,
            "module": module,
            "is_causal": is_causal,
        },
        chunk_size=validated_chunk_size,
    )


class FlashMultiHeadAttention(nnx.MultiHeadAttention):
    """Multi-head attention that uses the fused cuDNN kernel where it applies.

    Behaviour is identical to :class:`flax.nnx.MultiHeadAttention`; only the
    attention kernel differs, and only when the inputs are eligible. Note that
    the inherited ``param_dtype`` default of ``float32`` is *not* eligible, since
    cuDNN accepts only ``bfloat16`` and ``float16``. Call :meth:`resolve_backend`
    to see which kernel a given configuration will reach.
    """

    def __init__(
        self,
        num_heads: int,
        in_features: int,
        qkv_features: int | None = None,
        out_features: int | None = None,
        in_kv_features: int | None = None,
        *,
        causal: bool = False,
        attention_fn: Callable[..., Array] | None = None,
        keep_rngs: bool = False,
        score_matrix_budget_bytes: int | None = None,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the module.

        Args:
            num_heads: Number of attention heads.
            in_features: Size of the query input feature dimension.
            qkv_features: Size of the projected query/key/value dimension.
            out_features: Size of the output feature dimension.
            in_kv_features: Size of the key/value input feature dimension.
            causal: Apply causal masking without building an explicit mask. The
                fused kernel skips the masked region rather than computing and
                discarding it.
            attention_fn: Override for the attention kernel.
            keep_rngs: Whether to hold a dropout stream. ``False`` by default, unlike
                :class:`flax.nnx.MultiHeadAttention`: the dropout key is passed at call
                time, so a training call without one raises instead of drawing silently.
            score_matrix_budget_bytes: Optional byte threshold compared against one
                forward score matrix at the traced shape (per-example under
                ``jax.vmap``). ``None`` (default) keeps XLA like JAX and Flax; pass
                ``0`` to select cuDNN for any positive eligible half-precision GPU
                shape.
            chunk_size: Optional batch subbatch size validated via
                :func:`substrax.control_flow.check_batch_size` and forwarded to
                :func:`flash_dot_product_attention`. ``None`` (default) leaves
                attention unchunked; pass a positive integer (e.g. ``4`` in OpenFold
                inference or ``128``/``512`` in Boltz inference) to bound per-batch
                bias+mask temporary memory on stateless calls.
            **kwargs: Forwarded to :class:`flax.nnx.MultiHeadAttention`.
        """
        budget = (
            None
            if score_matrix_budget_bytes is None
            else validate_non_negative_int(score_matrix_budget_bytes, "score_matrix_budget_bytes")
        )
        validated_chunk_size = check_batch_size(chunk_size)
        default_attention_fn: Callable[..., Array] = functools.partial(
            flash_dot_product_attention,
            score_matrix_budget_bytes=budget,
            chunk_size=validated_chunk_size,
        )
        kwargs.setdefault("qkv_promote_dtype", _promote_dtype)
        kwargs.setdefault("out_promote_dtype", _promote_dtype)
        kwargs.setdefault("ln_promote_dtype", _promote_dtype)
        super().__init__(
            num_heads,
            in_features,
            qkv_features,
            out_features,
            in_kv_features,
            attention_fn=(attention_fn if attention_fn is not None else default_attention_fn),
            keep_rngs=keep_rngs,
            **kwargs,
        )
        self.causal = causal
        self.score_matrix_budget_bytes = budget
        self.chunk_size = validated_chunk_size
        if self.normalize_qk:
            if isinstance(self.query_ln, nnx.LayerNorm):
                self.query_ln = StrictLayerNorm(self.query_ln)  # type: ignore[assignment]
            if isinstance(self.key_ln, nnx.LayerNorm):
                self.key_ln = StrictLayerNorm(self.key_ln)  # type: ignore[assignment]

    def __call__(self, *args: Any, is_causal: bool | None = None, **kwargs: Any) -> Array:
        """Apply attention, defaulting ``is_causal`` to the ``causal`` given at construction.

        In nnx, causality is a call-time property: ``MultiHeadAttention.__call__`` takes
        ``is_causal`` and forwards it to ``attention_fn``. Binding it with
        ``functools.partial`` on the kernel instead is silently overridden, because a
        partial's keyword is only a default and the caller's explicit keyword wins -- so
        ``causal=True`` produced non-causal attention from flax 0.12.9, which is the release
        that added the argument. Forwarding it here keeps the constructor convenience while
        letting an explicit call-site ``is_causal`` take precedence.

        Args:
            *args: Positional arguments for :class:`flax.nnx.MultiHeadAttention`.
            is_causal: Override the constructor's ``causal`` for this call.
            **kwargs: Keyword arguments for :class:`flax.nnx.MultiHeadAttention`.

        Returns:
            The attention output.
        """
        resolved_causal = self.causal if is_causal is None else is_causal
        return super().__call__(*args, is_causal=resolved_causal, **kwargs)

    def resolve_backend(
        self,
        *,
        deterministic: bool = True,
        sow_weights: bool = False,
        batch_size: int | None = None,
        query_length: int | None = None,
        key_length: int | None = None,
    ) -> AttentionBackend:
        """Report which kernel this configuration reaches on the current device.

        Args:
            deterministic: Whether dropout would be disabled for the call.
            sow_weights: Whether the call would ask for the attention weights.
            batch_size: Optional product of leading batch dimensions. Must be
                provided together with ``query_length`` and ``key_length``.
            query_length: Optional query sequence length.
            key_length: Optional key/value sequence length.

        Returns:
            The backend that :func:`flash_dot_product_attention` would dispatch to.

        Raises:
            ValueError: If only a subset of ``batch_size``, ``query_length``, and
                ``key_length`` is provided.
        """
        shape_args = (batch_size, query_length, key_length)
        if any(arg is not None for arg in shape_args) and not all(
            arg is not None for arg in shape_args
        ):
            raise ValueError(
                "batch_size, query_length, and key_length must either all be "
                "provided or all be None."
            )
        dtype = self.dtype if self.dtype is not None else self.param_dtype
        score_bytes = (
            None
            if batch_size is None or query_length is None or key_length is None
            else xla_score_matrix_bytes(
                batch_size=batch_size,
                num_heads=self.num_heads,
                query_length=query_length,
                key_length=key_length,
                dtype=dtype,
            )
        )
        device_kind, compute_capability = local_device_profile()
        return select_attention_backend(
            dtype=dtype,
            head_dim=self.head_dim,
            device_kind=device_kind,
            compute_capability=compute_capability,
            deterministic=deterministic,
            dropout_rate=self.dropout_rate,
            sow_weights=sow_weights,
            has_explicit_precision=self.precision is not None,
            score_matrix_bytes=score_bytes,
            score_matrix_budget_bytes=self.score_matrix_budget_bytes,
        )
