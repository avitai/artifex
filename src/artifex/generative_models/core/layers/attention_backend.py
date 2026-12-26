"""Backend selection for scaled dot-product attention.

JAX ships two attention implementations reachable from the public API: the
portable XLA lowering and NVIDIA's fused cuDNN kernel. Passing
``implementation=None`` to :func:`jax.nn.dot_product_attention` defaults to XLA
(``jax/_src/nn/functions.py:1241-1249`` in ``jax 0.12.1``), and Flax's
:class:`flax.nnx.MultiHeadAttention` delegates without setting
``implementation``, so both keep XLA by default and never auto-switch to cuDNN.
PyTorch SDPA (``sdp_utils.cpp``) instead walks a fixed priority list, and
OpenXLA Tokamax uses explicit backend selection or autotuning.

Artifex follows JAX and Flax: :func:`select_attention_backend` defaults to
:attr:`AttentionBackend.XLA` (``score_matrix_budget_bytes=None``). Callers that
want cuDNN on eligible half-precision GPU shapes opt in explicitly by supplying
a ``score_matrix_budget_bytes`` threshold (or ``0`` to select cuDNN for any
positive score matrix).

The hardware eligibility constraints below mirror ``check_is_flash_attention``
and the dtype guard in ``jax/_src/cudnn/fused_attention_stablehlo.py``.
"""

from __future__ import annotations

import logging
from enum import StrEnum

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from substrax.math import working_float_dtype
from substrax.validation import validate_non_negative_int


logger = logging.getLogger(__name__)

#: cuDNN rejects float32 outright; only these half-precision dtypes are fused.
CUDNN_SUPPORTED_DTYPES: tuple[DTypeLike, ...] = (jnp.bfloat16, jnp.float16)

#: The fused kernel requires the head dimension to be a multiple of eight.
HEAD_DIM_MULTIPLE = 8

#: Maximum head dimension below and from Hopper (sm90) respectively.
HEAD_DIM_MAX_PRE_HOPPER = 128
HEAD_DIM_MAX_HOPPER = 256

#: Compute capability at which the larger head-dimension limit becomes available.
HOPPER_COMPUTE_CAPABILITY = (9, 0)


class AttentionBackend(StrEnum):
    """An attention implementation that this library will actually dispatch to."""

    CUDNN = "cudnn"
    XLA = "xla"


def xla_score_matrix_bytes(
    *,
    batch_size: int,
    num_heads: int,
    query_length: int,
    key_length: int,
    dtype: DTypeLike,
) -> int:
    """Estimate the byte size of one forward XLA score matrix at the traced shape.

    XLA's ``dot_product_attention`` accumulates logits in
    ``working_float_dtype(dtype)`` (``float32`` for ``bfloat16`` and ``float16``,
    ``float64`` for ``float64``), producing a forward score tensor of shape
    ``(batch_size, num_heads, query_length, key_length)``.

    This is an estimate of one forward score matrix at the traced shape, not a
    bound on compiled ``temp_size_in_bytes``: reverse-mode ``value_and_grad``
    also retains softmax outputs/logits, and inside ``jax.vmap`` the traced
    query carries per-example shapes (the mapped axis lies outside the trace).

    Args:
        batch_size: Product of all leading batch dimensions visible in the trace.
        num_heads: Number of query attention heads.
        query_length: Query sequence length.
        key_length: Key/value sequence length.
        dtype: Computation dtype of the query, key, and value arrays.

    Returns:
        Byte count of one forward score matrix in working precision.
    """
    b = validate_non_negative_int(batch_size, "batch_size")
    h = validate_non_negative_int(num_heads, "num_heads")
    q = validate_non_negative_int(query_length, "query_length")
    k = validate_non_negative_int(key_length, "key_length")
    acc_itemsize = jnp.dtype(working_float_dtype(dtype)).itemsize
    return b * h * q * k * acc_itemsize


def is_cudnn_eligible(
    *,
    dtype: DTypeLike,
    head_dim: int,
    device_kind: str,
    compute_capability: tuple[int, int] | None,
) -> bool:
    """Report whether the fused cuDNN kernel supports this shape and dtype.

    This is a pure predicate so that the rules stay testable without a GPU.

    Args:
        dtype: Computation dtype of the query, key and value arrays.
        head_dim: Size of each attention head.
        device_kind: Device platform, such as ``"gpu"`` or ``"cpu"``.
        compute_capability: CUDA compute capability, or ``None`` when unknown.

    Returns:
        ``True`` when every cuDNN constraint is satisfied.
    """
    if device_kind != "gpu" or compute_capability is None:
        return False

    if jnp.dtype(dtype) not in {jnp.dtype(supported) for supported in CUDNN_SUPPORTED_DTYPES}:
        return False

    if head_dim % HEAD_DIM_MULTIPLE != 0:
        return False

    is_hopper_or_later = compute_capability >= HOPPER_COMPUTE_CAPABILITY
    head_dim_max = HEAD_DIM_MAX_HOPPER if is_hopper_or_later else HEAD_DIM_MAX_PRE_HOPPER
    return head_dim <= head_dim_max


def local_device_profile() -> tuple[str, tuple[int, int] | None]:
    """Describe the device attention will run on as ``(kind, compute_capability)``.

    Honours ``jax.default_device``, so a CPU-scoped block on a GPU host selects
    the portable kernel instead of dispatching a CUDA primitive that has no CPU
    lowering. The device is read globally rather than from the query array
    because under ``jit`` the array is a tracer with no device to inspect.

    Returns:
        The platform string and the CUDA compute capability, which is ``None``
        for non-CUDA devices or when the runtime does not report one.
    """
    # jax.config exposes this at runtime but ships no stub entry for it.
    default_device = getattr(jax.config, "jax_default_device", None)
    device = default_device or jax.devices()[0]
    kind = device.platform
    raw = getattr(device, "compute_capability", None)
    if raw is None:
        return kind, None

    text = str(raw)
    # JAX reports either "9.0" or the packed form "90" depending on the version.
    parts = text.split(".") if "." in text else [text[:-1], text[-1]]
    try:
        major, minor = (int(part) for part in parts)
    except ValueError:
        logger.debug("Unrecognised compute capability %r; treating as unknown.", raw)
        return kind, None
    return kind, (major, minor)


def _exceeds_score_matrix_budget(
    score_matrix_bytes: int | None,
    score_matrix_budget_bytes: int | None,
) -> bool:
    """Validate optional byte counts and report whether ``score_matrix_bytes > budget``."""
    budget = (
        None
        if score_matrix_budget_bytes is None
        else validate_non_negative_int(score_matrix_budget_bytes, "score_matrix_budget_bytes")
    )
    score_bytes = (
        None
        if score_matrix_bytes is None
        else validate_non_negative_int(score_matrix_bytes, "score_matrix_bytes")
    )
    return budget is not None and score_bytes is not None and score_bytes > budget


def select_attention_backend(
    *,
    dtype: DTypeLike,
    head_dim: int,
    device_kind: str,
    compute_capability: tuple[int, int] | None,
    deterministic: bool,
    dropout_rate: float,
    sow_weights: bool,
    use_chunked: bool = False,
    has_explicit_precision: bool = False,
    score_matrix_bytes: int | None = None,
    score_matrix_budget_bytes: int | None = None,
) -> AttentionBackend:
    """Choose the attention backend for one call.

    Defaults to :attr:`AttentionBackend.XLA` when ``score_matrix_budget_bytes``
    is ``None``, matching :func:`jax.nn.dot_product_attention`
    (``jax/_src/nn/functions.py:1241-1249`` in ``jax 0.12.1``) and Flax's
    :class:`flax.nnx.MultiHeadAttention`, neither of which switches to cuDNN on
    its own (whereas PyTorch SDPA walks a fixed priority list and OpenXLA
    Tokamax uses explicit selection or autotuning).

    Switches to :attr:`AttentionBackend.CUDNN` only when the caller supplies a
    non-``None`` ``score_matrix_budget_bytes``, hardware eligibility holds, none
    of the blocking capabilities below are active, and ``score_matrix_bytes``
    strictly exceeds ``score_matrix_budget_bytes``. Because ``score_matrix_bytes``
    is one forward score matrix at the traced shape (per-example inside
    ``jax.vmap``), it is not a bound on compiled ``temp_size_in_bytes``; callers
    wanting cuDNN regardless of shape or ``vmap`` batching can pass
    ``score_matrix_budget_bytes=0``.

    Four capabilities force the portable path even on eligible hardware:

    * **Sown weights.** A fused kernel never materialises the attention matrix,
      so there is nothing to sow.
    * **Live dropout.** ``fused_attention_stablehlo`` marks the dropout ``seed``
      as a static argument and serialises it into the custom-call backend
      config, so it is baked into the compiled executable. A jitted training
      step would reuse a single dropout mask for every step, which is silently
      wrong rather than merely slow.
    * **Explicit chunked attention.** Callers requesting ``query_chunk_size`` or
      ``key_chunk_size`` opt into the bounded-memory online-softmax XLA scan.
    * **Explicit matmul precision.** cuDNN ignores ``jax.lax.Precision`` hints
      (such as ``Precision.HIGHEST``), so explicit precision requests route to
      the portable path where ``precision`` is honoured.

    Args:
        dtype: Computation dtype of the query, key and value arrays.
        head_dim: Size of each attention head.
        device_kind: Device platform, such as ``"gpu"`` or ``"cpu"``.
        compute_capability: CUDA compute capability, or ``None`` when unknown.
        deterministic: Whether dropout is disabled for this call.
        dropout_rate: Configured attention dropout rate.
        sow_weights: Whether the caller asked for the attention weights.
        use_chunked: Whether the caller requested chunked online-softmax XLA tiling.
        has_explicit_precision: Whether the caller supplied a non-``None`` precision.
        score_matrix_bytes: Estimated byte size of one forward XLA score matrix
            at the traced shape, or ``None`` when no shape is supplied.
        score_matrix_budget_bytes: Optional caller-chosen threshold in bytes.
            When ``None`` (the default), always selects XLA. When non-``None``,
            eligible unblocked GPU calls switch to cuDNN when
            ``score_matrix_bytes > score_matrix_budget_bytes``. Pass ``0`` to
            select cuDNN for any positive score matrix on eligible hardware.

    Returns:
        The backend to dispatch to.
    """
    exceeds_budget = _exceeds_score_matrix_budget(score_matrix_bytes, score_matrix_budget_bytes)
    blocked = (
        sow_weights
        or use_chunked
        or has_explicit_precision
        or (not deterministic and dropout_rate > 0.0)
    )
    if blocked or not exceeds_budget:
        return AttentionBackend.XLA

    if is_cudnn_eligible(
        dtype=dtype,
        head_dim=head_dim,
        device_kind=device_kind,
        compute_capability=compute_capability,
    ):
        return AttentionBackend.CUDNN
    return AttentionBackend.XLA
