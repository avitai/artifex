# Flash Attention

**Module:** `generative_models.core.layers.flash_attention`

**Source:** `generative_models/core/layers/flash_attention.py`

## Overview

`FlashMultiHeadAttention` is a drop-in replacement for `flax.nnx.MultiHeadAttention`.
It subclasses it rather than reimplementing it, so the projections, decode cache,
sown attention weights and dropout are the reference implementations. The only
things this module adds are the choice of attention kernel and a `causal` flag.

Two kernels are reachable, both through the public JAX API:

| Backend | Used when | Notes |
| --- | --- | --- |
| `cudnn` | Inputs are eligible, nothing forces XLA, and the dense XLA score matrix exceeds `score_matrix_budget_bytes` (default 16 MiB) | NVIDIA's fused kernel |
| `xla`   | Default (matching `jax.nn.dot_product_attention(implementation=None)`) | Delegates to `flax.nnx.nn.attention.dot_product_attention` |

Selection happens in artifex following `jax.nn.dot_product_attention`'s XLA
default (`jax/_src/nn/functions.py:1241-1249` at `jax 0.12.1`) and switching
eligible half-precision GPU calls to cuDNN only when the dense XLA score matrix
(`batch_size * num_heads * query_length * key_length * acc_itemsize`) exceeds
`DEFAULT_XLA_SCORE_MATRIX_BUDGET_BYTES` (16 MiB). Short-sequence workloads stay
on XLA without cuDNN launch overhead, while large score matrices switch to cuDNN
to avoid quadratic memory materialisation.

Based on:

- Flash Attention paper: <https://arxiv.org/abs/2205.14135>
- Flash Attention 2: <https://arxiv.org/abs/2307.08691>

## Eligibility

The fused kernel is used only when every one of these holds:

- The computation dtype is `bfloat16` or `float16`. **`float32` is rejected by
  cuDNN**, and `param_dtype` defaults to `float32`, so the default configuration
  runs on the portable path. Set `dtype=jnp.bfloat16` to reach the fused kernel.
- `head_dim` is a multiple of 8, and at most 128 below sm90 or 256 from sm90 up.
- A CUDA device is present.

Two capabilities always force the portable path:

- **`sow_weights=True`** — a fused kernel never materialises the attention
  matrix, so there is nothing to sow.
- **Live dropout** — the fused kernel takes its dropout seed as a compile-time
  constant and serialises it into the custom-call backend config. A jitted
  training step would reuse a single dropout mask for every step, so fusing live
  dropout would be silently wrong rather than merely fast. Inference and training
  with `dropout_rate=0.0` are unaffected.

Call `resolve_backend()` to see which kernel a configuration will reach:

```python
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.layers import FlashMultiHeadAttention

attention = FlashMultiHeadAttention(
    num_heads=8,
    in_features=512,
    dtype=jnp.bfloat16,
    param_dtype=jnp.bfloat16,
    decode=False,
    rngs=nnx.Rngs(0),
)
attention.resolve_backend()  # AttentionBackend.XLA (default without shape)
attention.resolve_backend(batch_size=4, query_length=512, key_length=512)  # AttentionBackend.CUDNN on an eligible GPU
```

## Float64

On the portable path, flax's `dot_product_attention` hands attention without
dropout or sown weights to `jax.nn.dot_product_attention`, which computes its
softmax in `float32` for every input dtype. Float64 attention would then agree
with a float64 reference only to about `2e-7`.

`flash_dot_product_attention` follows the rule that float64-preserving
implementations use, a softmax in `promote_types(dtype, float32)` (AlphaFold 3's
`jax/attention/xla_attention.py`, equinox's `nn/_attention.py`). A computation
dtype wider than `float32` takes flax's own `dot_product_attention_weights`
path, whose softmax runs in the input dtype. `bfloat16`, `float16` and `float32`
are unaffected: in `float32` an `nnx.MultiHeadAttention` given this function
traces to the same program as with flax's default.

Every `nnx.MultiHeadAttention` in Artifex passes
`attention_fn=flash_dot_product_attention`.

## Padding

Padding is expressed with sequence lengths rather than segment identifiers,
because cuDNN accelerates the former natively:

```python
from artifex.generative_models.core.layers import flash_dot_product_attention

output = flash_dot_product_attention(
    query, key, value,
    query_seq_lengths=lengths,
    key_value_seq_lengths=lengths,
)
```

Packing several documents into one sequence is not supported. The public JAX API
exposes no packed layout, and the private one requires Hopper.

## Classes

### FlashMultiHeadAttention

```python
class FlashMultiHeadAttention(nnx.MultiHeadAttention)
```

Accepts every `nnx.MultiHeadAttention` argument, plus:

- `causal: bool = False` — apply causal masking without building an explicit
  mask. The fused kernel skips the masked region rather than computing and
  discarding it.

### AttentionBackend

```python
class AttentionBackend(StrEnum)
```

Members: `CUDNN`, `XLA`.

## Functions

### flash_dot_product_attention

```python
def flash_dot_product_attention(query, key, value, bias=None, mask=None, *, ...)
```

Satisfies the `attention_fn` contract of `nnx.MultiHeadAttention`, so it can be
passed to any nnx attention module.

### is_cudnn_eligible

```python
def is_cudnn_eligible(*, dtype, head_dim, device_kind, compute_capability) -> bool
```

Pure predicate over the cuDNN constraints, so the rules stay testable without a GPU.

### select_attention_backend

```python
def select_attention_backend(*, dtype, head_dim, device_kind, compute_capability,
                             deterministic, dropout_rate, sow_weights,
                             use_chunked=False, has_explicit_precision=False,
                             score_matrix_bytes=None,
                             score_matrix_budget_bytes=DEFAULT_XLA_SCORE_MATRIX_BUDGET_BYTES) -> AttentionBackend
```

Defaults to XLA like JAX and selects cuDNN only when hardware eligibility holds,
no blocking condition is active, and `score_matrix_bytes > score_matrix_budget_bytes`.
