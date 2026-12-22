# Positional

**Module:** `artifex.generative_models.core.layers.positional`

**Source:** `src/artifex/generative_models/core/layers/positional.py`

Position encodings for sequence models.

## Modules

Each is called as `encoding(x, rngs=None)` on `x` of shape `(batch, length, dim)` and returns the
same shape. `rngs` is needed in training mode with a dropout rate above zero.

- `PositionalEncoding`: the base class.
- `SinusoidalPositionalEncoding`: adds the fixed sines and cosines of Vaswani et al. (2017).
- `LearnedPositionalEncoding`: adds a trained vector per position.

For rotary position embeddings (Su et al., 2021, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)),
use `flax.nnx.RoPE` directly or the attention helper `rotary_dot_product_attention`.

The fixed tables are `nnx.Variable`s, so an optimizer over `nnx.Param` leaves them alone.

## Functions

- `precompute_rope_freqs(dim, max_seq_len, base=10000)`: the rotation angles' sines and cosines,
  each of shape `(max_seq_len, dim // 2)`. `dim` must be even.
- `apply_rope(x, freqs_sin, freqs_cos)`: rotates `x` of shape `(..., length, dim)`.
- `rotary_dot_product_attention(query, key, value, ...)`: attention that rotates the queries and
  keys first. Pass it as `attention_fn` to `nnx.MultiHeadAttention`.

```python
import jax.numpy as jnp

from artifex.generative_models.core.layers.positional import apply_rope, precompute_rope_freqs

freqs_sin, freqs_cos = precompute_rope_freqs(dim=64, max_seq_len=512)
query = jnp.ones((2, 8, 128, 64))  # (batch, heads, length, dim)
rotated = apply_rope(query, freqs_sin, freqs_cos)
```
