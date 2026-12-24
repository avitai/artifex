# Causal

**Module:** `generative_models.core.layers.causal`

**Source:** `generative_models/core/layers/causal.py`

## Overview

Causal sequence utilities for autoregressive models.

For causal and padding attention masks, use `flax.nnx.make_causal_mask`,
`flax.nnx.make_attention_mask`, and `flax.nnx.combine_masks` with `dtype=jnp.bool_`.

## Functions

### shift_right

```python
def shift_right()
```

## Module Statistics

- **Classes:** 0
- **Functions:** 1
- **Imports:** 2
