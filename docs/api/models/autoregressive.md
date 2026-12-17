# Autoregressive Models API Reference

Complete API documentation for autoregressive models in Artifex.

## Overview

Autoregressive models include:

- **PixelCNN**: Pixel-by-pixel image generation
- **WaveNet**: Audio waveform generation
- **Transformer-based**: GPT-style text generation
- **MAR (Masked Autoregressive)**: Masked autoregressive models

## API

### Base Class

::: artifex.generative_models.models.autoregressive.base.AutoregressiveModel

`AutoregressiveModel(vocab_size, sequence_length, *, rngs, precision=None)` is the shared base. Build
one of its subclasses, such as `PixelCNN`, `WaveNet` or `TransformerAutoregressiveModel`, from its
config.

### Configuration

```python
from artifex.generative_models.core.configuration import (
    TransformerConfig,
    TransformerNetworkConfig,
)

config = TransformerConfig(
    name="autoregressive_model",
    sequence_length=256,
    vocab_size=10000,
    num_layers=6,
    network=TransformerNetworkConfig(
        name="transformer_network",
        hidden_dims=(512,),
        activation="gelu",
        embed_dim=512,
        num_heads=8,
    ),
)
```

## Related Documentation

- [Autoregressive Models Guide](../../user-guide/models/autoregressive-guide.md) - Conceptual overview
- [Autoregressive Concepts](../../user-guide/concepts/autoregressive-explained.md) - Understanding autoregressive modeling

## References

- van den Oord et al., "Pixel Recurrent Neural Networks" (2016)
- van den Oord et al., "WaveNet: A Generative Model for Raw Audio" (2016)
- Radford et al., "Language Models are Unsupervised Multitask Learners" (2019)
