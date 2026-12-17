"""Tests for the text modality's sequence processing."""

import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.modalities.text.base import create_default_text_modality_config
from artifex.generative_models.modalities.text.representations import TextProcessor


@pytest.fixture
def processor() -> TextProcessor:
    """A processor with the default text settings (512 tokens, padding token 0)."""
    return TextProcessor(config=create_default_text_modality_config(), rngs=nnx.Rngs(0))


@pytest.mark.parametrize(("max_length", "expected"), [(0, 0), (3, 3), (None, 512)])
def test_truncate_sequences_uses_the_given_length(processor, max_length, expected):
    """Only ``None`` means the configured length; 0 keeps no tokens."""
    sequences = jnp.ones((2, 600), dtype=jnp.int32)

    truncated = processor.truncate_sequences(sequences, max_length)

    assert truncated.shape == (2, expected)


@pytest.mark.parametrize(("max_length", "expected"), [(0, 0), (3, 3), (None, 512)])
def test_pad_sequences_uses_the_given_length(processor, max_length, expected):
    """Only ``None`` means the configured length; 0 keeps no tokens."""
    sequences = [jnp.array([5, 6]), jnp.array([7, 8, 9, 10])]

    padded = processor.pad_sequences(sequences, max_length)

    assert padded.shape == (2, expected)
