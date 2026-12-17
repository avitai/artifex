"""Tests for reading the text settings of a modality config."""

import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import ModalityConfig
from artifex.generative_models.modalities.text.base import (
    create_default_text_modality_config,
    create_default_text_params,
    resolve_text_params,
    TextModality,
)
from artifex.generative_models.modalities.text.evaluation import (
    compute_diversity_metrics,
    compute_semantic_similarity,
    TextEvaluationSuite,
)
from artifex.generative_models.modalities.text.representations import (
    PositionEncodingProcessor,
    SequenceAugmentationProcessor,
    TextProcessor,
    TokenizationProcessor,
)


def _config(**text_params: int | str | bool) -> ModalityConfig:
    """A text config that gives only ``text_params``."""
    return ModalityConfig(
        name="text", modality_name="text", metadata={"text_params": dict(text_params)}
    )


def test_settings_left_out_take_the_default():
    """The given settings win and every other one is the default."""
    expected = create_default_text_params() | {"vocab_size": 50, "pad_token_id": 9}

    assert resolve_text_params(_config(vocab_size=50, pad_token_id=9)) == expected


def test_a_config_without_text_settings_takes_the_defaults():
    """A config with no text settings resolves to the defaults."""
    config = ModalityConfig(name="text", modality_name="text")

    assert resolve_text_params(config) == create_default_text_params()


@pytest.mark.parametrize(
    "consumer",
    [
        TextModality,
        TextProcessor,
        TokenizationProcessor,
        PositionEncodingProcessor,
        lambda config, rngs: SequenceAugmentationProcessor(config),
    ],
)
def test_every_consumer_reads_the_same_settings(consumer):
    """Each text module stores the resolved value of every setting it keeps."""
    config = _config(vocab_size=50)
    module = consumer(config, rngs=nnx.Rngs(0, augment=1))
    resolved = resolve_text_params(config)
    kept = {name: getattr(module, name) for name in resolved if hasattr(module, name)}

    assert kept
    assert kept == {name: resolved[name] for name in kept}


def test_vocabulary_coverage_uses_the_default_vocabulary_size():
    """Coverage divides by the same default vocabulary size as the other text code."""
    suite = TextEvaluationSuite(_config(), rngs=nnx.Rngs(0))

    coverage = suite.compute_vocabulary_coverage(jnp.array([[5, 6, 6, 0]]))

    assert coverage == 2 / create_default_text_params()["vocab_size"]


def test_semantic_similarity_is_the_token_overlap_without_padding():
    """The score is shared tokens over all tokens, ignoring the padding token."""
    generated = jnp.array([[5, 6, 7, 9], [9, 9, 9, 9], [5, 9, 9, 9]])
    reference = jnp.array([[6, 7, 8, 9], [9, 9, 9, 9], [9, 9, 9, 9]])

    similarity = compute_semantic_similarity(generated, reference, _config(pad_token_id=9))

    assert similarity.tolist() == [0.5, 1.0, 0.0]


def test_diversity_metrics_count_tokens_without_padding():
    """Diversity is measured against the configured vocabulary, ignoring padding."""
    tokens = jnp.array([[5, 6, 9], [5, 6, 9], [7, 9, 9], [5, 6, 8]])

    metrics = compute_diversity_metrics(tokens, _config(vocab_size=16, pad_token_id=9))

    assert metrics == {
        "sequence_diversity": 0.75,
        "vocab_diversity": 0.25,
        "avg_length": 2.0,
        "unique_sequences": 3,
        "total_sequences": 4,
    }


def test_default_config_survives_a_round_trip() -> None:
    """Loading the saved default config gives back an equal config."""
    config = create_default_text_modality_config()

    assert ModalityConfig.from_dict(config.to_dict()) == config
