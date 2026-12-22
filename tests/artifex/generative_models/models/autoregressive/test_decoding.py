"""Every decoder fills token ``t`` from the prediction at ``t - 1``, as the loss trains it."""

from collections.abc import Callable
from itertools import product

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.configuration import (
    PixelCNNConfig,
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.core.configuration.autoregressive_config import WaveNetConfig
from artifex.generative_models.models.autoregressive import (
    PixelCNN,
    TransformerAutoregressiveModel,
    WaveNet,
)
from artifex.generative_models.models.autoregressive.base import AutoregressiveModel


VOCABULARY = 5
LENGTH = 6
PROMPT = jnp.array([3, 1])


def _transformer(dropout_rate: float = 0.0) -> TransformerAutoregressiveModel:
    network = TransformerNetworkConfig(
        name="network", hidden_dims=(16,), activation="gelu", embed_dim=16, num_heads=2
    )
    config = TransformerConfig(
        name="transformer",
        vocab_size=VOCABULARY,
        sequence_length=LENGTH,
        network=network,
        num_layers=1,
        dropout_rate=dropout_rate,
    )
    return TransformerAutoregressiveModel(config, rngs=nnx.Rngs(0))


def _wavenet() -> WaveNet:
    config = WaveNetConfig(
        name="wavenet",
        vocab_size=VOCABULARY,
        sequence_length=LENGTH,
        residual_channels=8,
        skip_channels=8,
        num_blocks=1,
        layers_per_block=2,
        kernel_size=2,
    )
    return WaveNet(config, rngs=nnx.Rngs(0))


def _is_greedy(model: AutoregressiveModel, sequences: jax.Array, start: int) -> bool:
    """Whether each token from ``start`` on is the most likely one given those before it."""
    predicted = jnp.argmax(model(sequences)["logits"], axis=-1)
    return bool(jnp.array_equal(sequences[:, start:], predicted[:, start - 1 : -1]))


@pytest.mark.parametrize("build", [_transformer, _wavenet])
def test_generate_starts_from_the_start_token(build: Callable[[], AutoregressiveModel]) -> None:
    """Without a prompt, token 0 is the start token and the rest is predicted from it."""
    model = build()
    sequences = model.generate(n_samples=2, top_k=1, rngs=nnx.Rngs(sample=1))
    assert sequences.shape == (2, LENGTH)
    assert not sequences[:, 0].any()
    assert _is_greedy(model, sequences, 1)


@pytest.mark.parametrize("build", [_transformer, _wavenet])
def test_a_conditioned_sample_continues_its_prefix(
    build: Callable[[], AutoregressiveModel],
) -> None:
    """The first new token is predicted from the last token of the prefix."""
    model = build()
    sequences = model.sample_with_conditioning(
        PROMPT[None], n_samples=2, temperature=1e-4, rngs=nnx.Rngs(sample=1)
    )
    assert jnp.array_equal(sequences[:, :2], jnp.tile(PROMPT, (2, 1)))
    assert _is_greedy(model, sequences, 2)


def test_the_transformer_continues_a_prompt() -> None:
    """``generate(prompt=...)`` follows the same rule."""
    model = _transformer()
    sequences = model.generate(prompt=PROMPT, top_k=1, rngs=nnx.Rngs(sample=1))
    assert jnp.array_equal(sequences[0, :2], PROMPT)
    assert _is_greedy(model, sequences, 2)


def test_the_wavenet_continues_a_prefix() -> None:
    """``conditional_generate`` follows the same rule."""
    model = _wavenet()
    sequences = model.conditional_generate(
        PROMPT, max_new_tokens=4, temperature=1e-4, rngs=nnx.Rngs(sample=1)
    )
    assert _is_greedy(model, sequences, 2)


def test_beam_search_finds_the_most_likely_sequence() -> None:
    """With a beam as wide as every prefix, the search is exhaustive."""
    model = _transformer()
    continuations = jnp.array(list(product(range(VOCABULARY), repeat=2)))
    candidates = jnp.concatenate([jnp.tile(PROMPT, (len(continuations), 1)), continuations], axis=1)
    log_probs = jax.nn.log_softmax(model(candidates)["logits"], axis=-1)
    scores = jnp.take_along_axis(log_probs[:, 1:3], continuations[..., None], axis=-1)[..., 0]
    best = jnp.argmax(jnp.sum(scores, axis=1))

    sequences, beam_scores = model.beam_search(PROMPT, beam_size=VOCABULARY, max_length=4)

    assert jnp.array_equal(sequences[0], candidates[best])
    assert len({tuple(row) for row in sequences.tolist()}) == VOCABULARY
    assert jnp.all(jnp.diff(beam_scores) <= 0)


def test_the_transformer_does_not_attend_to_masked_tokens() -> None:
    """Changing a masked-out token leaves every other position's prediction as it was."""
    model = _transformer()
    tokens = jnp.array([[0, 3, 1, 2]])
    changed = tokens.at[0, 0].set(4)
    visible = jnp.array([[False, True, True, True]])

    masked = model(tokens, mask=visible)["logits"][:, 1:]
    assert jnp.array_equal(masked, model(changed, mask=visible)["logits"][:, 1:])
    assert not jnp.allclose(masked, model(tokens)["logits"][:, 1:])


def test_generation_does_not_drop_units() -> None:
    """A model in training mode is scored in inference mode, and stays in training mode."""
    model = _transformer(dropout_rate=0.5)
    model.train()
    sequences = model.generate(n_samples=2, top_k=1, rngs=nnx.Rngs(sample=1))
    assert model.dropout.deterministic is False
    model.eval()
    assert _is_greedy(model, sequences, 1)


@pytest.mark.parametrize("build", [_transformer, _wavenet])
def test_generation_compiles(build: Callable[[], AutoregressiveModel]) -> None:
    """A compiled call draws the tokens of the plain call."""
    model = build()

    @nnx.jit
    def generate(model: AutoregressiveModel, key: jax.Array) -> jax.Array:
        return model.generate(n_samples=2, rngs=nnx.Rngs(sample=key))

    key = jax.random.key(1)
    plain = model.generate(n_samples=2, rngs=nnx.Rngs(sample=key))
    assert jnp.array_equal(generate(model, key), plain)


def _pixel_cnn() -> PixelCNN:
    config = PixelCNNConfig(
        name="pixel_cnn",
        image_shape=(2, 2, 1),
        hidden_channels=8,
        num_layers=1,
        num_residual_blocks=1,
    )
    return PixelCNN(config, rngs=nnx.Rngs(0))


@pytest.mark.parametrize(
    ("build", "draw"),
    [
        (_transformer, lambda model, rngs: model.generate(n_samples=2, top_k=2, rngs=rngs)),
        (_transformer, lambda model, rngs: model.beam_search(PROMPT, beam_size=2)),
        (_wavenet, lambda model, rngs: model.generate(n_samples=2, rngs=rngs)),
        (_pixel_cnn, lambda model, rngs: model.generate(n_samples=2, top_k=2, rngs=rngs)),
        (
            _pixel_cnn,
            lambda model, rngs: model.inpaint(
                jnp.zeros((2, 2, 1)), jnp.eye(2, dtype=jnp.int32), rngs=rngs
            ),
        ),
    ],
    ids=["transformer", "beam-search", "wavenet", "pixel-cnn", "inpaint"],
)
def test_a_second_draw_compiles_nothing(
    build: Callable[[], AutoregressiveModel],
    draw: Callable[[AutoregressiveModel, nnx.Rngs], object],
) -> None:
    """A plain call reuses the compiled loop of the call before it, with the current weights."""
    model, twin = build(), build()
    first = draw(model, nnx.Rngs(sample=1))
    with expect_compiles(0):
        second = draw(twin, nnx.Rngs(sample=1))
    assert all(map(jnp.array_equal, jax.tree.leaves(second), jax.tree.leaves(first)))


def test_a_draw_reads_the_weights_of_its_own_call() -> None:
    """Weights changed between two calls change the second call's tokens."""
    model = _wavenet()
    before = model.generate(n_samples=2, top_k=1, rngs=nnx.Rngs(sample=1))
    other = nnx.state(WaveNet(model.config, rngs=nnx.Rngs(7)), nnx.Param)
    nnx.update(model, other)
    sequences = model.generate(n_samples=2, top_k=1, rngs=nnx.Rngs(sample=1))
    assert not jnp.array_equal(sequences, before)
    assert _is_greedy(model, sequences, 1)


def test_the_wavenet_reads_a_masked_start_as_no_history() -> None:
    """Padding on the left gives the predictions of the sequence without it."""
    model = _wavenet()
    tokens = jnp.array([[3, 1, 2]])
    padded = jnp.concatenate([jnp.full((1, 2), 4), tokens], axis=1)
    visible = jnp.array([[False, False, True, True, True]])

    with_padding = model(padded, mask=visible)["logits"][:, 2:]
    assert_forward_error(
        with_padding, model(tokens)["logits"], condition=1.0, what="wavenet left-padded logits"
    )
    assert not jnp.allclose(with_padding, model(padded)["logits"][:, 2:])
