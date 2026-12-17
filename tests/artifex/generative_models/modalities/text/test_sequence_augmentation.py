"""Tests for the random changes to a batch of token sequences."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import ModalityConfig
from artifex.generative_models.modalities.text.representations import (
    SequenceAugmentationProcessor,
)


PAD, UNK, BOS, EOS = 0, 1, 2, 3
VOCABULARY = 1000
WINDOW = 3


def _processor(dropout_rate: float = 0.5, **text_params: int) -> SequenceAugmentationProcessor:
    params = {"vocab_size": VOCABULARY, **text_params}
    config = ModalityConfig(name="text", modality_name="text", metadata={"text_params": params})
    return SequenceAugmentationProcessor(config, dropout_rate=dropout_rate)


def _row(words: int, padding: int = 2) -> np.ndarray:
    """Return one sequence of different words between its special tokens."""
    return np.array([BOS, *range(10, 10 + words), EOS, *[PAD] * padding])


METHODS: dict[str, Callable[..., jax.Array]] = {
    "dropout": lambda module, tokens, rngs: module.apply_token_dropout(tokens, rngs=rngs),
    "substitution": lambda module, tokens, rngs: module.apply_random_substitution(
        tokens, 0.5, rngs=rngs
    ),
    "shuffle": lambda module, tokens, rngs: module.apply_sequence_shuffle(
        tokens, WINDOW, rngs=rngs
    ),
}


@pytest.mark.parametrize("method", METHODS)
class TestEveryChange:
    """What the three changes have in common."""

    def test_special_tokens_keep_their_places(self, method: str) -> None:
        """The start, end and padding tokens stay where they are."""
        tokens = jnp.stack([_row(20), np.pad(_row(11), (0, 9))])

        changed = METHODS[method](_processor(), tokens, nnx.Rngs(0))

        special = np.isin(tokens, [PAD, BOS, EOS])
        np.testing.assert_array_equal(np.asarray(changed)[special], np.asarray(tokens)[special])
        assert not np.array_equal(changed, tokens)

    def test_evaluation_mode_changes_nothing(self, method: str) -> None:
        """``eval()`` turns the change off."""
        tokens = jnp.asarray(_row(20))[None]
        module = _processor()
        module.eval()

        assert METHODS[method](module, tokens, nnx.Rngs(0)) is tokens

    def test_a_compiled_call_gives_the_same_tokens(self, method: str) -> None:
        """The change is the same inside ``nnx.jit``."""
        tokens = jnp.stack([_row(20), _row(20)])
        module = _processor()

        eager = METHODS[method](module, tokens, nnx.Rngs(0))
        compiled = nnx.jit(METHODS[method])(module, tokens, nnx.Rngs(0))

        np.testing.assert_array_equal(compiled, eager)

    def test_two_calls_draw_different_changes(self, method: str) -> None:
        """Each call draws from the next key of the caller's stream."""
        tokens = jnp.asarray(_row(60))[None]
        module, rngs = _processor(), nnx.Rngs(0)

        first, second = (METHODS[method](module, tokens, rngs) for _ in range(2))

        assert not np.array_equal(first, second)


def test_each_window_holds_its_own_words() -> None:
    """A window is a permutation of its words, the short one at the end included."""
    tokens = jnp.asarray(_row(8))[None]
    module, rngs = _processor(), nnx.Rngs(0)

    shuffled = np.stack(
        [module.apply_sequence_shuffle(tokens, WINDOW, rngs=rngs)[0] for _ in range(50)]
    )

    for start in range(1, 9, WINDOW):
        window = slice(start, min(start + WINDOW, 9))
        np.testing.assert_array_equal(
            np.sort(shuffled[:, window], axis=1), np.tile(tokens[0, window], (50, 1))
        )
        assert len(np.unique(shuffled[:, window], axis=0)) > 1


def test_windows_and_rows_are_shuffled_independently() -> None:
    """The windows of a batch do not share one order."""
    words = 60
    tokens = jnp.stack([_row(words), _row(words)])

    shuffled = _processor().apply_sequence_shuffle(tokens, WINDOW, rngs=nnx.Rngs(0))

    orders = np.asarray(shuffled)[:, 1 : words + 1].reshape(2, -1, WINDOW) % WINDOW
    assert len(np.unique(orders[0], axis=0)) > 1
    assert not np.array_equal(orders[0], orders[1])


def test_tokens_after_the_end_are_not_shuffled() -> None:
    """Only the words before the first end token move."""
    tokens = jnp.array([[BOS, 10, 11, 12, EOS, 13, 14, 15, 16, 17, 18]])
    module, rngs = _processor(), nnx.Rngs(0)

    for _ in range(10):
        shuffled = module.apply_sequence_shuffle(tokens, WINDOW, rngs=rngs)
        np.testing.assert_array_equal(shuffled[0, 4:], tokens[0, 4:])


def test_a_substitute_is_never_a_special_token() -> None:
    """Substitutes are words, wherever the config puts the special tokens."""
    module = _processor(
        vocab_size=8, pad_token_id=7, unk_token_id=0, bos_token_id=4, eos_token_id=2
    )
    tokens = jnp.full((4, 500), 5)

    changed = module.apply_random_substitution(tokens, 1.0, rngs=nnx.Rngs(0))

    assert set(np.unique(changed).tolist()) == {1, 3, 5, 6}


def test_a_substitute_does_not_depend_on_where_it_lands() -> None:
    """The places and the substitutes come from different keys."""
    tokens = jnp.full((1, 2000), 10)
    module = _processor()

    everywhere = module.apply_random_substitution(tokens, 1.0, rngs=nnx.Rngs(0))
    somewhere = module.apply_random_substitution(tokens, 0.5, rngs=nnx.Rngs(0))

    replaced = np.asarray(somewhere != tokens)
    np.testing.assert_array_equal(somewhere[replaced], everywhere[replaced])


def test_the_processor_holds_no_arrays() -> None:
    """The caller owns the keys, so the module has no state to carry."""
    assert jax.tree.leaves(nnx.state(_processor())) == []
