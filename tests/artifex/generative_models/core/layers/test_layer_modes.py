"""A layer's mode comes from ``.train()``, ``.eval()`` or ``nnx.view``, never from a call flag.

A freshly built layer is in training mode, as ``nnx.Dropout`` is: it applies dropout and needs
the caller's ``rngs``. ``.eval()`` turns dropout off in every sublayer, so an evaluation call
takes no ``rngs`` and repeats exactly. No ``__call__`` accepts a ``deterministic`` argument, so
nothing can override the mode the module holds.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.layers.positional import (
    LearnedPositionalEncoding,
    RotaryPositionalEncoding,
    SinusoidalPositionalEncoding,
)
from artifex.generative_models.core.layers.transformers import (
    FeedForwardNetwork,
    TransformerDecoder,
    TransformerDecoderBlock,
    TransformerEncoder,
    TransformerEncoderBlock,
)


HIDDEN = 16
RATE = 0.5


def _params() -> nnx.Rngs:
    return nnx.Rngs(params=jax.random.key(1))


def _inputs() -> jax.Array:
    return jax.random.normal(jax.random.key(7), (2, 6, HIDDEN))


Case = tuple[Callable[[], nnx.Module], int]

# Each case builds a layer whose every dropout site is active, and says how many copies of the
# input its call takes (a decoder also takes the encoder output).
CASES: dict[str, Case] = {
    "FeedForwardNetwork": (
        lambda: FeedForwardNetwork(HIDDEN, 32, dropout_rate=RATE, rngs=_params()),
        1,
    ),
    "TransformerEncoderBlock": (
        lambda: TransformerEncoderBlock(
            HIDDEN, 2, 32, dropout_rate=RATE, attention_dropout_rate=RATE, rngs=_params()
        ),
        1,
    ),
    "TransformerEncoderBlock, attention dropout only": (
        lambda: TransformerEncoderBlock(
            HIDDEN, 2, 32, dropout_rate=0.0, attention_dropout_rate=RATE, rngs=_params()
        ),
        1,
    ),
    "TransformerDecoderBlock": (
        lambda: TransformerDecoderBlock(
            HIDDEN, 2, 32, dropout_rate=RATE, attention_dropout_rate=RATE, rngs=_params()
        ),
        2,
    ),
    "TransformerEncoder": (
        lambda: TransformerEncoder(2, HIDDEN, 2, 32, dropout_rate=RATE, rngs=_params()),
        1,
    ),
    "TransformerDecoder": (
        lambda: TransformerDecoder(2, HIDDEN, 2, 32, dropout_rate=RATE, rngs=_params()),
        2,
    ),
    "SinusoidalPositionalEncoding": (
        lambda: SinusoidalPositionalEncoding(HIDDEN, 32, dropout_rate=RATE, rngs=_params()),
        1,
    ),
    "LearnedPositionalEncoding": (
        lambda: LearnedPositionalEncoding(HIDDEN, 32, dropout_rate=RATE, rngs=_params()),
        1,
    ),
    "RotaryPositionalEncoding": (
        lambda: RotaryPositionalEncoding(HIDDEN, 32, dropout_rate=RATE, rngs=_params()),
        1,
    ),
}


def _dropout(seed: int) -> nnx.Rngs:
    return nnx.Rngs(dropout=jax.random.key(seed))


@pytest.fixture(params=list(CASES), name="case")
def _case(request: pytest.FixtureRequest) -> tuple[nnx.Module, tuple[jax.Array, ...]]:
    build, arity = CASES[request.param]
    return build(), (_inputs(),) * arity


def test_a_fresh_layer_trains(case: tuple[nnx.Module, tuple[jax.Array, ...]]) -> None:
    layer, inputs = case

    first = np.asarray(layer(*inputs, rngs=_dropout(0)))
    same_key = np.asarray(layer(*inputs, rngs=_dropout(0)))
    other_key = np.asarray(layer(*inputs, rngs=_dropout(1)))

    np.testing.assert_array_equal(first, same_key)
    assert not np.array_equal(first, other_key)


def test_a_training_call_without_rngs_is_refused(
    case: tuple[nnx.Module, tuple[jax.Array, ...]],
) -> None:
    layer, inputs = case

    with pytest.raises(ValueError, match="rngs"):
        layer(*inputs)


def test_eval_turns_dropout_off_and_needs_no_rngs(
    case: tuple[nnx.Module, tuple[jax.Array, ...]],
) -> None:
    layer, inputs = case
    layer.eval()

    first = np.asarray(layer(*inputs))
    second = np.asarray(layer(*inputs))

    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(first, second)


def test_train_after_eval_turns_dropout_back_on(
    case: tuple[nnx.Module, tuple[jax.Array, ...]],
) -> None:
    layer, inputs = case
    layer.eval()
    evaluated = np.asarray(layer(*inputs))
    layer.train()

    trained = np.asarray(layer(*inputs, rngs=_dropout(0)))

    assert not np.array_equal(trained, evaluated)


def test_an_evaluation_view_matches_eval_and_leaves_the_layer_training(
    case: tuple[nnx.Module, tuple[jax.Array, ...]],
) -> None:
    layer, inputs = case
    view = nnx.view(layer, deterministic=True)

    viewed = np.asarray(view(*inputs))
    still_training = np.asarray(layer(*inputs, rngs=_dropout(0)))
    layer.eval()

    np.testing.assert_array_equal(viewed, np.asarray(layer(*inputs)))
    assert not np.array_equal(still_training, viewed)


def test_no_call_takes_a_mode_flag(case: tuple[nnx.Module, tuple[jax.Array, ...]]) -> None:
    layer, inputs = case

    with pytest.raises(TypeError, match="deterministic"):
        layer(*inputs, deterministic=True, rngs=_dropout(0))
