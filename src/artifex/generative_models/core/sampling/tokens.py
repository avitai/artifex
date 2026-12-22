"""Draw tokens from a model's logits, one at a time or a whole sequence."""

from collections.abc import Callable

import jax
import jax.numpy as jnp


def sample_token(
    logits: jax.Array,
    key: jax.Array,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> jax.Array:
    """Draw one token per row.

    The temperature applies first, then ``top_k``, then ``top_p`` on the distribution that
    ``top_k`` leaves, as in tunix's ``sample_top_p``. ``top_p`` keeps the smallest set of most
    likely tokens whose probability reaches it (Holtzman et al. 2020,
    https://arxiv.org/abs/1904.09751). An option outside its range raises ``ValueError``.

    Args:
        logits: Unnormalised log-probabilities, shape ``(..., vocabulary)``.
        key: The random key of this draw.
        temperature: Positive divisor of the logits; higher is more random.
        top_k: How many of the most likely tokens to keep (``None`` keeps all).
        top_p: The probability the kept tokens reach, in ``(0, 1]`` (``None`` keeps all).

    Returns:
        Token ids, shape ``(...)``.
    """
    _require_valid_options(temperature, top_k, top_p)
    vocabulary = logits.shape[-1]
    kept = vocabulary if top_k is None else min(top_k, vocabulary)
    probability = 1.0 if top_p is None else top_p
    # Half precision cannot accumulate a large vocabulary's probabilities.
    with jax.numpy_dtype_promotion("standard"):
        work_dtype = jnp.promote_types(logits.dtype, jnp.float32)
    scaled = logits.astype(work_dtype) / jnp.asarray(temperature, dtype=work_dtype)
    if kept == vocabulary and probability == 1.0:
        return jax.random.categorical(key, scaled)

    ranked, tokens = jax.lax.top_k(scaled, kept)
    if probability < 1.0:
        probabilities = jax.nn.softmax(ranked, axis=-1)
        more_likely = jnp.cumsum(probabilities, axis=-1) - probabilities
        ranked = jnp.where(
            more_likely < jnp.asarray(probability, dtype=probabilities.dtype),
            ranked,
            jnp.asarray(-jnp.inf, dtype=ranked.dtype),
        )
    rank = jax.random.categorical(key, ranked)
    return jnp.take_along_axis(tokens, rank[..., None], axis=-1)[..., 0]


def _require_valid_options(temperature: float, top_k: int | None, top_p: float | None) -> None:
    """Refuse options of :func:`sample_token` outside their range."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")


def decode_tokens(  # noqa: PLR0913  # the options of sample_token, by the same names
    logits_of: Callable[[jax.Array], jax.Array],
    sequences: jax.Array,
    start: int,
    key: jax.Array,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
) -> jax.Array:
    """Fill a token buffer from left to right, each token drawn given those before it.

    Args:
        logits_of: Maps the buffer, shape ``(batch, length)``, to logits of shape
            ``(batch, length, vocabulary)`` whose position ``t`` predicts token ``t + 1``.
            It is traced once, so it must not change state.
        sequences: The token buffer, whose first ``start`` tokens are given.
        start: The first position to fill, at least 1.
        key: The random key; position ``t`` uses ``fold_in(key, t)``.
        temperature: See :func:`sample_token`.
        top_k: See :func:`sample_token`.
        top_p: See :func:`sample_token`.
        eos_token_id: The token that ends a sequence (``None`` fills the buffer). Decoding
            stops when every sequence has ended.
        pad_token_id: The token written after the end of a sequence.

    Returns:
        The filled buffer.

    Raises:
        ValueError: If no token is given to predict the first one from.
    """
    if start < 1:
        raise ValueError("decoding needs at least one given token")
    batch, length = sequences.shape

    def is_unfinished(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        position, _, ended = state
        return (position < length) & ~jnp.all(ended)

    def fill_position(
        state: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        position, tokens, ended = state
        drawn = sample_token(
            logits_of(tokens)[:, position - 1],
            jax.random.fold_in(key, position),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        ).astype(tokens.dtype)
        drawn = jnp.where(ended, jnp.asarray(pad_token_id, tokens.dtype), drawn)
        if eos_token_id is not None:
            ended = ended | (drawn == jnp.asarray(eos_token_id, dtype=drawn.dtype))
        return (
            position + jnp.asarray(1, dtype=position.dtype),
            tokens.at[:, position].set(drawn),
            ended,
        )

    state = (
        jnp.asarray(start),
        sequences.at[:, start:].set(jnp.asarray(pad_token_id, dtype=sequences.dtype)),
        jnp.zeros(batch, bool),
    )
    return jax.lax.while_loop(is_unfinished, fill_position, state)[1]
