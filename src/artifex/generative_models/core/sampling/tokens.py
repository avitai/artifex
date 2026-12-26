"""Draw tokens from a model's logits, one at a time or a whole sequence."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from substrax.math import working_float_dtype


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
    work_dtype = working_float_dtype(logits.dtype)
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


def decode_tokens_cached[CacheT](  # noqa: PLR0913  # mirrors decode_tokens options
    step_fn: Callable[[CacheT, jax.Array, jax.Array], tuple[CacheT, jax.Array]],
    initial_cache: CacheT,
    sequences: jax.Array,
    start: int,
    key: jax.Array,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> jax.Array:
    """Prefill ``sequences[:, :start]`` and generate ``sequences[:, start:]`` via ``jax.lax.scan``.

    Uses the exact same per-position key folding ``jax.random.fold_in(key, position)`` as
    :func:`decode_tokens` so cached and uncached decoding share identical random draws.

    Args:
        step_fn: Pure step ``(cache, token_col, position) -> (next_cache, logits)`` where
            ``token_col`` has shape ``(batch, 1)``, ``position`` is a scalar ``int32`` index,
            and ``logits`` has shape ``(batch, vocabulary)``.
        initial_cache: Initial cache pytree allocated for ``sequences.shape``.
        sequences: Token buffer ``(batch, length)`` whose first ``start`` tokens are given.
        start: First position to fill, at least 1.
        key: Random key; position ``t`` uses ``fold_in(key, t)``.
        temperature: See :func:`sample_token`.
        top_k: See :func:`sample_token`.
        top_p: See :func:`sample_token`.

    Returns:
        Filled token buffer of shape ``(batch, length)``.

    Raises:
        ValueError: If ``start < 1``.
    """
    if start < 1:
        raise ValueError("decoding needs at least one given token")
    _require_valid_options(temperature, top_k, top_p)
    _batch, length = sequences.shape
    if start >= length:
        return sequences

    def _prefill_body(cache: CacheT, position: jax.Array) -> tuple[CacheT, jax.Array]:
        token_col = jax.lax.dynamic_slice_in_dim(sequences, position, 1, axis=1)
        return step_fn(cache, token_col, position)

    cache, prefill_logits = jax.lax.scan(
        _prefill_body, initial_cache, jnp.arange(start, dtype=jnp.int32)
    )
    last_logits = prefill_logits[-1]

    if start == length - 1:
        final_token = sample_token(
            last_logits,
            jax.random.fold_in(key, jnp.asarray(start, dtype=jnp.int32)),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        ).astype(sequences.dtype)
        return sequences.at[:, start].set(final_token)

    def _gen_body(
        carry: tuple[CacheT, jax.Array], position: jax.Array
    ) -> tuple[tuple[CacheT, jax.Array], jax.Array]:
        cur_cache, prev_logits = carry
        drawn = sample_token(
            prev_logits,
            jax.random.fold_in(key, position),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        ).astype(sequences.dtype)
        next_cache, next_logits = step_fn(cur_cache, drawn[:, None], position)
        return (next_cache, next_logits), drawn

    (_cache, final_logits), generated = jax.lax.scan(
        _gen_body,
        (cache, last_logits),
        jnp.arange(start, length - 1, dtype=jnp.int32),
    )
    final_token = sample_token(
        final_logits,
        jax.random.fold_in(key, jnp.asarray(length - 1, dtype=jnp.int32)),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    ).astype(sequences.dtype)
    all_generated = jnp.concatenate([jnp.swapaxes(generated, 0, 1), final_token[:, None]], axis=1)
    return jnp.concatenate([sequences[:, :start], all_generated], axis=1)
