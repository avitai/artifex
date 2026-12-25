"""Tests for drawing a token from filtered logits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chisquare

from artifex.generative_models.core.sampling.tokens import decode_tokens, sample_token


DRAWS = 1000


def _drawn(probabilities: list[float], **options: float | int) -> set[int]:
    """The tokens that appear in many independent draws from one distribution."""
    logits = jnp.log(jnp.tile(jnp.asarray(probabilities), (DRAWS, 1)))
    return set(sample_token(logits, jax.random.key(0), **options).tolist())


def test_top_p_keeps_the_smallest_set_that_reaches_it() -> None:
    """0.4 + 0.35 is the first sum that reaches 0.5, so exactly those two stay."""
    assert _drawn([0.25, 0.4, 0.35], top_p=0.5) == {1, 2}


def test_top_p_stops_at_the_token_that_reaches_it() -> None:
    """A token is dropped once the more likely ones already hold ``top_p``."""
    assert _drawn([0.5, 0.25, 0.25], top_p=0.5) == {0}


def test_top_p_of_one_changes_nothing() -> None:
    """The whole distribution is the nucleus of probability one."""
    logits = jax.random.normal(jax.random.key(1), (DRAWS, 5))
    key = jax.random.key(0)
    assert jnp.array_equal(sample_token(logits, key, top_p=1.0), sample_token(logits, key))


def test_top_k_keeps_the_most_likely_tokens() -> None:
    """Only the ``top_k`` most likely tokens are drawn."""
    assert _drawn([0.1, 0.5, 0.4], top_k=2) == {1, 2}


def test_top_k_beyond_the_vocabulary_keeps_every_token() -> None:
    """A large ``top_k`` is no filter."""
    assert _drawn([0.3, 0.4, 0.3], top_k=10) == {0, 1, 2}


def test_temperature_applies_before_top_p() -> None:
    """A flatter distribution needs more tokens to reach the same probability."""
    probabilities = [0.8, 0.15, 0.05]
    assert _drawn(probabilities, top_p=0.5) == {0}
    assert _drawn(probabilities, top_p=0.5, temperature=10.0) == {0, 1}


@pytest.mark.parametrize(
    "options", [{"temperature": 0.0}, {"top_k": 0}, {"top_p": 0.0}, {"top_p": 1.5}]
)
def test_values_without_a_meaning_are_refused(options: dict[str, float]) -> None:
    """A filter that keeps nothing, or a division by zero, is an error."""
    with pytest.raises(ValueError, match=next(iter(options))):
        sample_token(jnp.zeros((1, 3)), jax.random.key(0), **options)


def test_it_compiles_and_maps() -> None:
    """The draw is the same under ``jit`` and ``vmap`` over keys."""
    logits = jax.random.normal(jax.random.key(2), (4, 6))
    keys = jax.random.split(jax.random.key(3), 5)

    def draw(key: jax.Array) -> jax.Array:
        return sample_token(logits, key, temperature=0.7, top_k=4, top_p=0.8)

    eager = jnp.stack([draw(key) for key in keys])
    assert jnp.array_equal(jax.jit(jax.vmap(draw))(keys), eager)


VOCABULARY = 5


def _count_up(tokens: jax.Array) -> jax.Array:
    """Logits that predict each token's successor, modulo the vocabulary."""
    return 100.0 * jax.nn.one_hot((tokens + 1) % VOCABULARY, VOCABULARY)


def test_decoding_continues_the_given_tokens() -> None:
    """Each position is filled from the prediction at the one before it."""
    sequences = jnp.array([[3, 1, 0, 0, 0], [0, 2, 0, 0, 0]])
    decoded = decode_tokens(_count_up, sequences, 2, jax.random.key(0), top_k=1)
    assert decoded.tolist() == [[3, 1, 2, 3, 4], [0, 2, 3, 4, 0]]


def test_a_sequence_ends_at_its_own_end_token() -> None:
    """One that has ended is padded while the others go on."""
    sequences = jnp.array([[2, 0, 0, 0], [0, 0, 0, 0]])
    decoded = decode_tokens(
        _count_up, sequences, 1, jax.random.key(0), top_k=1, eos_token_id=3, pad_token_id=4
    )
    assert decoded.tolist() == [[2, 3, 4, 4], [0, 1, 2, 3]]


def test_decoding_pads_what_it_does_not_reach() -> None:
    """Once every sequence has ended, the rest of the buffer is padding."""
    decoded = decode_tokens(
        _count_up,
        jnp.array([[2, 1, 1, 1]]),
        1,
        jax.random.key(0),
        top_k=1,
        eos_token_id=3,
        pad_token_id=4,
    )
    assert decoded.tolist() == [[2, 3, 4, 4]]


def test_decoding_needs_a_given_token() -> None:
    """The first token cannot be predicted from nothing."""
    with pytest.raises(ValueError, match="given token"):
        decode_tokens(_count_up, jnp.zeros((1, 3), jnp.int32), 0, jax.random.key(0))


def test_decoding_is_the_same_compiled_and_mapped() -> None:
    """``jit`` and ``vmap`` over keys draw what the plain calls draw."""
    sequences = jnp.zeros((2, 6), jnp.int32)
    keys = jax.random.split(jax.random.key(0), 3)

    def draw(key: jax.Array) -> jax.Array:
        return decode_tokens(lambda t: 0.1 * _count_up(t) / 10.0, sequences, 1, key)

    plain = jnp.stack([draw(key) for key in keys])
    assert jnp.array_equal(jax.jit(jax.vmap(draw))(keys), plain)
    assert len({tuple(row) for row in plain.reshape(-1, 6).tolist()}) > 1


def test_sample_and_decode_tokens_work_under_strict_dtype_promotion() -> None:
    """``sample_token`` and ``decode_tokens`` succeed under strict promotion for bf16/fp32/fp64."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        key = jax.random.key(7)
        for dt in (jnp.bfloat16, jnp.float32, jnp.float64):
            logits = jnp.array([[0.1, 2.0, 0.5, -1.0]], dtype=dt)
            tok = sample_token(logits, key, temperature=0.8, top_k=3, top_p=0.9)
            assert tok.shape == (1,)
            assert 0 <= int(tok[0]) < 4

            seqs = jnp.array([[0, 0, 0, 0]], dtype=jnp.int32)
            decoded = decode_tokens(
                lambda t, d=dt: (
                    jnp.asarray(100.0, dtype=d)
                    * jax.nn.one_hot(
                        (t + jnp.asarray(1, dtype=t.dtype)) % VOCABULARY, VOCABULARY, dtype=d
                    )
                ),
                seqs,
                1,
                key,
                temperature=0.9,
                top_k=2,
                top_p=0.95,
                eos_token_id=3,
                pad_token_id=4,
            )
            assert decoded.tolist() == [[0, 1, 2, 3]]


def test_sample_token_matches_filtered_renormalized_distribution_chi_squared() -> None:
    """Filtered draws match exact renormalized probabilities at false-failure rate 1e-4."""
    alpha = 1e-4
    n_draws = 20_000
    base_probs = np.array([0.40, 0.35, 0.15, 0.07, 0.03], dtype=np.float64)
    temperature = 0.8
    # Reference logits warper order: temperature -> top_k=3 -> top_p=0.85.
    scaled = np.log(base_probs) / temperature
    scaled_top_k = scaled[:3]
    top_k_probs = np.exp(scaled_top_k - np.max(scaled_top_k))
    top_k_probs /= top_k_probs.sum()
    # Cumulative probabilities before each token: [0.0, p0, p0 + p1].
    keep_mask = (np.cumsum(top_k_probs) - top_k_probs) < 0.85
    expected_probs = top_k_probs[keep_mask]
    expected_probs /= expected_probs.sum()
    n_kept = int(keep_mask.sum())
    assert n_kept == 2

    logits = jnp.broadcast_to(jnp.log(jnp.asarray(base_probs, dtype=jnp.float32)), (n_draws, 5))
    draws = np.asarray(
        sample_token(logits, jax.random.key(42), temperature=temperature, top_k=3, top_p=0.85)
    )
    counts = np.bincount(draws, minlength=5)
    assert int(counts[n_kept:].sum()) == 0

    _, p_value = chisquare(counts[:n_kept], f_exp=expected_probs * n_draws)
    assert p_value > alpha

    # Positive control: an unfiltered distribution over the kept support fails the same test.
    uniform_expected = np.full(n_kept, n_draws / n_kept)
    _, wrong_p_value = chisquare(counts[:n_kept], f_exp=uniform_expected)
    assert wrong_p_value < alpha


def test_sample_token_near_zero_temperature_selects_argmax() -> None:
    """As temperature approaches zero, draws concentrate on the argmax token."""
    logits = jnp.broadcast_to(jnp.array([0.2, 1.5, 1.1, -0.4], dtype=jnp.float32), (256, 4))
    draws = sample_token(logits, jax.random.key(11), temperature=1e-6)
    assert jnp.all(draws == 1)


def test_sample_token_large_vocabulary_float32_and_float64_calibration() -> None:
    """Large-vocabulary draws match exact entropy in float32 and float64, rejecting temp drift.

    Draws 10,000 samples in 10 chunks of 1,000 rows to bound peak memory. At V = 16,384
    with Zipf(1.1) probabilities, JAX's ``categorical`` shows no measurable float32 vs
    float64 divergence (measured < 2e-4 nats at 1,000,000 draws against standard error
    3.2e-3 nats); this test pins calibration at both dtypes and verifies a 0.98 temperature
    shift is rejected by the 4-standard-error bound.
    """
    vocab_size = 16_384
    n_chunks = 10
    chunk_size = 1_000
    n_draws = n_chunks * chunk_size
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    probs = ranks ** (-1.1)
    probs /= probs.sum()
    neg_log_p = -np.log(probs)
    true_entropy = float(np.sum(probs * neg_log_p))
    true_std = float(np.sqrt(np.sum(probs * (neg_log_p - true_entropy) ** 2)))
    mc_se = true_std / np.sqrt(n_draws)
    bound = 4.0 * mc_se

    def _chunked_entropy(logits: jax.Array, *, temperature: float = 1.0) -> float:
        keys = jax.random.split(jax.random.key(123), n_chunks)
        total = 0.0
        for chunk_key in keys:
            draws = np.asarray(
                sample_token(
                    jnp.broadcast_to(logits, (chunk_size, vocab_size)),
                    chunk_key,
                    temperature=temperature,
                )
            )
            total += float(np.sum(neg_log_p[draws]))
        return total / n_draws

    with jax.enable_x64(True):
        logits_f64 = jnp.log(jnp.asarray(probs, dtype=jnp.float64))
        logits_f32 = logits_f64.astype(jnp.float32)
        for dtype, logits in ((jnp.float32, logits_f32), (jnp.float64, logits_f64)):
            empirical_entropy = _chunked_entropy(logits)
            # 4 Monte Carlo standard errors corresponds to two-sided false-failure rate < 1e-4.
            assert abs(empirical_entropy - true_entropy) < bound, (
                f"{dtype}: empirical_entropy={empirical_entropy:.4f}, "
                f"true_entropy={true_entropy:.4f}, mc_se={mc_se:.4f}"
            )

        # Positive control: at T = 0.97, exact E_{p_T}[-log p] shifts by -0.302 nats
        # (se = 0.0309), leaving a 5.7-se margin past the 0.126-nat bound (one-sided
        # false-failure rate < 1e-4).
        miscalibrated_entropy = _chunked_entropy(logits_f32, temperature=0.97)
        assert abs(miscalibrated_entropy - true_entropy) > bound
