"""Tests for positional encoding implementations in transformers.

These tests verify the correctness of various positional encoding
implementations used in transformer models.
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.layers.positional import (
    apply_rope,
    LearnedPositionalEncoding,
    PositionalEncoding,
    precompute_rope_freqs,
    rotary_dot_product_attention,
    SinusoidalPositionalEncoding,
)


class TestPositionalEncoding:
    """Tests for the base PositionalEncoding class."""

    def test_base_class_init(self):
        """Test initialization of the base class."""

        class DummyPositionalEncoding(PositionalEncoding):
            def __call__(self, x, *, rngs=None):
                return x

        # Test with default parameters (no dropout)
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = DummyPositionalEncoding(dim=64, max_len=100, rngs=rngs)
        assert pe.dim == 64
        assert pe.max_len == 100
        assert pe.dropout_rate == 0.0
        assert pe.dropout is None

        # Test with custom parameters
        # If dropout_rate > 0, rngs must be provided
        key = jax.random.key(0)
        rngs_with_dropout = nnx.Rngs(dropout=key)
        pe = DummyPositionalEncoding(dim=32, max_len=50, dropout_rate=0.1, rngs=rngs_with_dropout)
        assert pe.dim == 32
        assert pe.max_len == 50
        assert pe.dropout_rate == 0.1
        assert pe.dropout is not None  # Dropout should be initialized

    def test_dropout_creation(self):
        """Test that dropout is created when dropout_rate > 0."""

        class DummyPositionalEncoding(PositionalEncoding):
            def __call__(self, x, *, rngs=None):
                return x

        # Test without dropout
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = DummyPositionalEncoding(dim=64, max_len=100, dropout_rate=0.0, rngs=rngs)
        assert pe.dropout is None

        # Test with dropout
        key = jax.random.key(0)
        rngs = nnx.Rngs(dropout=key)
        pe = DummyPositionalEncoding(dim=64, max_len=100, dropout_rate=0.1, rngs=rngs)
        assert pe.dropout is not None
        assert isinstance(pe.dropout, nnx.Dropout)
        assert pe.dropout.rate == 0.1

    def test_dropout_rngs_required(self):
        """Test that rngs is required when dropout_rate > 0."""

        class DummyPositionalEncoding(PositionalEncoding):
            def __call__(self, x, *, rngs=None):
                return x

        with pytest.raises(ValueError, match="rngs must be provided.*dropout_rate > 0"):
            DummyPositionalEncoding(dim=64, max_len=100, dropout_rate=0.1, rngs=None)


class TestSinusoidalPositionalEncoding:
    """Tests for the SinusoidalPositionalEncoding class."""

    def test_init(self):
        """Test initialization."""
        # Test default initialization (no dropout)
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = SinusoidalPositionalEncoding(dim=64, max_len=100, rngs=rngs)
        assert pe.dim == 64
        assert pe.max_len == 100
        assert pe.dropout_rate == 0.0
        assert pe.pe[...].shape == (100, 64)
        assert pe.dropout is None

        # Test with custom parameters and dropout
        key = jax.random.key(0)
        rngs_with_dropout = nnx.Rngs(dropout=key)
        pe = SinusoidalPositionalEncoding(
            dim=32, max_len=50, dropout_rate=0.1, rngs=rngs_with_dropout
        )
        assert pe.dim == 32
        assert pe.max_len == 50
        assert pe.dropout_rate == 0.1
        assert pe.pe[...].shape == (50, 32)
        assert pe.dropout is not None

    def test_odd_dimension_handling(self):
        """Test that odd dimensions are handled correctly."""
        # Test odd dimension
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = SinusoidalPositionalEncoding(dim=65, max_len=10, rngs=rngs)
        assert pe.pe[...].shape == (10, 65)
        # Should not raise any errors and produce valid values
        assert jnp.isfinite(pe.pe[...]).all()

    def test_pe_values(self):
        """Test the computed positional encoding values."""
        dim = 64
        max_len = 10
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = SinusoidalPositionalEncoding(dim=dim, max_len=max_len, dropout_rate=0.0, rngs=rngs)

        # Verify that even dimensions have sin values and odd dimensions have cos
        for pos_idx in range(max_len):
            for i in range(0, dim, 2):
                # Calculate expected values
                current_dim_val = jnp.array(i)
                div_term_val = jnp.exp(current_dim_val * (-jnp.log(10000.0) / dim))

                expected_sin = jnp.sin(pos_idx * div_term_val)
                assert jnp.allclose(pe.pe[...][pos_idx, i], expected_sin, atol=1e-6)

                if i + 1 < dim:
                    expected_cos = jnp.cos(pos_idx * div_term_val)
                    assert jnp.allclose(pe.pe[...][pos_idx, i + 1], expected_cos, atol=1e-6)

    def test_forward(self):
        """Test forward pass."""
        batch_size = 2
        seq_len = 5
        dim = 64

        x = jnp.zeros((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = SinusoidalPositionalEncoding(dim=dim, max_len=10, rngs=rngs)
        pe.eval()
        y = pe(x)
        assert jnp.allclose(y, pe.pe[...][:seq_len, :])  # Broadcasting handles batch
        assert y.shape == (batch_size, seq_len, dim)

        x = jnp.ones((batch_size, seq_len, dim))
        y = pe(x)
        expected = x + pe.pe[...][:seq_len, :]
        assert jnp.allclose(y, expected)
        assert y.shape == (batch_size, seq_len, dim)

    def test_forward_with_dropout(self):
        """Test forward pass with dropout."""
        batch_size = 2
        seq_len = 5
        dim = 64
        dropout_rate = 0.5

        x = jnp.ones((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(dropout=key)
        pe = SinusoidalPositionalEncoding(dim=dim, max_len=10, dropout_rate=dropout_rate, rngs=rngs)

        # Test deterministic mode
        pe.eval()
        y_deterministic = pe(x, rngs=rngs)
        expected = x + pe.pe[...][:seq_len, :]
        assert jnp.allclose(y_deterministic, expected)

        # Test with dropout (non-deterministic)
        pe.train()
        y_with_dropout = pe(x, rngs=rngs)
        assert y_with_dropout.shape == (batch_size, seq_len, dim)
        # With dropout, output should be different (most of the time)
        # Note: This is probabilistic, but with 50% dropout it's very likely to be different

    def test_dropout_rngs_parameter(self):
        """Test that rngs parameter is properly passed to dropout."""
        batch_size = 2
        seq_len = 5
        dim = 64
        dropout_rate = 0.1

        x = jnp.ones((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(dropout=key)
        pe = SinusoidalPositionalEncoding(dim=dim, max_len=10, dropout_rate=dropout_rate, rngs=rngs)

        # Test that calling without rngs in non-deterministic mode still works
        # (should use the rngs from initialization)
        y = pe(x, rngs=rngs)
        assert y.shape == (batch_size, seq_len, dim)

    def test_sequence_length_validation(self):
        """Test that an error is raised when sequence length exceeds max_len."""
        dim = 64
        max_len = 10
        batch_size = 2
        seq_len = 15  # > max_len

        x = jnp.ones((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = SinusoidalPositionalEncoding(dim=dim, max_len=max_len, rngs=rngs)
        pe.eval()
        with pytest.raises(ValueError, match="Sequence length.*exceeds maximum length"):
            pe(x)

    def test_keyword_only_arguments(self):
        """Test that deterministic and rngs are keyword-only arguments."""
        batch_size = 2
        seq_len = 5
        dim = 64

        x = jnp.ones((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(default=key)
        pe = SinusoidalPositionalEncoding(dim=dim, max_len=10, rngs=rngs)

        # This should work (keyword arguments)
        pe.eval()
        y = pe(x)
        assert y.shape == (batch_size, seq_len, dim)

        # This should fail (positional arguments)
        with pytest.raises(TypeError):
            pe(x, True)  # deterministic as positional argument


class TestLearnedPositionalEncoding:
    """Tests for the LearnedPositionalEncoding class."""

    def test_init(self):
        """Test initialization."""
        key_params = jax.random.key(0)

        # Test without dropout
        rngs_params_only = nnx.Rngs(params=key_params)
        pe_no_dropout = LearnedPositionalEncoding(dim=64, max_len=100, rngs=rngs_params_only)
        assert pe_no_dropout.dim == 64
        assert pe_no_dropout.max_len == 100
        assert pe_no_dropout.dropout_rate == 0.0
        assert isinstance(pe_no_dropout.pe, nnx.Param)
        assert pe_no_dropout.pe[...].shape == (100, 64)
        assert pe_no_dropout.dropout is None

        # Test with dropout
        key_dropout = jax.random.key(1)
        rngs_with_dropout = nnx.Rngs(params=key_params, dropout=key_dropout)
        pe_with_dropout = LearnedPositionalEncoding(
            dim=32, max_len=50, dropout_rate=0.1, rngs=rngs_with_dropout
        )
        assert pe_with_dropout.dim == 32
        assert pe_with_dropout.max_len == 50
        assert pe_with_dropout.dropout_rate == 0.1
        assert pe_with_dropout.pe[...].shape == (50, 32)
        assert pe_with_dropout.dropout is not None

    def test_rngs_required(self):
        """Test that rngs is required for initialization."""
        with pytest.raises(
            TypeError,  # rngs is now a required parameter, so TypeError for missing argument
        ):
            LearnedPositionalEncoding(dim=64, max_len=100)

    def test_custom_kernel_init(self):
        """Test initialization with custom kernel initializer."""

        def ones_init(key, shape):
            return jnp.ones(shape)

        key = jax.random.key(0)
        rngs = nnx.Rngs(params=key)
        pe = LearnedPositionalEncoding(dim=64, max_len=10, kernel_init=ones_init, rngs=rngs)
        assert jnp.all(pe.pe[...] == 1.0)

    def test_trainable_parameter(self):
        """Test that the positional encoding parameter is trainable."""
        key = jax.random.key(0)
        rngs = nnx.Rngs(params=key)
        pe = LearnedPositionalEncoding(dim=64, max_len=10, rngs=rngs)
        assert isinstance(pe.pe, nnx.Param)

    def test_forward(self):
        """Test forward pass."""
        batch_size = 2
        seq_len = 5
        dim = 64

        x = jnp.zeros((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(params=key)
        pe = LearnedPositionalEncoding(dim=dim, max_len=10, rngs=rngs)
        pe.eval()
        y = pe(x)
        assert jnp.allclose(y, pe.pe[...][:seq_len, :])
        assert y.shape == (batch_size, seq_len, dim)

        x = jnp.ones((batch_size, seq_len, dim))
        y = pe(x)
        expected = x + pe.pe[...][:seq_len, :]
        assert jnp.allclose(y, expected)
        assert y.shape == (batch_size, seq_len, dim)

    def test_forward_with_dropout(self):
        """Test forward pass with dropout."""
        batch_size = 2
        seq_len = 5
        dim = 64
        dropout_rate = 0.5

        x = jnp.ones((batch_size, seq_len, dim))
        key_params = jax.random.key(0)
        key_dropout = jax.random.key(1)
        rngs = nnx.Rngs(params=key_params, dropout=key_dropout)
        pe = LearnedPositionalEncoding(dim=dim, max_len=10, dropout_rate=dropout_rate, rngs=rngs)

        pe.eval()
        y_deterministic = pe(x, rngs=rngs)
        expected = x + pe.pe[...][:seq_len, :]
        assert jnp.allclose(y_deterministic, expected)

        pe.train()
        y_with_dropout = pe(x, rngs=rngs)
        assert y_with_dropout.shape == (batch_size, seq_len, dim)

    def test_sequence_length_validation(self):
        """Test that an error is raised when sequence length exceeds max_len."""
        dim = 64
        max_len = 10
        batch_size = 2
        seq_len = 15  # > max_len

        x = jnp.ones((batch_size, seq_len, dim))
        key = jax.random.key(0)
        rngs = nnx.Rngs(params=key)
        pe = LearnedPositionalEncoding(dim=dim, max_len=max_len, rngs=rngs)
        pe.eval()
        with pytest.raises(ValueError, match="Sequence length.*exceeds maximum length"):
            pe(x)

    def test_different_initializations(self):
        """Test that different random keys produce different initializations."""
        key1 = jax.random.key(0)
        key2 = jax.random.key(1)
        rngs1 = nnx.Rngs(params=key1)
        rngs2 = nnx.Rngs(params=key2)

        pe1 = LearnedPositionalEncoding(dim=64, max_len=10, rngs=rngs1)
        pe2 = LearnedPositionalEncoding(dim=64, max_len=10, rngs=rngs2)

        # Different random keys should produce different initializations
        assert not jnp.allclose(pe1.pe[...], pe2.pe[...])


class TestIntegration:
    """Integration tests for positional encodings."""

    def test_all_encodings_same_output_shape(self):
        """Test that all encoding types produce the same output shape."""
        batch_size = 2
        seq_len = 5
        dim = 64

        x = jnp.ones((batch_size, seq_len, dim))

        # Sinusoidal
        key1 = jax.random.key(0)
        rngs1 = nnx.Rngs(default=key1)
        sin_pe = SinusoidalPositionalEncoding(dim=dim, max_len=10, rngs=rngs1)
        sin_pe.eval()
        y_sin = sin_pe(x)

        # Learned
        key = jax.random.key(0)
        rngs = nnx.Rngs(params=key)
        learned_pe = LearnedPositionalEncoding(dim=dim, max_len=10, rngs=rngs)
        learned_pe.eval()
        y_learned = learned_pe(x)

        # Rotary (Flax nnx.RoPE)
        rotary_pe = nnx.RoPE(embedding_size=dim, max_seq_len=10)
        y_rotary = rotary_pe(x)

        # All should have the same shape
        assert y_sin.shape == y_learned.shape == y_rotary.shape == (batch_size, seq_len, dim)

    def test_encodings_modify_input_differently(self):
        """Test that different encoding types modify the input differently."""
        batch_size = 1
        seq_len = 3
        dim = 64

        x = jnp.ones((batch_size, seq_len, dim))

        # Get outputs from different encodings
        key1 = jax.random.key(0)
        rngs1 = nnx.Rngs(default=key1)
        sin_pe = SinusoidalPositionalEncoding(dim=dim, max_len=10, rngs=rngs1)
        sin_pe.eval()
        y_sin = sin_pe(x)

        key = jax.random.key(0)
        rngs = nnx.Rngs(params=key)
        learned_pe = LearnedPositionalEncoding(dim=dim, max_len=10, rngs=rngs)
        learned_pe.eval()
        y_learned = learned_pe(x)

        rotary_pe = nnx.RoPE(embedding_size=dim, max_seq_len=10)
        y_rotary = rotary_pe(x)

        # They should produce different outputs
        assert not jnp.allclose(y_sin, y_learned)
        assert not jnp.allclose(y_sin, y_rotary)
        assert not jnp.allclose(y_learned, y_rotary)


@pytest.mark.parametrize("encoding", [SinusoidalPositionalEncoding])
def test_a_fixed_table_is_not_a_parameter(encoding: type[PositionalEncoding]) -> None:
    """An optimizer over the parameters has nothing to update."""
    module = encoding(dim=8, max_len=4, rngs=nnx.Rngs(0))

    assert not jax.tree.leaves(nnx.state(module, nnx.Param))


class TestRotaryAttention:
    """``rotary_dot_product_attention`` against its definition."""

    def test_scores_depend_on_the_distance_between_positions(self) -> None:
        """One query and one key repeated at every position score the same at each distance."""
        length, depth = 12, 8
        query, key = jax.random.normal(jax.random.key(0), (2, depth))
        angles = precompute_rope_freqs(depth, length)
        rotated = [apply_rope(jnp.tile(x, (length, 1)), *angles) for x in (query, key)]

        scores = rotated[0] @ rotated[1].T

        # An angle below ``length`` carries a rounding error of at most ``length`` eps times
        # the two roundings of its frequency and product, and sin, cos, the rotation and the
        # sum of ``depth`` products add one eps each.
        norms = jnp.linalg.norm(query) * jnp.linalg.norm(key)
        bound = 2 * (2 * length + depth + 4) * jnp.finfo(jnp.float32).eps * norms
        for distance in range(1 - length, length):
            diagonal = jnp.diagonal(scores, distance)
            assert jnp.max(jnp.abs(diagonal - diagonal[0])) <= bound

    def test_it_is_the_attention_of_the_rotated_queries_and_keys(self) -> None:
        """Queries and keys are rotated by position, and the values are not."""
        query, key, value = jax.random.normal(jax.random.key(1), (3, 2, 5, 3, 4))
        angles = precompute_rope_freqs(4, 5)

        def attention(query: jax.Array, key: jax.Array, value: jax.Array) -> jax.Array:
            """Attention [length, depth] without a batch or several projections."""
            scores = apply_rope(query, *angles) @ apply_rope(key, *angles).T / jnp.sqrt(4)
            return jax.nn.softmax(scores, axis=-1) @ value

        expected = jax.vmap(jax.vmap(attention, in_axes=1, out_axes=1))(query, key, value)

        # Scores below ``size`` have an absolute error of a few eps times ``size``, which the
        # softmax turns into a relative error of twice that, next to the sums of 5 and 4 terms.
        size = jnp.max(jnp.linalg.norm(query, axis=-1)) * jnp.max(jnp.linalg.norm(key, axis=-1))
        bound = 2 * (2 * size * 8 + 10) * jnp.finfo(jnp.float32).eps * jnp.max(jnp.abs(value))
        actual = rotary_dot_product_attention(query, key, value)
        assert jnp.max(jnp.abs(actual - expected)) <= bound

    def test_precompute_rope_freqs_accepts_positions_array(self) -> None:
        """Passing explicit positions matches slicing the standard arange frequency table."""
        depth, max_len = 8, 6
        sin_full, cos_full = precompute_rope_freqs(depth, max_len)
        sin_ar, cos_ar = precompute_rope_freqs(depth, positions=jnp.arange(max_len))
        assert jnp.array_equal(sin_ar, sin_full)
        assert jnp.array_equal(cos_ar, cos_full)

        positions = jnp.array([[2], [4]], dtype=jnp.int32)
        sin_pos, cos_pos = precompute_rope_freqs(depth, positions=positions)
        assert jnp.array_equal(sin_pos, sin_full[positions])
        assert jnp.array_equal(cos_pos, cos_full[positions])


@pytest.mark.parametrize(
    "encoding_cls",
    [SinusoidalPositionalEncoding, LearnedPositionalEncoding],
)
def test_positional_encoding_position_offset_out_of_bounds_raises(
    encoding_cls: type[PositionalEncoding],
) -> None:
    """Out-of-bounds concrete position_offset raises ValueError instead of clamping."""
    module = encoding_cls(dim=8, max_len=4, rngs=nnx.Rngs(0))
    x = jnp.zeros((1, 1, 8), dtype=jnp.float32)

    with pytest.raises(ValueError, match="exceeds maximum length 4"):
        module(x, position_offset=4)

    with pytest.raises(ValueError, match="exceeds maximum length 4"):
        module(x, position_offset=6)

    with pytest.raises(ValueError, match="non-negative"):
        module(x, position_offset=-1)
