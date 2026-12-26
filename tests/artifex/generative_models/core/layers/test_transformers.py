"""Tests for transformer implementations.

These tests verify the correctness of the transformer components including:
- Feed Forward Networks
- Attention Masks
- Encoder Blocks
- Decoder Blocks
- Full Encoder/Decoder architectures
- API features like QK normalization and broadcast dropout
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from flax.nnx.nn.attention import dot_product_attention_weights
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention
from artifex.generative_models.core.layers.transformers import (
    create_transformer,
    FeedForwardNetwork,
    TransformerDecoder,
    TransformerDecoderBlock,
    TransformerEncoder,
    TransformerEncoderBlock,
)


@pytest.fixture
def rng_keys():
    """Fixture providing random keys for tests."""
    main_key = jax.random.key(42)
    keys = jax.random.split(main_key, 4)
    return {
        "params": keys[0],
        "dropout": keys[1],
        "attention": keys[2],
        "extra": keys[3],
    }


class TestFeedForwardNetwork:
    """Tests for the FeedForwardNetwork class."""

    def test_init_default(self, rng_keys):
        """Test initialization with default parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with default values
        ffn = FeedForwardNetwork(in_features=64, rngs=rngs)
        assert ffn.in_features == 64
        assert ffn.hidden_features == 64 * 4  # Default 4x multiplier
        assert ffn.out_features == 64
        assert ffn.dropout_rate == 0.0
        assert ffn.dropout is None  # No dropout by default

    def test_init_custom(self, rng_keys):
        """Test initialization with custom parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Test with custom values including dropout
        ffn = FeedForwardNetwork(
            in_features=32,
            hidden_features=128,
            out_features=16,
            dropout_rate=0.1,
            use_bias=False,
            rngs=rngs,
        )
        assert ffn.in_features == 32
        assert ffn.hidden_features == 128
        assert ffn.out_features == 16
        assert ffn.dropout_rate == 0.1
        assert ffn.dropout is not None

    def test_forward_basic(self, rng_keys):
        """Test basic forward pass."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create a module with no dropout for deterministic testing
        ffn = FeedForwardNetwork(in_features=4, hidden_features=8, out_features=4, rngs=rngs)

        # Create a sample input
        x = jnp.ones((2, 4))

        # Test forward pass
        ffn.eval()
        y = ffn(x)

        # Check shape
        assert y.shape == (2, 4)

        # The output should be deterministic given the same input
        y2 = ffn(x)
        assert jnp.allclose(y, y2)

    def test_forward_with_rngs(self, rng_keys):
        """Test forward pass with explicit rngs parameter."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create a module with dropout
        ffn = FeedForwardNetwork(in_features=4, dropout_rate=0.1, rngs=rngs)

        # Create a sample input
        x = jnp.ones((2, 4))

        # Test forward pass with explicit rngs
        y = ffn(x, rngs=rngs)
        assert y.shape == (2, 4)

    def test_dropout_behavior(self, rng_keys):
        """Test dropout functionality."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create a module with significant dropout for visible effect
        ffn = FeedForwardNetwork(in_features=8, dropout_rate=0.5, rngs=rngs)

        # Create a sample input with varied values
        key = jax.random.key(123)
        x = jax.random.normal(key, (3, 8))

        # Test without dropout (deterministic=True)
        ffn.eval()
        y_no_dropout = ffn(x, rngs=rngs)

        # Test with dropout (deterministic=False)
        ffn.train()
        y_with_dropout = ffn(x, rngs=rngs)

        # Verify shapes are the same
        assert y_no_dropout.shape == y_with_dropout.shape

        # The outputs should be different due to dropout (probabilistic test)
        # This should pass almost always with 50% dropout rate
        assert not jnp.allclose(y_no_dropout, y_with_dropout, atol=1e-6)

    def test_runtime_errors(self, rng_keys):
        """Test runtime error handling."""
        rngs_params_only = nnx.Rngs(params=rng_keys["params"])

        x = jnp.ones((2, 4))

        # An Rngs carrying only named streams has no 'dropout' stream and no
        # 'default' stream to fall back to, so it cannot supply dropout
        # randomness. The dropout key is taken at call time, so nnx.Dropout
        # rejects it there, and that rejection must surface rather than be
        # swallowed into a silently disabled dropout layer.
        ffn = FeedForwardNetwork(in_features=4, dropout_rate=0.1, rngs=rngs_params_only)
        with pytest.raises(KeyError, match="dropout"):
            ffn(x, rngs=rngs_params_only)

        # The same Rngs is fine when no dropout is requested.
        ffn_no_dropout = FeedForwardNetwork(in_features=4, dropout_rate=0.0, rngs=rngs_params_only)
        y = ffn_no_dropout(x)
        assert y.shape == (2, 4)

        # Test parameter validation during initialization
        with pytest.raises(TypeError):
            # Should fail due to missing required rngs parameter
            FeedForwardNetwork(in_features=4, dropout_rate=0.1)


class TestBooleanAttentionMasks:
    """Tests for Flax NNX boolean attention masks (#170)."""

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
    def test_combined_causal_and_padding_boolean_mask_matches_nnx(self, dtype: jnp.dtype) -> None:
        """Combined causal + padding boolean masks stay finite on all-masked rows and match x64."""
        batch, seq_len, num_heads, head_dim = 2, 4, 2, 8
        q = jax.random.normal(jax.random.key(0), (batch, seq_len, num_heads, head_dim), dtype=dtype)
        k = jax.random.normal(jax.random.key(1), (batch, seq_len, num_heads, head_dim), dtype=dtype)
        v = jax.random.normal(jax.random.key(2), (batch, seq_len, num_heads, head_dim), dtype=dtype)
        # Row 0 has 2 valid tokens + 2 padded; row 1 is fully masked (every query row all-False).
        valid = jnp.array([[True, True, False, False], [False, False, False, False]])

        causal = nnx.make_causal_mask(valid, dtype=jnp.bool_)
        padding = nnx.make_attention_mask(
            valid, valid, pairwise_fn=jnp.logical_and, dtype=jnp.bool_
        )
        combined = nnx.combine_masks(causal, padding, dtype=jnp.bool_)
        assert combined is not None
        assert combined.dtype == jnp.bool_
        assert combined.shape == (batch, 1, seq_len, seq_len)

        with jax.debug_nans(True), jax.debug_infs(True):
            out = jax.jit(lambda qq, kk, vv, m: flash_dot_product_attention(qq, kk, vv, mask=m))(
                q, k, v, combined
            )
            ref = nnx.dot_product_attention(q, k, v, mask=combined)
            assert bool(jnp.all(jnp.isfinite(out)))
            assert bool(jnp.all(jnp.isfinite(ref)))

            # Masked attention weights are identically 0.0 on unmasked query rows.
            weights = dot_product_attention_weights(q, k, mask=combined)
            assert bool(jnp.all(jnp.isfinite(weights)))
            assert float(jnp.max(jnp.abs(weights[0, :, 0, 1:]))) == 0.0
            assert float(jnp.max(jnp.abs(weights[0, :, 1, 2:]))) == 0.0

            # Unmasked query rows match a true float64 reference within problem-conditioned error.
            with jax.enable_x64(True):

                def _unmasked_ref(qq: jax.Array, kk: jax.Array, vv: jax.Array) -> jax.Array:
                    return nnx.dot_product_attention(qq, kk, vv, mask=combined)[0, :2]

                q64 = q.astype(jnp.float64)
                k64 = k.astype(jnp.float64)
                v64 = v.astype(jnp.float64)
                kappa = float(mixed_condition_number(_unmasked_ref, q64, k64, v64))
                ref64 = _unmasked_ref(q64, k64, v64)
            assert_forward_error(
                out[0, :2],
                ref64,
                condition=max(kappa, 1.0),
                what=f"boolean causal+padding attention ({dtype})",
            )

            # Compose cleanly under vmap and grad.
            def _single_loss(
                qq: jax.Array, kk: jax.Array, vv: jax.Array, m: jax.Array
            ) -> jax.Array:
                return jnp.sum(
                    flash_dot_product_attention(qq[None], kk[None], vv[None], mask=m[None])
                )

            grads = jax.jit(jax.vmap(jax.grad(_single_loss, argnums=(0, 1, 2))))(q, k, v, combined)
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    def test_transformer_blocks_accept_2d_and_3d_masks_under_jit_and_grad(self) -> None:
        """Encoder and decoder blocks isolate valid queries from padded tokens under jit/grad."""
        rngs = nnx.Rngs(0)
        enc = TransformerEncoderBlock(hidden_dim=16, num_heads=4, rngs=rngs)
        dec = TransformerDecoderBlock(hidden_dim=16, num_heads=4, rngs=rngs)
        enc.eval()
        dec.eval()
        x = jax.random.normal(jax.random.key(3), (2, 4, 16))
        memory = jax.random.normal(jax.random.key(4), (2, 5, 16))
        pad_2d = jnp.array([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=jnp.int32)
        cross_3d = (
            jnp.ones((2, 4, 5), dtype=jnp.bool_).at[0, :, 3:].set(False).at[1, :, 4:].set(False)
        )

        # Perturbing padded tokens must leave valid-position outputs bitwise unchanged.
        x_perturbed = x.at[0, 2:].set(100.0).at[1, 3:].set(-50.0)
        memory_perturbed = memory.at[0, 3:].set(100.0).at[1, 4:].set(-50.0)

        with jax.debug_nans(True), jax.debug_infs(True):
            enc_out = nnx.jit(lambda m, inp, msk: m(inp, mask=msk))(enc, x, pad_2d)
            enc_out_perturbed = nnx.jit(lambda m, inp, msk: m(inp, mask=msk))(
                enc, x_perturbed, pad_2d
            )
            assert bool(jnp.array_equal(enc_out[0, :2], enc_out_perturbed[0, :2]))
            assert bool(jnp.array_equal(enc_out[1, :3], enc_out_perturbed[1, :3]))

            dec_out = nnx.jit(
                lambda m, inp, mem, sm, cm: m(
                    inp, mem, self_attention_mask=sm, cross_attention_mask=cm
                )
            )(dec, x, memory, pad_2d, cross_3d)
            dec_out_perturbed = nnx.jit(
                lambda m, inp, mem, sm, cm: m(
                    inp, mem, self_attention_mask=sm, cross_attention_mask=cm
                )
            )(dec, x_perturbed, memory_perturbed, pad_2d, cross_3d)
            assert bool(jnp.array_equal(dec_out[0, :2], dec_out_perturbed[0, :2]))
            assert bool(jnp.array_equal(dec_out[1, :3], dec_out_perturbed[1, :3]))

            # Left-padded decoder self-attention exercises key_mask on keys preceding valid queries.
            left_pad_2d = jnp.array([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=jnp.int32)
            x_left_perturbed = x.at[0, :2].set(100.0).at[1, :1].set(-50.0)
            dec_left = nnx.jit(lambda m, inp, mem, sm: m(inp, mem, self_attention_mask=sm))(
                dec, x, memory, left_pad_2d
            )
            dec_left_perturbed = nnx.jit(
                lambda m, inp, mem, sm: m(inp, mem, self_attention_mask=sm)
            )(dec, x_left_perturbed, memory, left_pad_2d)
            assert bool(jnp.array_equal(dec_left[0, 2:], dec_left_perturbed[0, 2:]))
            assert bool(jnp.array_equal(dec_left[1, 1:], dec_left_perturbed[1, 1:]))

            # Include an all-masked row as well to exercise nnx.value_and_grad finiteness.
            all_masked_2d = jnp.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=jnp.int32)
            enc_loss, enc_grads = nnx.jit(
                nnx.value_and_grad(lambda m, inp, msk: jnp.sum(m(inp, mask=msk)))
            )(enc, x, all_masked_2d)
            assert bool(jnp.isfinite(enc_loss))
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(enc_grads))

            dec_loss, dec_grads = nnx.jit(
                nnx.value_and_grad(
                    lambda m, inp, mem, sm, cm: jnp.sum(
                        m(inp, mem, self_attention_mask=sm, cross_attention_mask=cm)
                    )
                )
            )(dec, x, memory, all_masked_2d, cross_3d)
            assert bool(jnp.isfinite(dec_loss))
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(dec_grads))


class TestTransformerEncoderBlock:
    """Tests for the TransformerEncoderBlock class."""

    def test_init_default(self, rng_keys):
        """Test initialization with default parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with default values
        block = TransformerEncoderBlock(hidden_dim=64, num_heads=4, rngs=rngs)
        assert block.hidden_dim == 64
        assert block.num_heads == 4
        assert hasattr(block, "attention")
        assert hasattr(block, "mlp")
        assert hasattr(block, "norm1")
        assert hasattr(block, "norm2")
        assert block.dropout is None  # No dropout by default

    def test_init_with_new_features(self, rng_keys):
        """Test initialization with new API features."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Test with new features
        block = TransformerEncoderBlock(
            hidden_dim=32,
            num_heads=2,
            mlp_ratio=2.0,
            dropout_rate=0.1,
            attention_dropout_rate=0.2,
            normalize_qk=True,  # New feature
            broadcast_dropout=False,  # New feature
            use_bias=False,
            rngs=rngs,
        )
        assert block.hidden_dim == 32
        assert block.num_heads == 2
        assert block.dropout_rate == 0.1
        assert block.dropout is not None

        # Check that attention layer was created with new parameters
        assert hasattr(block.attention, "normalize_qk")

    def test_forward_basic(self, rng_keys):
        """Test basic forward pass."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create a module
        block = TransformerEncoderBlock(hidden_dim=8, num_heads=2, rngs=rngs)

        # Create a sample input
        batch_size = 2
        seq_len = 3
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))

        # Test forward pass without mask
        block.eval()
        y = block(x)

        # Check shape
        assert y.shape == (batch_size, seq_len, hidden_dim)

        # Test forward pass with mask
        mask = jnp.ones((batch_size, seq_len))
        y = block(x, mask=mask)

        # Check shape
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_forward_with_rngs(self, rng_keys):
        """Test forward pass with explicit rngs."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create a module with dropout
        block = TransformerEncoderBlock(hidden_dim=8, num_heads=2, dropout_rate=0.1, rngs=rngs)

        # Create a sample input
        batch_size = 2
        seq_len = 3
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))

        # Test forward pass with explicit rngs
        y = block(x, rngs=rngs)
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_dropout_behavior(self, rng_keys):
        """Test that dropout is applied correctly."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create a module with significant dropout
        block = TransformerEncoderBlock(
            hidden_dim=8,
            num_heads=2,
            dropout_rate=0.5,
            attention_dropout_rate=0.3,
            rngs=rngs,
        )

        # Create varied input
        batch_size = 2
        seq_len = 3
        hidden_dim = 8
        key = jax.random.key(456)
        x = jax.random.normal(key, shape=(batch_size, seq_len, hidden_dim))

        # Test without dropout
        block.eval()
        y_no_dropout = block(x, rngs=rngs)

        # Test with dropout
        block.train()
        y_with_dropout = block(x, rngs=rngs)

        # Verify shapes are the same
        assert y_no_dropout.shape == y_with_dropout.shape

        # The outputs should be different due to dropout
        assert not jnp.allclose(y_no_dropout, y_with_dropout, atol=1e-6)

    def test_attention_mask_processing(self, rng_keys):
        """Test that attention masks are processed correctly."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        block = TransformerEncoderBlock(hidden_dim=8, num_heads=2, rngs=rngs)

        batch_size = 2
        seq_len = 3
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))

        # Test with 2D mask
        mask_2d = jnp.array([[1, 1, 0], [1, 0, 0]])
        block.eval()
        y = block(x, mask=mask_2d)
        assert y.shape == (batch_size, seq_len, hidden_dim)

        # Test with pre-computed 4D mask
        mask_4d = jnp.ones((batch_size, 2, seq_len, seq_len))  # 2 heads
        y = block(x, mask=mask_4d)
        assert y.shape == (batch_size, seq_len, hidden_dim)


class TestTransformerDecoderBlock:
    """Tests for the TransformerDecoderBlock class."""

    def test_init_default(self, rng_keys):
        """Test initialization with default parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with default values
        block = TransformerDecoderBlock(hidden_dim=64, num_heads=4, rngs=rngs)
        assert block.hidden_dim == 64
        assert block.num_heads == 4
        assert hasattr(block, "self_attention")
        assert hasattr(block, "cross_attention")
        assert hasattr(block, "mlp")
        assert hasattr(block, "norm1")
        assert hasattr(block, "norm2")
        assert hasattr(block, "norm3")
        assert block.dropout is None

    def test_init_with_new_features(self, rng_keys):
        """Test initialization with new API features."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Test with new features
        block = TransformerDecoderBlock(
            hidden_dim=32,
            num_heads=2,
            mlp_ratio=3.0,
            dropout_rate=0.15,
            attention_dropout_rate=0.25,
            normalize_qk=True,
            broadcast_dropout=False,
            rngs=rngs,
        )
        assert block.hidden_dim == 32
        assert block.num_heads == 2
        assert block.dropout_rate == 0.15
        assert block.dropout is not None

    def test_forward_basic(self, rng_keys):
        """Test basic forward pass."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create a module
        block = TransformerDecoderBlock(hidden_dim=8, num_heads=2, rngs=rngs)

        # Create sample inputs
        batch_size = 2
        seq_len = 3
        enc_len = 4
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # Test forward pass without masks
        block.eval()
        y = block(x, encoder_output)
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_forward_with_masks(self, rng_keys):
        """Test forward pass with various mask configurations."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        block = TransformerDecoderBlock(hidden_dim=8, num_heads=2, rngs=rngs)

        batch_size = 2
        seq_len = 3
        enc_len = 4
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # Test with self-attention mask only
        self_mask = jnp.ones((batch_size, seq_len))
        block.eval()
        y = block(x, encoder_output, self_attention_mask=self_mask)
        assert y.shape == (batch_size, seq_len, hidden_dim)

        # Test with cross-attention mask only
        cross_mask = jnp.ones((batch_size, seq_len, enc_len))
        y = block(x, encoder_output, cross_attention_mask=cross_mask)
        assert y.shape == (batch_size, seq_len, hidden_dim)

        # Test with both masks
        y = block(
            x,
            encoder_output,
            self_attention_mask=self_mask,
            cross_attention_mask=cross_mask,
        )
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_decode_mode(self, rng_keys):
        """Test decoder block in decode mode."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        block = TransformerDecoderBlock(hidden_dim=8, num_heads=2, rngs=rngs)

        batch_size = 1
        seq_len = 1  # Single token for autoregressive decoding
        enc_len = 4
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # Initialize cache for self-attention before using decode=True
        block.self_attention.init_cache(x.shape)

        # Test with decode=True
        block.eval()
        y = block(x, encoder_output, decode=True)
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_dropout_behavior(self, rng_keys):
        """Test dropout behavior in decoder block."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create a module with dropout
        block = TransformerDecoderBlock(
            hidden_dim=8,
            num_heads=2,
            dropout_rate=0.4,
            attention_dropout_rate=0.3,
            rngs=rngs,
        )

        # Create varied inputs
        batch_size = 2
        seq_len = 3
        enc_len = 4
        hidden_dim = 8

        key1, key2 = jax.random.split(jax.random.key(789))
        x = jax.random.normal(key1, shape=(batch_size, seq_len, hidden_dim))
        encoder_output = jax.random.normal(key2, shape=(batch_size, enc_len, hidden_dim))

        # Test without dropout
        block.eval()
        y_no_dropout = block(x, encoder_output, rngs=rngs)

        # Test with dropout
        block.train()
        y_with_dropout = block(x, encoder_output, rngs=rngs)

        # Verify shapes are the same
        assert y_no_dropout.shape == y_with_dropout.shape

        # The outputs should be different due to dropout
        assert not jnp.allclose(y_no_dropout, y_with_dropout, atol=1e-6)


class TestTransformerEncoder:
    """Tests for the TransformerEncoder class."""

    def test_init_default(self, rng_keys):
        """Test initialization with default parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with default values
        encoder = TransformerEncoder(num_layers=2, hidden_dim=64, num_heads=4, rngs=rngs)
        assert encoder.num_layers == 2
        assert encoder.hidden_dim == 64
        assert encoder.num_heads == 4
        assert len(encoder.layers) == 2
        assert hasattr(encoder, "norm")
        assert encoder.pos_encoding_type == "sinusoidal"
        assert encoder.pos_encoding is not None

    def test_init_with_new_features(self, rng_keys):
        """Test initialization with new API features."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Test with new features
        encoder = TransformerEncoder(
            num_layers=3,
            hidden_dim=32,
            num_heads=2,
            mlp_ratio=2.0,
            dropout_rate=0.1,
            attention_dropout_rate=0.2,
            normalize_qk=True,
            broadcast_dropout=False,
            pos_encoding_type="learned",
            max_len=512,
            rngs=rngs,
        )
        assert encoder.num_layers == 3
        assert encoder.hidden_dim == 32
        assert encoder.num_heads == 2
        assert len(encoder.layers) == 3
        assert encoder.pos_encoding_type == "learned"

    def test_forward_basic(self, rng_keys):
        """Test basic forward pass."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create a module
        encoder = TransformerEncoder(
            num_layers=2, hidden_dim=8, num_heads=2, pos_encoding_type="sinusoidal", rngs=rngs
        )

        # Create a sample input
        batch_size = 2
        seq_len = 4
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))

        # Test forward pass without mask
        encoder.eval()
        y = encoder(x)
        assert y.shape == (batch_size, seq_len, hidden_dim)

        # Test forward pass with mask
        mask = jnp.ones((batch_size, seq_len))
        y = encoder(x, mask=mask)
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_positional_encodings(self, rng_keys):
        """Test different positional encoding types."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create a sample input
        batch_size = 2
        seq_len = 4
        hidden_dim = 8  # Even for rotary
        x = jnp.ones((batch_size, seq_len, hidden_dim))

        # Test with different positional encoding types
        pos_types = ["sinusoidal", "learned", "rotary", "none"]
        for pos_type in pos_types:
            encoder = TransformerEncoder(
                num_layers=1,
                hidden_dim=hidden_dim,
                num_heads=2,
                pos_encoding_type=pos_type,
                max_len=16,
                rngs=rngs,
            )

            # Forward pass should work
            encoder.eval()
            y = encoder(x)
            assert y.shape == (batch_size, seq_len, hidden_dim)

            # Check pos_encoding parameter surface and output behaviour
            param_paths = {path for path, _ in nnx.state(encoder, nnx.Param).flat_state()}
            base_paths = {
                ("layers", 0, "attention", "key", "bias"),
                ("layers", 0, "attention", "key", "kernel"),
                ("layers", 0, "attention", "out", "bias"),
                ("layers", 0, "attention", "out", "kernel"),
                ("layers", 0, "attention", "query", "bias"),
                ("layers", 0, "attention", "query", "kernel"),
                ("layers", 0, "attention", "value", "bias"),
                ("layers", 0, "attention", "value", "kernel"),
                ("layers", 0, "mlp", "fc1", "bias"),
                ("layers", 0, "mlp", "fc1", "kernel"),
                ("layers", 0, "mlp", "fc2", "bias"),
                ("layers", 0, "mlp", "fc2", "kernel"),
                ("layers", 0, "norm1", "bias"),
                ("layers", 0, "norm1", "scale"),
                ("layers", 0, "norm2", "bias"),
                ("layers", 0, "norm2", "scale"),
                ("norm", "bias"),
                ("norm", "scale"),
            }
            if pos_type == "none":
                assert param_paths == base_paths
                expected = encoder.norm(encoder.layers[0](x))
                assert bool(jnp.array_equal(y, expected))
            else:
                assert hasattr(encoder, "pos_encoding")

    def test_sequence_length_validation(self, rng_keys):
        """Test sequence length validation with positional encodings."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create encoder with small max_len
        encoder = TransformerEncoder(
            num_layers=1,
            hidden_dim=8,
            num_heads=2,
            pos_encoding_type="sinusoidal",
            max_len=3,  # Small max length
            rngs=rngs,
        )

        # Input that exceeds max_len
        batch_size = 1
        seq_len = 5  # > max_len
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))

        # Should raise ValueError due to sequence length validation
        encoder.eval()
        with pytest.raises(ValueError, match="Sequence length.*exceeds maximum length"):
            encoder(x)

    def test_layer_consistency(self, rng_keys):
        """Test that all layers have consistent parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        encoder = TransformerEncoder(
            num_layers=3,
            hidden_dim=16,
            num_heads=4,
            normalize_qk=True,
            broadcast_dropout=False,
            rngs=rngs,
        )

        # All layers should have the same configuration
        for layer in encoder.layers:
            assert layer.hidden_dim == 16
            assert layer.num_heads == 4


class TestTransformerDecoder:
    """Tests for the TransformerDecoder class."""

    def test_init_default(self, rng_keys):
        """Test initialization with default parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with default values
        decoder = TransformerDecoder(num_layers=2, hidden_dim=64, num_heads=4, rngs=rngs)
        assert decoder.num_layers == 2
        assert decoder.hidden_dim == 64
        assert decoder.num_heads == 4
        assert len(decoder.layers) == 2
        assert hasattr(decoder, "norm")
        assert decoder.pos_encoding_type == "sinusoidal"
        assert decoder.pos_encoding is not None

    def test_init_with_new_features(self, rng_keys):
        """Test initialization with new API features."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Test with new features
        decoder = TransformerDecoder(
            num_layers=3,
            hidden_dim=32,
            num_heads=2,
            mlp_ratio=3.0,
            dropout_rate=0.15,
            attention_dropout_rate=0.25,
            normalize_qk=True,
            broadcast_dropout=False,
            pos_encoding_type="learned",
            rngs=rngs,
        )
        assert decoder.num_layers == 3
        assert decoder.hidden_dim == 32
        assert decoder.num_heads == 2
        assert len(decoder.layers) == 3
        assert decoder.pos_encoding_type == "learned"

    def test_forward_basic(self, rng_keys):
        """Test basic forward pass."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create a module
        decoder = TransformerDecoder(
            num_layers=2, hidden_dim=8, num_heads=2, pos_encoding_type="sinusoidal", rngs=rngs
        )

        # Create sample inputs
        batch_size = 2
        seq_len = 3
        enc_len = 4
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # Test forward pass without masks
        decoder.eval()
        y = decoder(x, encoder_output)
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_forward_with_masks(self, rng_keys):
        """Test forward pass with masks."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        decoder = TransformerDecoder(num_layers=1, hidden_dim=8, num_heads=2, rngs=rngs)

        batch_size = 2
        seq_len = 3
        enc_len = 4
        hidden_dim = 8
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # Test with masks
        self_mask = jnp.ones((batch_size, seq_len))
        cross_mask = jnp.ones((batch_size, seq_len, enc_len))
        decoder.eval()
        y = decoder(
            x,
            encoder_output,
            self_attention_mask=self_mask,
            cross_attention_mask=cross_mask,
        )
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_decode_mode(self, rng_keys):
        """Test decoder in autoregressive decode mode."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        decoder = TransformerDecoder(num_layers=1, hidden_dim=8, num_heads=2, rngs=rngs)

        batch_size = 1
        seq_len = 1  # Single token for autoregressive decoding
        enc_len = 4
        hidden_dim = 8
        max_length = 4
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # The cache must be allocated once, for the full decoded length, before
        # any decode=True pass. This mirrors the nnx.MultiHeadAttention contract.
        decoder.init_cache((batch_size, max_length, hidden_dim))

        # Test decode mode
        decoder.eval()
        y = decoder(x, encoder_output, decode=True)
        assert y.shape == (batch_size, seq_len, hidden_dim)

    def test_positional_encodings(self, rng_keys):
        """Test different positional encoding types."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create sample inputs
        batch_size = 2
        seq_len = 3
        enc_len = 4
        hidden_dim = 8  # Even for rotary
        x = jnp.ones((batch_size, seq_len, hidden_dim))
        encoder_output = jnp.ones((batch_size, enc_len, hidden_dim))

        # Test with different positional encoding types
        pos_types = ["sinusoidal", "learned", "rotary", "none"]
        for pos_type in pos_types:
            decoder = TransformerDecoder(
                num_layers=1,
                hidden_dim=hidden_dim,
                num_heads=2,
                pos_encoding_type=pos_type,
                rngs=rngs,
            )

            # Forward pass should work
            decoder.eval()
            y = decoder(x, encoder_output)
            assert y.shape == (batch_size, seq_len, hidden_dim)


class TestCreateTransformer:
    """Tests for the create_transformer function."""

    def test_basic_creation(self, rng_keys):
        """Test basic transformer creation."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with default values
        encoder, decoder = create_transformer(
            num_encoder_layers=2, num_decoder_layers=2, hidden_dim=64, num_heads=4, rngs=rngs
        )

        # Check encoder
        assert isinstance(encoder, TransformerEncoder)
        assert encoder.num_layers == 2
        assert encoder.hidden_dim == 64
        assert encoder.num_heads == 4
        assert encoder.pos_encoding_type == "sinusoidal"

        # Check decoder
        assert isinstance(decoder, TransformerDecoder)
        assert decoder.num_layers == 2
        assert decoder.hidden_dim == 64
        assert decoder.num_heads == 4
        assert decoder.pos_encoding_type == "sinusoidal"

    def test_new_api_features(self, rng_keys):
        """Test creation with new API features."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Test with new features
        encoder, decoder = create_transformer(
            num_encoder_layers=3,
            num_decoder_layers=2,
            hidden_dim=32,
            num_heads=4,
            normalize_qk=True,
            broadcast_dropout=False,
            dropout_rate=0.1,
            attention_dropout_rate=0.15,
            rngs=rngs,
        )

        # Both should have the new features
        assert encoder.num_layers == 3
        assert decoder.num_layers == 2
        assert encoder.hidden_dim == 32
        assert decoder.hidden_dim == 32

    def test_different_pos_encodings(self, rng_keys):
        """Test creating transformer with different positional encodings."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test with different position encodings for encoder and decoder
        encoder, decoder = create_transformer(
            num_encoder_layers=1,
            num_decoder_layers=1,
            hidden_dim=64,
            num_heads=4,
            use_different_encoder_decoder_pos=True,
            encoder_pos_encoding_type="sinusoidal",
            decoder_pos_encoding_type="learned",
            rngs=rngs,
        )

        # Check encoder and decoder have different pos encoding types
        assert encoder.pos_encoding_type == "sinusoidal"
        assert decoder.pos_encoding_type == "learned"

    def test_validation_errors(self, rng_keys):
        """Test validation and error handling."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Test error when use_different_encoder_decoder_pos but missing types
        with pytest.raises(ValueError, match="encoder_pos_encoding_type.*must be provided"):
            create_transformer(
                num_encoder_layers=1,
                num_decoder_layers=1,
                hidden_dim=64,
                num_heads=4,
                use_different_encoder_decoder_pos=True,
                rngs=rngs,
            )

        # Test error with odd hidden_dim for rotary encoding
        with pytest.raises(ValueError, match="Hidden dimension must be even for rotary"):
            create_transformer(
                num_encoder_layers=1,
                num_decoder_layers=1,
                hidden_dim=63,  # Odd number
                num_heads=3,
                pos_encoding_type="rotary",
                rngs=rngs,
            )

    def test_end_to_end_forward(self, rng_keys):
        """Test end-to-end forward pass through created transformer."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create transformer with small dimensions for testing
        encoder, decoder = create_transformer(
            num_encoder_layers=2,
            num_decoder_layers=2,
            hidden_dim=8,
            num_heads=2,
            dropout_rate=0.1,
            rngs=rngs,
        )

        # Create sample inputs
        batch_size = 2
        src_len = 4
        tgt_len = 3
        hidden_dim = 8

        src = jnp.ones((batch_size, src_len, hidden_dim))
        tgt = jnp.ones((batch_size, tgt_len, hidden_dim))

        # Test encoder forward pass
        encoder.eval()
        enc_output = encoder(src, rngs=rngs)
        assert enc_output.shape == (batch_size, src_len, hidden_dim)

        # Test decoder forward pass with encoder output
        decoder.eval()
        dec_output = decoder(tgt, enc_output, rngs=rngs)
        assert dec_output.shape == (batch_size, tgt_len, hidden_dim)

        # Test with masks
        src_mask = jnp.ones((batch_size, src_len))
        tgt_self_mask = jnp.ones((batch_size, tgt_len))
        tgt_cross_mask = jnp.ones((batch_size, tgt_len, src_len))

        enc_output = encoder(src, mask=src_mask, rngs=rngs)
        dec_output = decoder(
            tgt,
            enc_output,
            self_attention_mask=tgt_self_mask,
            cross_attention_mask=tgt_cross_mask,
            rngs=rngs,
        )
        assert dec_output.shape == (batch_size, tgt_len, hidden_dim)

    def test_parameter_consistency(self, rng_keys):
        """Test that encoder and decoder have consistent parameters."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        encoder, decoder = create_transformer(
            num_encoder_layers=2,
            num_decoder_layers=3,
            hidden_dim=32,
            num_heads=4,
            normalize_qk=True,
            broadcast_dropout=False,
            rngs=rngs,
        )

        # Both should have same basic parameters
        assert encoder.hidden_dim == decoder.hidden_dim == 32
        assert encoder.num_heads == decoder.num_heads == 4


class TestIntegration:
    """Integration tests for the complete transformer system."""

    def test_training_simulation(self, rng_keys):
        """Simulate a basic training step to ensure everything works together."""
        rngs = nnx.Rngs(params=rng_keys["params"], dropout=rng_keys["dropout"])

        # Create a complete transformer
        encoder, decoder = create_transformer(
            num_encoder_layers=2,
            num_decoder_layers=2,
            hidden_dim=16,
            num_heads=4,
            dropout_rate=0.1,
            attention_dropout_rate=0.05,
            normalize_qk=True,
            pos_encoding_type="learned",
            rngs=rngs,
        )

        # Create realistic inputs
        batch_size = 4
        src_len = 8
        tgt_len = 6
        hidden_dim = 16

        key1, key2 = jax.random.split(jax.random.key(12345))
        src = jax.random.normal(key1, (batch_size, src_len, hidden_dim))
        tgt = jax.random.normal(key2, (batch_size, tgt_len, hidden_dim))

        # Create masks with some padding
        src_mask = jnp.array(
            [
                [1, 1, 1, 1, 1, 1, 0, 0],  # 6 real tokens
                [1, 1, 1, 1, 1, 0, 0, 0],  # 5 real tokens
                [1, 1, 1, 1, 1, 1, 1, 0],  # 7 real tokens
                [1, 1, 1, 1, 1, 1, 1, 1],  # 8 real tokens
            ]
        )

        tgt_mask = jnp.array(
            [
                [1, 1, 1, 1, 0, 0],  # 4 real tokens
                [1, 1, 1, 0, 0, 0],  # 3 real tokens
                [1, 1, 1, 1, 1, 0],  # 5 real tokens
                [1, 1, 1, 1, 1, 1],  # 6 real tokens
            ]
        )

        # Forward pass (training mode)
        enc_output = encoder(src, mask=src_mask, rngs=rngs)
        dec_output = decoder(tgt, enc_output, self_attention_mask=tgt_mask, rngs=rngs)

        # Check outputs
        assert enc_output.shape == (batch_size, src_len, hidden_dim)
        assert dec_output.shape == (batch_size, tgt_len, hidden_dim)

        # Forward pass (evaluation mode)
        encoder.eval()
        enc_output_eval = encoder(src, mask=src_mask, rngs=rngs)
        decoder.eval()
        dec_output_eval = decoder(tgt, enc_output_eval, self_attention_mask=tgt_mask, rngs=rngs)

        # Shapes should be the same
        assert enc_output_eval.shape == enc_output.shape
        assert dec_output_eval.shape == dec_output.shape

        # Outputs should be different due to dropout
        assert not jnp.allclose(enc_output, enc_output_eval, atol=1e-6)
        assert not jnp.allclose(dec_output, dec_output_eval, atol=1e-6)

    def test_autoregressive_generation(self, rng_keys):
        """Test autoregressive generation pattern."""
        rngs = nnx.Rngs(params=rng_keys["params"])

        # Create transformer optimized for generation
        encoder, decoder = create_transformer(
            num_encoder_layers=1,
            num_decoder_layers=1,
            hidden_dim=8,
            num_heads=2,
            pos_encoding_type="sinusoidal",
            rngs=rngs,
        )

        # Encode source
        batch_size = 1
        src_len = 4
        hidden_dim = 8
        src = jnp.ones((batch_size, src_len, hidden_dim))
        encoder.eval()
        enc_output = encoder(src)

        # Test without decode mode (simpler approach)
        max_decode_len = 3
        generated = []

        for step in range(max_decode_len):
            # Build current target sequence
            if step == 0:
                # Start with initial token
                tgt = jnp.ones((batch_size, 1, hidden_dim))
            else:
                # Concatenate all previously generated tokens
                tgt = jnp.concatenate(generated, axis=1)

            # Decode without using cache (simpler for testing)
            decoder.eval()
            dec_output = decoder(
                tgt,
                enc_output,
                decode=False,  # Don't use caching for this test
            )

            # Take the last token's output
            next_token = dec_output[:, -1:, :]
            generated.append(next_token)

        # Final generated sequence
        final_output = jnp.concatenate(generated, axis=1)
        assert final_output.shape == (batch_size, max_decode_len, hidden_dim)

        # Test a simpler decode mode scenario
        # Initialize cache and test single token processing
        single_token = jnp.ones((batch_size, 1, hidden_dim))

        # Initialize caches
        for layer in decoder.layers:
            if hasattr(layer.self_attention, "init_cache"):
                layer.self_attention.init_cache(single_token.shape)

        # Process single token with decode=True
        dec_output = decoder(single_token, enc_output, decode=True)
        assert dec_output.shape == (batch_size, 1, hidden_dim)


class TestDropoutStreamResolution:
    """Dropout must be built from whatever rng stream ``nnx.Rngs`` resolves.

    ``nnx.Rngs`` falls back to its ``default`` stream for any unknown name, so a
    plain ``nnx.Rngs(seed)`` is a complete source for ``nnx.Dropout``. Requiring a
    literally-named ``dropout`` stream silently turned ``dropout_rate`` into a
    no-op for every caller that did not happen to declare one.
    """

    @pytest.mark.parametrize(
        "build",
        [
            lambda rngs: FeedForwardNetwork(in_features=32, dropout_rate=0.5, rngs=rngs),
            lambda rngs: TransformerEncoderBlock(
                hidden_dim=32, num_heads=2, dropout_rate=0.5, rngs=rngs
            ),
            lambda rngs: TransformerDecoderBlock(
                hidden_dim=32, num_heads=2, dropout_rate=0.5, rngs=rngs
            ),
        ],
        ids=["feed_forward", "encoder_block", "decoder_block"],
    )
    def test_dropout_is_built_without_a_named_dropout_stream(self, build):
        """A plain ``nnx.Rngs`` must still produce a working dropout layer."""
        block = build(nnx.Rngs(0))

        assert block.dropout is not None
        assert block.dropout.rate == 0.5

    def test_encoder_block_dropout_is_active_with_a_plain_rngs(self, rng_keys):
        """Requested dropout must actually perturb the forward pass."""
        block = TransformerEncoderBlock(
            hidden_dim=32, num_heads=2, dropout_rate=0.5, rngs=nnx.Rngs(0)
        )
        x = jax.random.normal(rng_keys["extra"], (2, 8, 32))

        rngs = nnx.Rngs(0)  # no named 'dropout' stream: the key falls back to 'default'
        block.train()
        first = block(x, rngs=rngs)
        second = block(x, rngs=rngs)
        block.eval()
        block.eval()
        evaluated = block(x)

        assert not jnp.allclose(first, second)
        assert not jnp.allclose(first, evaluated)

    def test_zero_rate_still_leaves_dropout_unbuilt(self):
        """``dropout_rate=0`` remains the only reason to skip the dropout layer."""
        block = TransformerEncoderBlock(hidden_dim=32, num_heads=2, rngs=nnx.Rngs(0))

        assert block.dropout is None
        assert block.mlp.dropout is None


class TestKeysWithoutADropoutStream:
    """A block without dropout accepts keys that have no dropout stream."""

    @pytest.mark.parametrize("block_type", [TransformerEncoderBlock, TransformerDecoderBlock])
    def test_a_block_without_dropout_reads_no_key(self, block_type: type[nnx.Module]) -> None:
        """``nnx.MultiHeadAttention`` would look the stream up at rate zero too."""
        block = block_type(hidden_dim=8, num_heads=2, rngs=nnx.Rngs(0))
        x = jax.random.normal(jax.random.key(1), (2, 4, 8))
        inputs = (x,) if block_type is TransformerEncoderBlock else (x, x)

        outputs = block(*inputs, rngs=nnx.Rngs(sample=2))

        assert jnp.array_equal(outputs, block(*inputs))

    def test_attention_dropout_still_needs_its_key(self) -> None:
        """Keys without a dropout stream are an error where the attention drops."""
        block = TransformerEncoderBlock(
            hidden_dim=8, num_heads=2, attention_dropout_rate=0.5, rngs=nnx.Rngs(0)
        )
        with pytest.raises(AttributeError, match="dropout"):
            block(jnp.ones((2, 4, 8)), rngs=nnx.Rngs(sample=2))


class TestDecoderCacheLifetime:
    """The kv cache must survive across incremental decoding steps."""

    def test_decode_requires_an_initialised_cache(self, rng_keys):
        """``decode=True`` without a cache must fail loudly, not silently reset."""
        decoder = TransformerDecoder(
            num_layers=1,
            hidden_dim=8,
            num_heads=2,
            pos_encoding_type="none",
            rngs=nnx.Rngs(params=rng_keys["params"]),
        )
        token = jnp.ones((1, 1, 8))
        encoder_output = jnp.ones((1, 4, 8))

        decoder.eval()
        with pytest.raises(ValueError, match="init_cache"):
            decoder(token, encoder_output, decode=True)

    def test_cache_index_advances_across_decode_steps(self, rng_keys):
        """Each decode step must append to the cache instead of rebuilding it."""
        decoder = TransformerDecoder(
            num_layers=1,
            hidden_dim=8,
            num_heads=2,
            max_len=16,
            pos_encoding_type="none",
            rngs=nnx.Rngs(params=rng_keys["params"]),
        )
        encoder_output = jnp.ones((1, 4, 8))
        decoder.init_cache((1, 6, 8))

        self_attention = decoder.layers[0].self_attention
        assert self_attention.cached_key[...].shape[1] == 6

        for expected_index in range(1, 4):
            token = jnp.ones((1, 1, 8))
            decoder.eval()
            decoder(token, encoder_output, decode=True)
            assert int(self_attention.cache_index[...]) == expected_index
