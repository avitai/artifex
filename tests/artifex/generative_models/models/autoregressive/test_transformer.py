"""Tests for transformer autoregressive models."""

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import (
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.factory import create_model
from artifex.generative_models.models.autoregressive import TransformerAutoregressiveModel
from tests.artifex.generative_models.models.autoregressive._reference64 import (
    transformer_ref64_and_cond,
)


@pytest.fixture
def rngs():
    """Standard fixture for random number generators."""
    return nnx.Rngs(
        params=jax.random.key(42), sample=jax.random.key(123), dropout=jax.random.key(456)
    )


@pytest.fixture
def network_config():
    """Standard network configuration for testing."""
    return TransformerNetworkConfig(
        name="test_network",
        hidden_dims=(256, 512),
        activation="gelu",
        embed_dim=256,
        num_heads=4,
        mlp_ratio=2.0,  # mlp_dim = 256 * 2 = 512
        dropout_rate=0.1,
    )


@pytest.fixture
def transformer_config(network_config):
    """Standard transformer configuration for testing."""
    return TransformerConfig(
        name="test_transformer",
        vocab_size=1000,
        sequence_length=128,
        network=network_config,
        num_layers=4,
        dropout_rate=0.1,
    )


class TestTransformerAutoregressiveModel:
    """Test suite for TransformerAutoregressiveModel."""

    def test_model_initialization(self, transformer_config, rngs: nnx.Rngs):
        """Test basic model initialization."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)

        assert model.vocab_size == transformer_config.vocab_size
        assert model.sequence_length == transformer_config.sequence_length
        assert model.embed_dim == transformer_config.network.embed_dim
        assert model.num_layers == transformer_config.num_layers
        assert model.num_heads == transformer_config.network.num_heads
        assert model.mlp_dim == int(
            transformer_config.network.embed_dim * transformer_config.network.mlp_ratio
        )
        assert model.dropout_rate == transformer_config.dropout_rate

    def test_forward_pass_shapes(self, transformer_config, rngs: nnx.Rngs):
        """Test forward pass produces correct output shapes."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        model.eval()

        batch_size = 2
        seq_len = 64
        inputs = jax.random.randint(
            jax.random.key(0), (batch_size, seq_len), 0, transformer_config.vocab_size
        )

        # Forward pass
        outputs = model(inputs)

        # Check output shape
        expected_shape = (batch_size, seq_len, transformer_config.vocab_size)
        assert "logits" in outputs
        assert outputs["logits"].shape == expected_shape

        # Check output is finite
        assert jnp.isfinite(outputs["logits"]).all()

    def test_generation_basic(self, transformer_config, rngs: nnx.Rngs):
        """Test basic text generation."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)

        # Start with a short prompt
        prompt = jnp.array([[1, 2, 3]])  # Shape: (1, 3)

        # Generate continuation
        generated = model.generate(prompt=prompt, max_length=10, rngs=rngs)

        # Check output shape and content
        assert generated.shape[0] == 1  # Batch size
        assert generated.shape[1] <= 10  # Max length
        assert jnp.array_equal(generated[:, :3], prompt)  # Prompt preserved

        # Check generated tokens are valid
        assert jnp.all(generated >= 0)
        assert jnp.all(generated < transformer_config.vocab_size)

    def test_generation_with_temperature(self, transformer_config, rngs: nnx.Rngs):
        """Test generation with different temperature settings."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        prompt = jnp.array([[1, 2]])

        # High temperature (more random)
        gen_high_temp = model.generate(prompt=prompt, max_length=8, temperature=2.0, rngs=rngs)

        # Low temperature (more deterministic)
        gen_low_temp = model.generate(prompt=prompt, max_length=8, temperature=0.1, rngs=rngs)

        # Both should be valid
        assert gen_high_temp.shape == gen_low_temp.shape
        assert jnp.all(gen_high_temp >= 0)
        assert jnp.all(gen_low_temp >= 0)

    def test_generation_with_top_k(self, transformer_config, rngs: nnx.Rngs):
        """Test generation with top-k sampling."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        prompt = jnp.array([[1, 2]])

        generated = model.generate(prompt=prompt, max_length=8, top_k=10, rngs=rngs)

        assert generated.shape[1] <= 8
        assert jnp.all(generated >= 0)
        assert jnp.all(generated < transformer_config.vocab_size)

    def test_generation_with_top_p(self, transformer_config, rngs: nnx.Rngs):
        """Test generation with nucleus (top-p) sampling."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        prompt = jnp.array([[1, 2]])

        generated = model.generate(prompt=prompt, max_length=8, top_p=0.9, rngs=rngs)

        assert generated.shape[1] <= 8
        assert jnp.all(generated >= 0)
        assert jnp.all(generated < transformer_config.vocab_size)

    def test_generate_with_cache_basic(self, transformer_config, rngs: nnx.Rngs):
        """Test KV-cached generation preserves prompt and produces valid token ids."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        prompt = jnp.array([[1, 2, 3]], dtype=jnp.int32)

        generated = model.generate_with_cache(
            n_samples=1, prompt=prompt, max_length=8, top_k=1, rngs=rngs
        )

        assert generated.shape == (1, 8)
        assert jnp.array_equal(generated[:, :3], prompt)
        assert jnp.all(generated >= 0)
        assert jnp.all(generated < transformer_config.vocab_size)

    def test_attention_weight_extraction_is_not_supported(self, transformer_config, rngs: nnx.Rngs):
        """Attention-weight extraction should fail explicitly until it is implemented for real."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        inputs = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)

        with pytest.raises(NotImplementedError, match="Attention-weight extraction"):
            model.get_attention_weights(inputs, rngs=rngs)

    def test_compute_loss(self, transformer_config, rngs: nnx.Rngs):
        """Test loss computation."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        model.eval()

        batch_size = 2
        seq_len = 32
        inputs = jax.random.randint(
            jax.random.key(0), (batch_size, seq_len), 0, transformer_config.vocab_size
        )
        targets = jax.random.randint(
            jax.random.key(1), (batch_size, seq_len), 0, transformer_config.vocab_size
        )

        # Get logits from model
        outputs = model(inputs)
        logits = outputs["logits"]

        loss = model.compute_loss(logits, targets)

        # Loss should be a scalar
        assert loss.shape == ()
        assert jnp.isfinite(loss)
        assert loss >= 0  # Cross-entropy loss is non-negative

    def test_deterministic_mode(self, transformer_config, rngs: nnx.Rngs):
        """Test deterministic vs non-deterministic forward passes."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)

        inputs = jax.random.randint(jax.random.key(0), (1, 16), 0, transformer_config.vocab_size)

        # Deterministic mode (evaluation): repeated calls match the float64 reference
        # within the problem-conditioned forward-error bound (no picked atol).
        model.eval()
        output1_det = model(inputs)
        output2_det = model(inputs)
        ref64, cond = transformer_ref64_and_cond(model, inputs)

        assert_forward_error(
            output1_det["logits"],
            ref64,
            condition=cond,
            what="transformer deterministic eval pass 1 vs float64",
        )
        assert_forward_error(
            output2_det["logits"],
            ref64,
            condition=cond,
            what="transformer deterministic eval pass 2 vs float64",
        )

        # Non-deterministic mode (training) with dropout
        if transformer_config.dropout_rate > 0:
            model.train()
            output1_nondet = model(inputs, rngs=rngs)
            output2_nondet = model(inputs, rngs=rngs)

            # Outputs should be valid but may differ due to dropout
            assert jnp.isfinite(output1_nondet["logits"]).all()
            assert jnp.isfinite(output2_nondet["logits"]).all()

    def test_model_reproducibility(self, transformer_config, rngs: nnx.Rngs):
        """Same seed yields bitwise identical parameters and float64-bounded eval logits."""
        del rngs
        rngs1 = nnx.Rngs(
            params=jax.random.key(42), sample=jax.random.key(123), dropout=jax.random.key(456)
        )
        rngs2 = nnx.Rngs(
            params=jax.random.key(42), sample=jax.random.key(123), dropout=jax.random.key(456)
        )
        rngs_other = nnx.Rngs(
            params=jax.random.key(43), sample=jax.random.key(123), dropout=jax.random.key(456)
        )

        model1 = TransformerAutoregressiveModel(transformer_config, rngs=rngs1)
        model2 = TransformerAutoregressiveModel(transformer_config, rngs=rngs2)
        model_other = TransformerAutoregressiveModel(transformer_config, rngs=rngs_other)

        # Equal seeds initialize bitwise identical nnx.Param states; a different seed differs.
        params1 = jax.tree.leaves(nnx.state(model1, nnx.Param))
        params2 = jax.tree.leaves(nnx.state(model2, nnx.Param))
        params_other = jax.tree.leaves(nnx.state(model_other, nnx.Param))
        for leaf1, leaf2 in zip(params1, params2, strict=True):
            assert jnp.array_equal(leaf1, leaf2)
        assert any(
            not bool(jnp.array_equal(leaf1, leaf_other))
            for leaf1, leaf_other in zip(params1, params_other, strict=True)
        )

        inputs = jnp.array([[1, 2, 3, 4, 5]])
        model1.eval()
        output1 = model1(inputs)
        model2.eval()
        output2 = model2(inputs)

        ref64, cond = transformer_ref64_and_cond(model1, inputs)
        assert_forward_error(
            output1["logits"],
            ref64,
            condition=cond,
            what="transformer reproducibility model1 logits vs float64",
        )
        assert_forward_error(
            output2["logits"],
            ref64,
            condition=cond,
            what="transformer reproducibility model2 logits vs float64",
        )


class TestTransformerFactoryFunctions:
    """Test suite for transformer factory functions using TransformerConfig."""

    def test_create_transformer_language_model(self, rngs: nnx.Rngs):
        """Test transformer language model creation with TransformerConfig."""
        network = TransformerNetworkConfig(
            name="test_network",
            hidden_dims=(512,),
            activation="gelu",
            embed_dim=512,
            num_heads=8,
            mlp_ratio=4.0,
        )
        config = TransformerConfig(
            name="test_transformer",
            vocab_size=5000,
            sequence_length=512,
            num_layers=6,
            network=network,
            dropout_rate=0.1,
        )
        model = create_model(config, rngs=rngs)

        assert model is not None
        assert hasattr(model, "vocab_size")
        assert model.vocab_size == 5000

    def test_create_gpt_style_model_sizes(self, rngs: nnx.Rngs):
        """Test GPT-style model creation with different sizes using TransformerConfig."""
        sizes = ["small", "medium", "large", "xl"]
        expected_configs = {
            "small": {"embed_dim": 512, "num_layers": 6, "num_heads": 8},
            "medium": {"embed_dim": 768, "num_layers": 12, "num_heads": 12},
            "large": {"embed_dim": 1024, "num_layers": 24, "num_heads": 16},
            "xl": {"embed_dim": 1280, "num_layers": 36, "num_heads": 20},
        }

        for size in sizes:
            expected = expected_configs[size]
            network = TransformerNetworkConfig(
                name=f"gpt_{size}_network",
                hidden_dims=(expected["embed_dim"],),
                activation="gelu",
                embed_dim=expected["embed_dim"],
                num_heads=expected["num_heads"],
                mlp_ratio=4.0,  # d_ff = embed_dim * 4
            )
            config = TransformerConfig(
                name=f"gpt_{size}",
                vocab_size=50000,
                sequence_length=1024,
                num_layers=expected["num_layers"],
                network=network,
            )
            model = create_model(config, rngs=rngs)

            assert model is not None
            assert hasattr(model, "embed_dim")
            assert model.embed_dim == expected["embed_dim"]

    def test_create_transformer_for_text(self, rngs: nnx.Rngs):
        """Test transformer for text creation with TransformerConfig."""
        network = TransformerNetworkConfig(
            name="text_network",
            hidden_dims=(768,),
            activation="gelu",
            embed_dim=768,
            num_heads=12,
            mlp_ratio=4.0,  # d_ff = 768 * 4 = 3072
        )
        config = TransformerConfig(
            name="text_transformer",
            vocab_size=30000,
            sequence_length=1024,
            num_layers=12,
            network=network,
        )
        model = create_model(config, rngs=rngs)

        assert model is not None
        assert hasattr(model, "vocab_size")
        assert model.vocab_size == 30000

    def test_default_mlp_dim_calculation(self, rngs: nnx.Rngs):
        """Test that mlp_dim defaults to 4 * embed_dim (mlp_ratio=4.0)."""
        embed_dim = 384
        network = TransformerNetworkConfig(
            name="test_network",
            hidden_dims=(embed_dim,),
            activation="gelu",
            embed_dim=embed_dim,
            num_heads=6,  # 384 / 6 = 64 per head
            mlp_ratio=4.0,  # mlp_dim = embed_dim * 4
        )
        config = TransformerConfig(
            name="test_mlp_dim",
            vocab_size=1000,
            sequence_length=256,
            num_layers=4,
            network=network,
        )
        model = create_model(config, rngs=rngs)

        assert model is not None
        assert hasattr(model, "mlp_dim")
        assert model.mlp_dim == embed_dim * 4

    def test_custom_mlp_dim(self, rngs: nnx.Rngs):
        """Test custom mlp_dim override via mlp_ratio."""
        embed_dim = 384
        custom_mlp_dim = 1024
        # mlp_ratio = custom_mlp_dim / embed_dim
        mlp_ratio = custom_mlp_dim / embed_dim
        network = TransformerNetworkConfig(
            name="test_network",
            hidden_dims=(embed_dim,),
            activation="gelu",
            embed_dim=embed_dim,
            num_heads=6,
            mlp_ratio=mlp_ratio,  # Custom ratio for custom mlp_dim
        )
        config = TransformerConfig(
            name="test_custom_mlp",
            vocab_size=1000,
            sequence_length=256,
            num_layers=4,
            network=network,
        )
        model = create_model(config, rngs=rngs)

        assert model is not None
        assert hasattr(model, "mlp_dim")
        # mlp_dim = embed_dim * mlp_ratio = 384 * (1024/384) = 1024
        assert model.mlp_dim == custom_mlp_dim


class TestTransformerIntegration:
    """Integration tests for transformer models."""

    def test_transformer_training_step(self, transformer_config, rngs: nnx.Rngs):
        """Test a complete training step."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)

        # Create dummy batch
        batch_size = 4
        seq_len = 64
        inputs = jax.random.randint(
            jax.random.key(0), (batch_size, seq_len), 0, transformer_config.vocab_size
        )
        targets = jax.random.randint(
            jax.random.key(1), (batch_size, seq_len), 0, transformer_config.vocab_size
        )

        # Forward pass
        outputs = model(inputs, rngs=rngs)
        logits = outputs["logits"]
        loss = model.compute_loss(logits, targets)

        # Check shapes and validity
        assert logits.shape == (batch_size, seq_len, transformer_config.vocab_size)
        assert loss.shape == ()
        assert jnp.isfinite(loss)
        assert loss >= 0

    def test_transformer_inference_step(self, transformer_config, rngs: nnx.Rngs):
        """Test inference generation."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)

        # Short prompt
        prompt = jnp.array([[1, 2, 3]])

        # Generate text
        generated = model.generate(
            prompt=prompt, max_length=20, temperature=0.8, top_k=50, rngs=rngs
        )

        # Verify generation
        assert generated.shape[0] == 1  # Batch size
        assert generated.shape[1] <= 20  # Max length
        assert jnp.array_equal(generated[:, :3], prompt)  # Prompt preserved

        # All tokens should be valid
        assert jnp.all(generated >= 0)
        assert jnp.all(generated < transformer_config.vocab_size)

    def test_mixed_precision_compatibility(self, transformer_config, rngs: nnx.Rngs):
        """Test model works with different dtypes."""
        # Test with float32 (default)
        model_f32 = TransformerAutoregressiveModel(transformer_config, rngs=rngs)
        inputs = jax.random.randint(jax.random.key(0), (2, 16), 0, 100)

        model_f32.eval()
        outputs_f32 = model_f32(inputs)
        assert outputs_f32["logits"].dtype == jnp.float32
        assert jnp.isfinite(outputs_f32["logits"]).all()

    def test_gradient_computation(self, transformer_config, rngs: nnx.Rngs):
        """Test that gradients can be computed."""
        model = TransformerAutoregressiveModel(transformer_config, rngs=rngs)

        def loss_fn(model, rngs, inputs, targets):
            outputs = model(inputs, rngs=rngs)
            logits = outputs["logits"]
            return model.compute_loss(logits, targets)

        inputs = jax.random.randint(jax.random.key(0), (2, 16), 0, 100)
        targets = jax.random.randint(jax.random.key(1), (2, 16), 0, 100)

        # Compute gradients. The dropout keys are an argument, not a closure: nnx.value_and_grad
        # lifts its arguments into the trace, and a draw from a closed-over Rngs would mutate state
        # from outside it (flax raises TraceContextError). They are their own Rngs, not the one
        # the model was built with, which the model also holds: one Rngs at two paths of the
        # inputs is refused as inconsistent aliasing.
        call_rngs = nnx.Rngs(dropout=jax.random.key(7))
        loss, grads = nnx.value_and_grad(loss_fn)(model, call_rngs, inputs, targets)

        # Check loss and gradients are finite
        assert jnp.isfinite(loss)

        # Check gradients exist for parameters
        assert grads is not None


def _small_transformer(**options: Any) -> TransformerAutoregressiveModel:
    """A transformer over 7 tokens whose network takes ``options``."""
    network = TransformerNetworkConfig(
        **{
            "name": "network",
            "hidden_dims": (8,),
            "activation": "gelu",
            "embed_dim": 8,
            "num_heads": 2,
            **options,
        }
    )
    config = TransformerConfig(
        name="small", vocab_size=7, sequence_length=6, network=network, num_layers=2
    )
    return TransformerAutoregressiveModel(config, rngs=nnx.Rngs(0))


class TestNetworkConfigIsRead:
    """Each field of the network config changes the model."""

    TOKENS = jnp.array([[1, 2, 3, 4, 5, 6]])

    @pytest.mark.parametrize(
        "option",
        [
            {"activation": "relu"},
            {"layer_norm_eps": 0.1},
            {"positional_encoding": "learned"},
            {"positional_encoding": "rotary"},
            {"positional_encoding": "none"},
        ],
        ids=str,
    )
    def test_an_option_changes_the_prediction(self, option: dict[str, Any]) -> None:
        default, changed = _small_transformer(), _small_transformer(**option)

        assert jnp.any(default(self.TOKENS)["logits"] != changed(self.TOKENS)["logits"])

    def test_use_bias(self) -> None:
        """Only the layer normalizations keep a bias."""
        state = nnx.to_flat_state(nnx.state(_small_transformer(use_bias=False), nnx.Param))

        biased = {path[-2] for path, _ in state if path[-1] == "bias"}
        assert biased == {"layer_norm", "norm1", "norm2"}

    def test_attention_dropout_rate(self) -> None:
        """The attention drops while training, and not in inference."""
        model = _small_transformer(attention_dropout_rate=0.5)
        first, second = (model(self.TOKENS, rngs=nnx.Rngs(dropout=i))["logits"] for i in (0, 1))
        model.eval()

        assert jnp.any(first != second)
        assert jnp.array_equal(
            model(self.TOKENS)["logits"], model(self.TOKENS, rngs=nnx.Rngs(0))["logits"]
        )

    @pytest.mark.parametrize("encoding", ["sinusoidal", "learned", "rotary", "none"])
    def test_a_prediction_depends_on_the_tokens_before_it(self, encoding: str) -> None:
        model = _small_transformer(positional_encoding=encoding)
        changes = jnp.eye(6, dtype=jnp.int32)

        logits, reference = (model(x)["logits"] for x in (changes, jnp.zeros_like(changes)))

        changed = jnp.any(logits != reference, axis=-1)
        assert jnp.array_equal(changed, jnp.triu(jnp.ones((6, 6), jnp.bool_)))
