"""TDD tests for Autoregressive model trainer.

These tests define the expected behavior for autoregressive model training including:
- Teacher forcing training
- Scheduled sampling for reducing exposure bias
- Label smoothing for regularization
- Padding masks
- Text generation with various sampling strategies

References:
    - Teacher Forcing: Williams & Zipser, 1989
    - Scheduled Sampling: https://arxiv.org/abs/1506.03099
    - Label Smoothing: https://arxiv.org/abs/1512.00567
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import optax
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.models.autoregressive import TransformerAutoregressiveModel
from artifex.generative_models.training.trainers import (
    AutoregressiveTrainer,
    AutoregressiveTrainingConfig,
    create_padding_mask,
)


# =============================================================================
# Test Fixtures
# =============================================================================


class SimpleAutoregressiveModel(nnx.Module):
    """Simple autoregressive model for testing trainer functionality.

    A minimal transformer-like model that returns logits for next token prediction.
    """

    def __init__(self, vocab_size: int = 100, hidden_size: int = 32, *, rngs: nnx.Rngs):
        super().__init__()
        self.embed = nnx.Embed(num_embeddings=vocab_size, features=hidden_size, rngs=rngs)
        self.linear = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.output = nnx.Linear(hidden_size, vocab_size, rngs=rngs)
        self.vocab_size = vocab_size

    def __call__(
        self,
        input_ids: jax.Array,
        mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        """Forward pass returning logits.

        Args:
            input_ids: Token IDs, shape (batch, seq_length).
            mask: Optional padding mask (unused in simple model).
            rngs: Dropout keys (unused in simple model).

        Returns:
            A dict whose logits have shape (batch, seq_length, vocab_size).
        """
        del mask, rngs  # Unused in simple model
        x = self.embed(input_ids)
        x = nnx.relu(self.linear(x))
        return {"logits": self.output(x)}


@pytest.fixture
def simple_autoregressive_model() -> SimpleAutoregressiveModel:
    """Create a simple autoregressive model for testing."""
    return SimpleAutoregressiveModel(vocab_size=100, hidden_size=32, rngs=nnx.Rngs(0))


@pytest.fixture
def sample_batch() -> dict[str, jax.Array]:
    """Create a sample batch of token IDs for testing."""
    # Random token IDs in valid range
    return {"input_ids": jax.random.randint(jax.random.key(0), (4, 16), 0, 100)}


@pytest.fixture
def sample_key() -> jax.Array:
    """Create a sample PRNG key for testing."""
    return jax.random.key(42)


# =============================================================================
# AutoregressiveTrainingConfig Tests
# =============================================================================


class TestAutoregressiveTrainingConfig:
    """Tests for AutoregressiveTrainingConfig dataclass."""

    def test_config_exists(self) -> None:
        """AutoregressiveTrainingConfig should be importable."""
        assert AutoregressiveTrainingConfig is not None

    def test_config_default_values(self) -> None:
        """AutoregressiveTrainingConfig should have sensible defaults."""
        config = AutoregressiveTrainingConfig()
        assert config.use_teacher_forcing is True
        assert config.scheduled_sampling == "none"
        assert config.sampling_warmup_steps == 0
        assert config.sampling_decay_steps == 10000
        assert config.sampling_decay_rate is None
        assert config.min_teacher_forcing_prob == 0.0
        assert config.label_smoothing == 0.0
        assert config.pad_token_id is None
        assert config.ignore_index == -100

    def test_config_custom_values(self) -> None:
        """AutoregressiveTrainingConfig should accept custom values."""
        config = AutoregressiveTrainingConfig(
            use_teacher_forcing=True,
            scheduled_sampling="linear",
            sampling_warmup_steps=1000,
            sampling_decay_steps=5000,
            min_teacher_forcing_prob=0.1,
            label_smoothing=0.1,
            pad_token_id=0,
            ignore_index=-100,
        )
        assert config.scheduled_sampling == "linear"
        assert config.sampling_warmup_steps == 1000
        assert config.sampling_decay_steps == 5000
        assert config.min_teacher_forcing_prob == 0.1
        assert config.label_smoothing == 0.1
        assert config.pad_token_id == 0

    def test_config_all_sampling_schedules(self) -> None:
        """AutoregressiveTrainingConfig should support all sampling schedules."""
        rates = {"none": None, "linear": None, "exponential": 0.999, "inverse_sigmoid": 1000.0}
        for schedule, rate in rates.items():
            config = AutoregressiveTrainingConfig(
                scheduled_sampling=schedule, sampling_decay_rate=rate
            )
            assert config.scheduled_sampling == schedule

    @pytest.mark.parametrize(
        "options",
        [
            {"scheduled_sampling": "exponential"},
            {"scheduled_sampling": "exponential", "sampling_decay_rate": 1.0},
            {"scheduled_sampling": "inverse_sigmoid"},
            {"scheduled_sampling": "inverse_sigmoid", "sampling_decay_rate": 0.5},
        ],
    )
    def test_a_decay_rate_outside_its_schedule_is_refused(self, options: dict) -> None:
        """The exponential needs k < 1 and the inverse sigmoid k >= 1 (Bengio et al. 2015)."""
        with pytest.raises(ValueError, match="sampling_decay_rate"):
            AutoregressiveTrainingConfig(**options)

    def test_a_schedule_without_teacher_forcing_is_refused(self) -> None:
        """A schedule decays teacher forcing, so there has to be some."""
        with pytest.raises(ValueError, match="use_teacher_forcing"):
            AutoregressiveTrainingConfig(use_teacher_forcing=False, scheduled_sampling="linear")


# =============================================================================
# Padding Mask Tests
# =============================================================================


class TestPaddingMask:
    """Tests for the padding mask."""

    def test_create_padding_mask(self) -> None:
        """create_padding_mask should mask padding tokens."""
        tokens = jnp.array([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])  # 0 is padding
        mask = create_padding_mask(tokens, pad_token_id=0)

        expected = jnp.array(
            [
                [True, True, True, False, False],
                [True, True, False, False, False],
            ]
        )
        assert jnp.array_equal(mask, expected)


# =============================================================================
# Scheduled Sampling Tests
# =============================================================================


class TestScheduledSampling:
    """Tests for scheduled sampling schedules."""

    def test_no_sampling_returns_one(self) -> None:
        """No scheduled sampling should always return 1.0."""
        config = AutoregressiveTrainingConfig(scheduled_sampling="none")
        trainer = AutoregressiveTrainer(config)

        assert trainer.get_teacher_forcing_prob(0) == 1.0
        assert trainer.get_teacher_forcing_prob(10000) == 1.0
        assert trainer.get_teacher_forcing_prob(100000) == 1.0

    def test_linear_sampling_warmup(self) -> None:
        """Linear sampling should respect warmup period."""
        config = AutoregressiveTrainingConfig(
            scheduled_sampling="linear",
            sampling_warmup_steps=100,
            sampling_decay_steps=1000,
        )
        trainer = AutoregressiveTrainer(config)

        # During warmup, should return 1.0
        assert trainer.get_teacher_forcing_prob(0) == 1.0
        assert trainer.get_teacher_forcing_prob(50) == 1.0
        assert trainer.get_teacher_forcing_prob(99) == 1.0

    def test_linear_sampling_decay(self) -> None:
        """Linear sampling should decay linearly after warmup."""
        config = AutoregressiveTrainingConfig(
            scheduled_sampling="linear",
            sampling_warmup_steps=0,
            sampling_decay_steps=100,
            min_teacher_forcing_prob=0.0,
        )
        trainer = AutoregressiveTrainer(config)

        # Should decay linearly
        assert trainer.get_teacher_forcing_prob(0) == pytest.approx(1.0)
        assert trainer.get_teacher_forcing_prob(50) == pytest.approx(0.5)
        assert trainer.get_teacher_forcing_prob(100) == pytest.approx(0.0)

    @pytest.mark.parametrize("step", [0, 1, 500, 5000])
    def test_exponential_sampling_decay(self, step: int) -> None:
        """The probability is k ** i in the steps since the warmup."""
        config = AutoregressiveTrainingConfig(
            scheduled_sampling="exponential", sampling_warmup_steps=10, sampling_decay_rate=0.999
        )
        probability = AutoregressiveTrainer(config).get_teacher_forcing_prob(step + 10)

        # k ** i is exp(i log k): one rounding in each factor of the exponent, scaled by it.
        exponent = step * math.log(0.999)
        tolerance = (4 + 4 * abs(exponent)) * float(jnp.finfo(jnp.float32).eps)
        assert float(probability) == pytest.approx(math.exp(exponent), rel=tolerance)

    @pytest.mark.parametrize("step", [0, 1, 7000, 100000])
    def test_inverse_sigmoid_sampling(self, step: int) -> None:
        """The probability is k / (k + exp(i / k)), which starts at k / (k + 1)."""
        rate = 1000.0
        config = AutoregressiveTrainingConfig(
            scheduled_sampling="inverse_sigmoid", sampling_decay_rate=rate
        )
        probability = AutoregressiveTrainer(config).get_teacher_forcing_prob(step)

        # sigmoid(log k - i / k): the exponent's rounding errors scale with its terms.
        terms = math.log(rate) + step / rate
        tolerance = (4 + 4 * terms) * float(jnp.finfo(jnp.float32).eps)
        expected = rate / (rate + math.exp(step / rate))
        assert float(probability) == pytest.approx(expected, rel=tolerance)

    def test_min_teacher_forcing_prob_respected(self) -> None:
        """Minimum teacher forcing probability should be respected."""
        config = AutoregressiveTrainingConfig(
            scheduled_sampling="linear",
            sampling_warmup_steps=0,
            sampling_decay_steps=100,
            min_teacher_forcing_prob=0.2,
        )
        trainer = AutoregressiveTrainer(config)

        # Even after decay, should not go below min
        prob = trainer.get_teacher_forcing_prob(200)
        assert prob >= 0.2

    def test_without_teacher_forcing_the_probability_is_zero(self) -> None:
        """``use_teacher_forcing=False`` trains on the model's own tokens throughout."""
        trainer = AutoregressiveTrainer(AutoregressiveTrainingConfig(use_teacher_forcing=False))
        assert trainer.get_teacher_forcing_prob(0) == 0.0


class _Recorder(nnx.Module):
    """Predicts each token's successor and keeps the tokens of its last call."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.seen = nnx.Variable(jnp.zeros((1, 1), jnp.int32))

    def __call__(
        self,
        tokens: jax.Array,
        mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        """Logits of the successor."""
        del mask, rngs
        self.seen.set_value(tokens)
        successor = (tokens + 1) % self.vocab_size
        return {"logits": 10.0 * jax.nn.one_hot(successor, self.vocab_size)}


class TestSampledInputs:
    """What the model is fed when it does not see the ground truth."""

    def test_an_input_is_the_prediction_made_one_position_earlier(self) -> None:
        """The token at ``t`` comes from the logits at ``t - 1``; the first stays given."""
        trainer = AutoregressiveTrainer(AutoregressiveTrainingConfig(use_teacher_forcing=False))
        model = _Recorder(vocab_size=50)
        tokens = jnp.array([[5, 20, 11, 30, 2]])

        trainer.compute_loss(model, {"input_ids": tokens}, key=jax.random.key(0))

        # The inputs are the first four tokens; position t holds the successor of token t - 1.
        assert model.seen[...].tolist() == [[5, 6, 21, 12]]

    def test_the_model_receives_its_dropout_key(self) -> None:
        """A model of this package with dropout trains, and the step's key decides the units."""
        model = TransformerAutoregressiveModel(
            TransformerConfig(
                name="dropout",
                vocab_size=16,
                sequence_length=8,
                dropout_rate=0.5,
                network=TransformerNetworkConfig(
                    name="network",
                    hidden_dims=(8,),
                    activation="gelu",
                    embed_dim=8,
                    num_heads=2,
                    mlp_ratio=2.0,
                ),
                num_layers=1,
            ),
            rngs=nnx.Rngs(0),
        )
        trainer = AutoregressiveTrainer()
        batch = {"input_ids": jnp.arange(16).reshape(2, 8)}

        first, again, other = (
            trainer.compute_loss(model, batch, key=jax.random.key(seed))[0] for seed in (0, 0, 1)
        )

        assert first == again
        assert first != other

    def test_tokens_are_chosen_one_by_one(self) -> None:
        """Part way through the schedule a sequence mixes both sources."""
        config = AutoregressiveTrainingConfig(scheduled_sampling="linear", sampling_decay_steps=100)
        model = _Recorder(vocab_size=50)
        tokens = jnp.full((1, 65), 5)
        AutoregressiveTrainer(config).compute_loss(
            model, {"input_ids": tokens}, step=50, key=jax.random.key(0)
        )
        assert set(model.seen[...][0].tolist()) == {5, 6}

    @pytest.mark.parametrize(
        "options", [{"use_teacher_forcing": False}, {"scheduled_sampling": "linear"}]
    )
    def test_sampling_without_a_key_is_refused(
        self, options: dict, simple_autoregressive_model: SimpleAutoregressiveModel
    ) -> None:
        """Training falls back to nothing silently."""
        trainer = AutoregressiveTrainer(AutoregressiveTrainingConfig(**options))
        with pytest.raises(ValueError, match="key"):
            trainer.compute_loss(
                simple_autoregressive_model, {"input_ids": jnp.ones((1, 4), jnp.int32)}
            )


# =============================================================================
# Loss Computation Tests
# =============================================================================


class TestAutoregressiveLossComputation:
    """Tests for autoregressive loss computation."""

    def test_compute_loss_shape(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_batch: dict,
    ) -> None:
        """compute_loss should return scalar loss."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        loss, _ = trainer.compute_loss(simple_autoregressive_model, sample_batch, step=0)

        assert loss.shape == ()
        assert isinstance(loss, jax.Array)

    def test_compute_loss_metrics(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_batch: dict,
    ) -> None:
        """compute_loss should return expected metrics."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        _, metrics = trainer.compute_loss(simple_autoregressive_model, sample_batch, step=0)

        assert "loss" in metrics
        assert "perplexity" in metrics
        assert "accuracy" in metrics
        assert "teacher_forcing_prob" in metrics
        assert "num_tokens" in metrics

    def test_perplexity_is_exp_loss(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_batch: dict,
    ) -> None:
        """Perplexity should be exp(loss)."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        loss, metrics = trainer.compute_loss(simple_autoregressive_model, sample_batch, step=0)

        expected_ppl = jnp.exp(loss)
        assert metrics["perplexity"] == pytest.approx(float(expected_ppl), rel=1e-5)

    def test_label_smoothing_reduces_loss_variance(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_batch: dict,
    ) -> None:
        """Label smoothing should produce different loss than without."""
        # Without smoothing
        config_no_smooth = AutoregressiveTrainingConfig(label_smoothing=0.0)
        trainer_no_smooth = AutoregressiveTrainer(config_no_smooth)

        # With smoothing
        config_smooth = AutoregressiveTrainingConfig(label_smoothing=0.1)
        trainer_smooth = AutoregressiveTrainer(config_smooth)

        loss_no_smooth, _ = trainer_no_smooth.compute_loss(
            simple_autoregressive_model, sample_batch, step=0
        )
        loss_smooth, _ = trainer_smooth.compute_loss(
            simple_autoregressive_model, sample_batch, step=0
        )

        # Losses should be different
        assert not jnp.allclose(loss_no_smooth, loss_smooth)


# =============================================================================
# Training Step Tests
# =============================================================================


class TestAutoregressiveTrainStep:
    """Tests for autoregressive model training step."""

    def test_train_step_updates_model(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_batch: dict,
    ) -> None:
        """train_step should update model parameters."""
        config = AutoregressiveTrainingConfig()
        optimizer = nnx.Optimizer(simple_autoregressive_model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = AutoregressiveTrainer(config)

        # Get initial params
        initial_params = nnx.state(simple_autoregressive_model, nnx.Param)
        initial_kernel = initial_params["linear"]["kernel"][...].copy()

        # Run train step
        trainer.train_step(simple_autoregressive_model, optimizer, sample_batch, step=0)

        # Get updated params
        updated_params = nnx.state(simple_autoregressive_model, nnx.Param)
        updated_kernel = updated_params["linear"]["kernel"][...]

        # Params should have changed
        assert not jnp.allclose(initial_kernel, updated_kernel)

    def test_train_step_returns_metrics(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_batch: dict,
    ) -> None:
        """train_step should return loss and metrics."""
        config = AutoregressiveTrainingConfig()
        optimizer = nnx.Optimizer(simple_autoregressive_model, optax.adam(1e-3), wrt=nnx.Param)
        trainer = AutoregressiveTrainer(config)

        loss, metrics = trainer.train_step(
            simple_autoregressive_model, optimizer, sample_batch, step=0
        )

        assert isinstance(loss, jax.Array)
        assert "perplexity" in metrics
        assert "accuracy" in metrics


# =============================================================================
# Generation Tests
# =============================================================================


class TestAutoregressiveGeneration:
    """Tests for text generation from autoregressive models."""

    def test_generate_shape(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_key: jax.Array,
    ) -> None:
        """generate should return correct shape."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        prompt = jnp.array([[1, 2, 3], [4, 5, 6]])  # batch=2, prompt_len=3
        generated = trainer.generate(
            simple_autoregressive_model,
            prompt=prompt,
            max_length=10,
            key=sample_key,
        )

        assert generated.shape == (2, 10)

    def test_generate_preserves_prompt(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_key: jax.Array,
    ) -> None:
        """generate should preserve the prompt at the beginning."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        prompt = jnp.array([[1, 2, 3]])
        generated = trainer.generate(
            simple_autoregressive_model,
            prompt=prompt,
            max_length=8,
            key=sample_key,
        )

        # First 3 tokens should be the prompt
        assert jnp.array_equal(generated[0, :3], prompt[0])

    def test_generate_compiles_once_for_models_of_one_structure(self, monkeypatch) -> None:
        """Training changes the weights between two generations, not the program."""
        traces = []
        forward = SimpleAutoregressiveModel.__call__

        def counted(
            self: SimpleAutoregressiveModel, *args: jax.Array, **kwargs: jax.Array | None
        ) -> dict[str, jax.Array]:
            traces.append(1)
            return forward(self, *args, **kwargs)

        monkeypatch.setattr(SimpleAutoregressiveModel, "__call__", counted)
        trainer, prompt = AutoregressiveTrainer(), jnp.array([[1, 2, 3]])
        first, second = (
            SimpleAutoregressiveModel(vocab_size=11, hidden_size=7, rngs=nnx.Rngs(seed))
            for seed in range(2)
        )
        trainer.generate(first, prompt, max_length=9, key=jax.random.key(0))
        traces_of_the_program = len(traces)
        trainer.generate(second, prompt, max_length=9, key=jax.random.key(0))
        assert len(traces) == traces_of_the_program

    def test_generate_with_temperature(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_key: jax.Array,
    ) -> None:
        """generate should accept temperature parameter."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        prompt = jnp.array([[1, 2, 3]])

        # Different temperatures should produce results without error
        gen_low = trainer.generate(
            simple_autoregressive_model,
            prompt=prompt,
            max_length=8,
            key=sample_key,
            temperature=0.5,
        )
        gen_high = trainer.generate(
            simple_autoregressive_model,
            prompt=prompt,
            max_length=8,
            key=sample_key,
            temperature=2.0,
        )

        assert gen_low.shape == (1, 8)
        assert gen_high.shape == (1, 8)

    def test_generate_with_top_k(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_key: jax.Array,
    ) -> None:
        """generate should support top-k sampling."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        prompt = jnp.array([[1, 2, 3]])
        generated = trainer.generate(
            simple_autoregressive_model,
            prompt=prompt,
            max_length=8,
            key=sample_key,
            top_k=10,
        )

        assert generated.shape == (1, 8)

    def test_generate_with_top_p(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
        sample_key: jax.Array,
    ) -> None:
        """generate should support nucleus (top-p) sampling."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        prompt = jnp.array([[1, 2, 3]])
        generated = trainer.generate(
            simple_autoregressive_model,
            prompt=prompt,
            max_length=8,
            key=sample_key,
            top_p=0.9,
        )

        assert generated.shape == (1, 8)


# =============================================================================
# DRY Integration Tests
# =============================================================================


class TestAutoregressiveLossFunctionIntegration:
    """Tests for using Autoregressive loss with base Trainer."""

    def test_create_loss_fn_for_base_trainer(
        self,
        simple_autoregressive_model: SimpleAutoregressiveModel,
    ) -> None:
        """AutoregressiveTrainer should provide loss_fn compatible with base Trainer."""
        config = AutoregressiveTrainingConfig()
        trainer = AutoregressiveTrainer(config)

        # Should be able to create a loss function for the base Trainer
        loss_fn = trainer.create_loss_fn()

        # Loss function should have correct signature: (model, batch, rng, step)
        batch = {"input_ids": jax.random.randint(jax.random.key(0), (4, 16), 0, 100)}
        rng = jax.random.key(42)
        loss, metrics = loss_fn(simple_autoregressive_model, batch, rng, jnp.array(100))

        assert isinstance(loss, jax.Array)
        assert "perplexity" in metrics


# =============================================================================
# Module Exports Tests
# =============================================================================


class TestAutoregressiveTrainerExports:
    """Tests for Autoregressive trainer exports."""

    def test_exports_from_trainers_init(self) -> None:
        """Autoregressive trainer classes should be exported from trainers __init__."""
        assert AutoregressiveTrainer is not None
        assert AutoregressiveTrainingConfig is not None
        assert create_padding_mask is not None
