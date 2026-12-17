"""Autoregressive model trainer with teacher forcing and scheduled sampling.

Provides specialized training utilities for autoregressive generative models
including language models, image transformers, and sequence-to-sequence models.

Features:
- Teacher forcing with optional scheduled sampling
- Multiple sampling schedules (linear, exponential, inverse sigmoid)
- Label smoothing for cross-entropy loss
- Padding masks
- Temperature-controlled generation

References:
    - Teacher Forcing: Williams & Zipser, 1989
    - Scheduled Sampling: https://arxiv.org/abs/1506.03099
    - Label Smoothing: https://arxiv.org/abs/1512.00567
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.tokens import decode_tokens, sample_token
from artifex.generative_models.extensions.base import (
    add_extension_losses,
    Extension,
    extension_losses,
)
from artifex.generative_models.training.objective import objective_value_and_grad


@dataclass(frozen=True, slots=True)
class AutoregressiveTrainingConfig:
    """Configuration for autoregressive model training.

    Scheduled sampling follows Bengio et al. (2015, https://arxiv.org/abs/1506.03099): an input
    token is the ground truth with a probability that decays with the step ``i`` since the
    warmup, and the model's own token otherwise.

    Attributes:
        use_teacher_forcing: Whether the model sees ground-truth inputs. If False, every input
            token after the first is drawn from the model.
        scheduled_sampling: How the probability of a ground-truth token decays.
            - "none": It stays 1
            - "linear": Linearly, to the minimum after ``sampling_decay_steps``
            - "exponential": ``k ** i`` with ``k = sampling_decay_rate < 1``
            - "inverse_sigmoid": ``k / (k + exp(i / k))`` with ``k = sampling_decay_rate >= 1``
        sampling_warmup_steps: Steps before scheduled sampling starts.
        sampling_decay_steps: Steps of the linear decay.
        sampling_decay_rate: The ``k`` of the exponential and inverse sigmoid decays, which
            have no default.
        min_teacher_forcing_prob: Minimum teacher forcing probability of a schedule.
        label_smoothing: Label smoothing factor for cross-entropy (0 = none).
        pad_token_id: Token ID for padding (hidden from the model and excluded from the loss).
        ignore_index: Label to ignore in loss computation (default: -100).
    """

    use_teacher_forcing: bool = True
    scheduled_sampling: Literal["none", "linear", "exponential", "inverse_sigmoid"] = "none"
    sampling_warmup_steps: int = 0
    sampling_decay_steps: int = 10000
    sampling_decay_rate: float | None = None
    min_teacher_forcing_prob: float = 0.0
    label_smoothing: float = 0.0
    pad_token_id: int | None = None
    ignore_index: int = -100

    def __post_init__(self) -> None:
        """Check that the options describe one schedule.

        Raises:
            ValueError: If an option is unknown, missing or outside its range.
        """
        schedule = self.scheduled_sampling
        if schedule not in ("none", "linear", "exponential", "inverse_sigmoid"):
            raise ValueError(f"unknown scheduled_sampling {schedule!r}")
        if not self.use_teacher_forcing and schedule != "none":
            raise ValueError(
                "a schedule decays teacher forcing: scheduled_sampling needs use_teacher_forcing"
            )
        _require_decay_rate(schedule, self.sampling_decay_rate)
        if self.sampling_decay_steps < 1:
            raise ValueError(
                f"sampling_decay_steps must be positive, got {self.sampling_decay_steps}"
            )
        if not 0.0 <= self.min_teacher_forcing_prob <= 1.0:
            raise ValueError(
                f"min_teacher_forcing_prob must be in [0, 1], got {self.min_teacher_forcing_prob}"
            )


def _require_decay_rate(schedule: str, rate: float | None) -> None:
    """Refuse a decay rate the schedule cannot use, or the lack of one it needs."""
    if schedule == "exponential" and (rate is None or not 0.0 < rate < 1.0):
        raise ValueError(f"exponential needs sampling_decay_rate in (0, 1), got {rate}")
    if schedule == "inverse_sigmoid" and (rate is None or rate < 1.0):
        raise ValueError(f"inverse_sigmoid needs sampling_decay_rate >= 1, got {rate}")
    if schedule in ("none", "linear") and rate is not None:
        raise ValueError(f"{schedule!r} has no sampling_decay_rate")


def create_padding_mask(
    tokens: jax.Array,
    pad_token_id: int,
) -> jax.Array:
    """Create padding mask.

    Args:
        tokens: Token IDs of shape (batch, seq_length).
        pad_token_id: ID of padding token.

    Returns:
        Boolean mask of shape (batch, seq_length) where True indicates
        valid (non-padding) positions.
    """
    return tokens != pad_token_id


def _model_outputs(
    model: Callable[..., Any],
    tokens: jax.Array,
    pad_token_id: int | None,
    key: jax.Array | None = None,
) -> dict[str, Any]:
    """Run the model and check that it returns the family's output dictionary."""
    mask = None if pad_token_id is None else create_padding_mask(tokens, pad_token_id)
    outputs = model(tokens, mask=mask, rngs=None if key is None else nnx.Rngs(dropout=key))
    if not isinstance(outputs, dict):
        raise TypeError("the autoregressive trainer expects the model to return a dict output")
    return outputs


def _decode(
    call: Callable[..., Any],
    sequences: jax.Array,
    key: jax.Array,
    *,
    masked_token_id: int | None,
    **options: Any,
) -> jax.Array:
    """Fill the token buffer from the model's logits; ``options`` are those of decode_tokens."""
    return decode_tokens(
        lambda tokens: _model_outputs(call, tokens, masked_token_id)["logits"],
        sequences,
        key=key,
        **options,
    )


class AutoregressiveTrainer(nnx.Module):
    """Autoregressive model trainer with teacher forcing and scheduled sampling.

    This trainer provides a JIT-compatible interface for sequence-to-sequence
    training with support for:
    - Teacher forcing (using ground truth as input)
    - Scheduled sampling (gradually using model predictions)
    - Label smoothing for regularization

    The train_step method takes model and optimizer as explicit arguments,
    allowing it to be wrapped with nnx.jit for performance.

    The standard training objective is next-token prediction:
        L = -sum_t log P(x_{t+1} | x_{1:t})

    Example (non-JIT):
        ```python
        from artifex.generative_models.training.trainers import (
            AutoregressiveTrainer,
            AutoregressiveTrainingConfig,
        )

        config = AutoregressiveTrainingConfig(
            use_teacher_forcing=True,
            scheduled_sampling="linear",
            label_smoothing=0.1,
        )
        trainer = AutoregressiveTrainer(config)

        # Create model and optimizer separately
        model = TransformerLM(config, rngs=nnx.Rngs(0))
        optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)

        # Training loop
        for step, batch in enumerate(data):
            rng, step_rng = jax.random.split(rng)
            loss, metrics = trainer.train_step(
                model, optimizer, batch, step=step, key=step_rng
            )
        ```

    Example (JIT-compiled):
        ```python
        trainer = AutoregressiveTrainer(config)
        jit_step = nnx.jit(AutoregressiveTrainer.train_step)

        for step, batch in enumerate(data):
            rng, step_rng = jax.random.split(rng)
            loss, metrics = jit_step(
                trainer, model, optimizer, batch, step=step, key=step_rng
            )
        ```

    Note:
        The model is called as ``model(tokens, mask=mask, rngs=rngs)`` and returns a dict whose
        ``logits`` have shape (batch, seq_length, vocab_size), as the sequence models of
        this package do. ``mask`` is the boolean padding mask (batch, seq_length), or None
        without a ``pad_token_id``; the causal rule is the model's own. ``rngs`` holds the
        step's ``dropout`` key, or is None without a key.

    An extension with a loss adds its weighted term, reported under its name. One with
    trained parameters is assigned to the model too, before the optimizer is built.
    """

    def __init__(
        self,
        config: AutoregressiveTrainingConfig | None = None,
        *,
        extensions: Mapping[str, Extension] | None = None,
    ) -> None:
        """Initialize autoregressive trainer.

        Args:
            config: Training configuration.
            extensions: Extensions by name, whose losses are added to the cross-entropy.
        """
        self.config = config or AutoregressiveTrainingConfig()
        self.extensions = nnx.Dict(extensions or {})

    def get_teacher_forcing_prob(self, step: int | jax.Array) -> jax.Array:
        """Compute teacher forcing probability for scheduled sampling.

        Traceable in ``step``: the objective runs inside the generic Trainer's
        compiled step, where the step is a traced scalar.

        Args:
            step: Current training step.

        Returns:
            Probability of using teacher forcing (0 to 1), a float32 scalar.

        Raises:
            ValueError: If the schedule needs ``sampling_decay_rate`` and it is ``None``.
        """
        config = self.config
        if not config.use_teacher_forcing:
            return jnp.float32(0.0)
        if config.scheduled_sampling == "none":
            return jnp.float32(1.0)

        elapsed = jnp.asarray(step) - config.sampling_warmup_steps
        steps = jnp.maximum(elapsed, 0).astype(jnp.float32)
        minimum = config.min_teacher_forcing_prob
        if config.scheduled_sampling == "linear":
            probability = 1.0 - (1.0 - minimum) * steps / config.sampling_decay_steps
        else:
            rate = config.sampling_decay_rate
            if rate is None:
                raise ValueError(f"{config.scheduled_sampling} needs sampling_decay_rate")
            if config.scheduled_sampling == "exponential":
                probability = jnp.exp(steps * math.log(rate))
            else:
                # k / (k + exp(i / k)), written so that no exponential overflows.
                probability = jax.nn.sigmoid(math.log(rate) - steps / rate)
        return jnp.where(elapsed < 0, 1.0, jnp.maximum(probability, minimum)).astype(jnp.float32)

    def apply_label_smoothing(
        self,
        log_probs: jax.Array,
        targets: jax.Array,
    ) -> jax.Array:
        """Apply label smoothing to cross-entropy loss.

        Label smoothing redistributes some probability mass from the target
        class to all other classes, acting as a regularizer.

        Args:
            log_probs: Log probabilities, shape (batch, seq, vocab_size).
            targets: Target token IDs, shape (batch, seq).

        Returns:
            Smoothed cross-entropy loss per position, shape (batch, seq).
        """
        eps = self.config.label_smoothing

        if eps == 0:
            # Standard cross-entropy: -log P(target)
            return -jnp.take_along_axis(log_probs, targets[:, :, None], axis=-1).squeeze(-1)

        # Label smoothing: (1-eps)*target + eps/vocab_size for all classes
        # Loss = -(1-eps)*log P(target) - (eps/vocab)*sum(log P(k))
        target_log_prob = jnp.take_along_axis(log_probs, targets[:, :, None], axis=-1).squeeze(-1)
        mean_log_prob = jnp.mean(log_probs, axis=-1)

        return -(1.0 - eps) * target_log_prob - eps * mean_log_prob

    def compute_loss(
        self,
        model: nnx.Module,
        batch: dict[str, Any],
        step: int | jax.Array = 0,
        key: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute autoregressive training loss.

        Standard next-token prediction with optional scheduled sampling, plus the
        extensions' losses.

        Args:
            model: Autoregressive model.
            batch: Batch dict with "input_ids" and optionally "labels", where the label at
                ``t`` is the token that the model predicts after reading input ``t``.
            step: Current training step (for scheduled sampling and scheduled weights).
            key: PRNG key of the step, for dropout and for the tokens drawn from the model.

        Returns:
            Tuple of (loss, metrics_dict).

        Raises:
            KeyError: If the batch has no tokens.
            ValueError: If tokens have to be drawn from the model and there is no key.
        """
        # Extract inputs and targets
        input_ids = batch.get("input_ids", batch.get("tokens", batch.get("data")))
        if input_ids is None:
            msg = "Batch must contain 'input_ids', 'tokens', or 'data'"
            raise KeyError(msg)

        # Labels: either provided or shifted input_ids
        labels = batch.get("labels")
        if labels is None:
            # Standard autoregressive: predict next token
            # Input: x[:-1], Target: x[1:]
            labels = input_ids[:, 1:]
            input_ids = input_ids[:, :-1]

        tf_prob = self.get_teacher_forcing_prob(step)
        if self.config.use_teacher_forcing and self.config.scheduled_sampling == "none":
            outputs = _model_outputs(model, input_ids, self.config.pad_token_id, key)
        else:
            if key is None:
                raise ValueError("training on tokens drawn from the model needs a random key")
            draw_key, key = jax.random.split(key)
            input_ids = self._replace_inputs(model, input_ids, tf_prob, draw_key)
            outputs = _model_outputs(model, input_ids, self.config.pad_token_id, key)
        logits = outputs["logits"]

        # Compute loss
        log_probs = nnx.log_softmax(logits, axis=-1)

        # Create mask for valid positions (not padding, not ignore_index)
        valid_mask = labels != self.config.ignore_index
        if self.config.pad_token_id is not None:
            valid_mask = valid_mask & (labels != self.config.pad_token_id)

        # Cross-entropy with optional label smoothing. An ignored label need not be a token,
        # and reading the log-probability of one outside the vocabulary gives NaN.
        loss_per_position = self.apply_label_smoothing(log_probs, jnp.where(valid_mask, labels, 0))

        # Masked mean
        num_valid = jnp.sum(valid_mask)
        loss = jnp.sum(loss_per_position * valid_mask) / jnp.maximum(num_valid, 1.0)

        # Compute perplexity
        perplexity = jnp.exp(loss)

        # Accuracy
        predictions = jnp.argmax(logits, axis=-1)
        correct = (predictions == labels) & valid_mask
        accuracy = jnp.sum(correct) / jnp.maximum(num_valid, 1.0)

        metrics = {
            "loss": loss,
            "perplexity": perplexity,
            "accuracy": accuracy,
            "teacher_forcing_prob": tf_prob,
            "num_tokens": num_valid,
        }

        return add_extension_losses(
            loss, metrics, extension_losses(self.extensions, batch, outputs, step=step)
        )

    def _replace_inputs(
        self,
        model: nnx.Module,
        input_ids: jax.Array,
        tf_prob: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        """Replace input tokens by tokens that the model draws.

        One pass over the ground truth draws every token, instead of one pass per position
        (Duckworth et al. 2019, https://arxiv.org/abs/1906.04331). The token at ``t`` is drawn
        from the prediction at ``t - 1``, and the first one stays. No gradient passes through
        the draw, as in Bengio et al. (2015).

        Args:
            model: Autoregressive model.
            input_ids: Ground-truth input tokens (batch, seq).
            tf_prob: Probability that a token stays.
            key: PRNG key.

        Returns:
            The input tokens, of which padding is never replaced.
        """
        choice_key, token_key, dropout_key = jax.random.split(key, 3)
        outputs = _model_outputs(model, input_ids, self.config.pad_token_id, dropout_key)
        logits = jax.lax.stop_gradient(outputs["logits"])
        drawn = sample_token(logits[:, :-1], token_key).astype(input_ids.dtype)

        given = input_ids[:, 1:]
        stays = jax.random.uniform(choice_key, given.shape) < tf_prob
        if self.config.pad_token_id is not None:
            stays = stays | (given == self.config.pad_token_id)
        return input_ids.at[:, 1:].set(jnp.where(stays, given, drawn))

    def train_step(
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        batch: dict[str, Any],
        step: int | jax.Array = 0,
        key: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Execute a single training step.

        Compile it with the trainer as an argument:
            jit_step = nnx.jit(AutoregressiveTrainer.train_step)
            loss, metrics = jit_step(trainer, model, optimizer, batch, step=step, key=key)

        Args:
            model: Autoregressive model to train.
            optimizer: NNX optimizer for parameter updates.
            batch: Batch dictionary with token IDs.
            step: Current training step (for scheduled sampling).
            key: PRNG key of the step (see ``compute_loss``).

        Returns:
            Tuple of (loss, metrics_dict).
        """
        (loss, metrics), grads = objective_value_and_grad(
            model, AutoregressiveObjective(self), batch, key, step
        )
        optimizer.update(model, grads)

        return loss, metrics

    def create_loss_fn(self) -> AutoregressiveObjective:
        """Create the objective for the generic Trainer and the epoch loops.

        Returns:
            The objective, a module that is called as
            ``(model, batch, rng, step) -> (loss, metrics)`` and holds this trainer.
        """
        return AutoregressiveObjective(self)

    def generate(
        self,
        model: nnx.Module,
        prompt: jax.Array,
        max_length: int,
        key: jax.Array,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
    ) -> jax.Array:
        """Generate tokens autoregressively, with the model in inference mode.

        Args:
            model: Autoregressive model for generation.
            prompt: Initial token IDs, shape (batch, prompt_length).
            max_length: Maximum sequence length to generate.
            key: PRNG key for sampling.
            temperature: Sampling temperature (higher = more random).
            top_k: Keep only top-k tokens for sampling (None = all).
            top_p: Nucleus sampling threshold (None = all).
            eos_token_id: Token that ends a sequence, which is then padded with the
                ``pad_token_id`` of the configuration, or 0.

        Returns:
            Generated token IDs, shape (batch, total_length).
        """
        batch_size, prompt_length = prompt.shape
        tokens = jnp.zeros((batch_size, max_length), dtype=prompt.dtype)
        pad_token_id = self.config.pad_token_id
        return run_in_inference_mode(
            _decode,
            model,
            tokens.at[:, :prompt_length].set(prompt),
            key,
            masked_token_id=pad_token_id,
            start=prompt_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            pad_token_id=0 if pad_token_id is None else pad_token_id,
        )


class AutoregressiveObjective(nnx.Module):
    """The loss of an ``AutoregressiveTrainer`` as a step-aware objective."""

    def __init__(self, trainer: AutoregressiveTrainer) -> None:
        """Hold the trainer whose loss this is.

        Args:
            trainer: The trainer.
        """
        self.trainer = trainer

    def __call__(
        self,
        model: nnx.Module,
        batch: dict[str, Any],
        rng: jax.Array | None,
        step: int | jax.Array,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute the loss.

        Args:
            model: Autoregressive model.
            batch: Batch dict with "input_ids" and optionally "labels".
            rng: Random key of the step (see ``AutoregressiveTrainer.compute_loss``).
            step: Current training step.

        Returns:
            Tuple of (loss, metrics_dict).
        """
        return self.trainer.compute_loss(model, batch, step, rng)
