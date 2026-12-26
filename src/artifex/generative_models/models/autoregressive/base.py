"""Base class for autoregressive generative models."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import require_key

from artifex.generative_models.core.base import GenerativeModel
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.tokens import decode_tokens


def _decode(
    model: nnx.Module,
    sequences: jax.Array,
    key: jax.Array,
    forward_arguments: dict[str, Any],
    **options: Any,
) -> jax.Array:
    """Fill the token buffer from the model's logits; ``options`` are those of decode_tokens."""
    return decode_tokens(
        lambda tokens: jnp.asarray(model(tokens, **forward_arguments)["logits"]),
        sequences,
        key=key,
        **options,
    )


class AutoregressiveModel(GenerativeModel):
    """Base class for autoregressive generative models.

    Autoregressive models decompose the joint distribution using the chain rule:
    p(x1, x2, ..., xn) = ∏ p(xi | x1, ..., xi-1)

    This enables sequential generation while maintaining tractable likelihood computation.

    The logits at position ``t`` are the prediction of token ``t + 1``, so a sequence begins
    with a token that is given: the first token of a prompt, or ``START_TOKEN``.
    """

    START_TOKEN = 0

    def __init__(
        self,
        vocab_size: int,
        sequence_length: int,
        *,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ) -> None:
        """Initialize autoregressive model.

        Args:
            vocab_size: Size of the vocabulary/output space
            sequence_length: Maximum sequence length
            rngs: Random number generators

            precision: Numerical precision for computations
        """
        super().__init__(
            rngs=rngs,
            precision=precision,
        )

        self.vocab_size = vocab_size
        self.sequence_length = sequence_length

    def __call__(
        self, x: jax.Array, *, rngs: nnx.Rngs | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Forward pass through the autoregressive model.

        Note: Use model.train() for training mode and model.eval() for evaluation mode.

        Args:
            x: Input sequence [batch_size, sequence_length] or [..., sequence_length]
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            dictionary containing model outputs including 'logits'
        """
        raise NotImplementedError("Subclasses must implement __call__ method")

    def generate(
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs,
        max_length: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate samples autoregressively, each beginning with ``START_TOKEN``.

        Args:
            n_samples: Number of samples to generate
            rngs: Call-time random number generators
            max_length: Maximum generation length (uses sequence_length if None)
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling (only consider k most likely tokens)
            top_p: Top-p (nucleus) sampling (cumulative probability threshold)
            **kwargs: Additional keyword arguments

        Returns:
            Generated sequences [n_samples, max_length]
        """
        if max_length is None:
            max_length = self.sequence_length

        sequences = jnp.full((n_samples, max_length), self.START_TOKEN, dtype=jnp.int32)
        return self._continue(
            sequences,
            1,
            rngs=rngs,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            **kwargs,
        )

    def _prepare_sequences(
        self,
        n_samples: int,
        prompt: jax.Array | None,
        max_length: int | None,
    ) -> tuple[jax.Array, int]:
        """Build a ``[n_samples, length]`` generation buffer and its prompt length."""
        length = self.sequence_length if max_length is None else max_length
        if prompt is not None:
            if prompt.ndim == 1:
                prompt = prompt[None, :]
            prompt_len = prompt.shape[1]
            batch_size = prompt.shape[0]
            if n_samples > batch_size:
                repeats = n_samples // batch_size
                extra = n_samples % batch_size
                prompt = (
                    jnp.concatenate([jnp.tile(prompt, (repeats, 1)), prompt[:extra]], axis=0)
                    if extra > 0
                    else jnp.tile(prompt, (repeats, 1))
                )
            elif n_samples < batch_size:
                prompt = prompt[:n_samples]
        else:
            prompt = jnp.full((n_samples, 1), self.START_TOKEN, dtype=jnp.int32)
            prompt_len = 1

        sequences = jnp.zeros((n_samples, length), dtype=jnp.int32)
        sequences = sequences.at[:, :prompt_len].set(prompt.astype(jnp.int32))
        return sequences, prompt_len

    def _continue(  # noqa: PLR0913  # the options of sample_token, by the same names
        self,
        sequences: jax.Array,
        start: int,
        *,
        rngs: nnx.Rngs,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Fill the positions from ``start`` on, each from the prediction at the one before.

        The model runs in inference mode. ``start`` below 1 raises ``ValueError``, since no token
        is given to predict the first one from.

        Args:
            sequences: Token buffer [batch_size, length] whose first ``start`` tokens are given.
            start: The first position to fill, at least 1.
            rngs: Random number generators.
            temperature: Sampling temperature.
            top_k: Number of most likely tokens to keep.
            top_p: Probability the kept tokens reach.
            **kwargs: Additional keyword arguments of the forward pass.

        Returns:
            The filled sequences [batch_size, length].
        """
        return run_in_inference_mode(
            _decode,
            self,
            sequences,
            self._get_rng_key(rngs, self.rng_collection),
            kwargs,
            start=start,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def compute_loss(
        self, logits: jax.Array, targets: jax.Array, mask: jax.Array | None = None
    ) -> jax.Array:
        """Compute autoregressive loss (negative log likelihood).

        Args:
            logits: Model predictions [batch_size, sequence_length, vocab_size]
            targets: Target tokens [batch_size, sequence_length]
            mask: Optional mask [batch_size, sequence_length]

        Returns:
            Loss value
        """
        # Shift targets for autoregressive prediction
        # Predict token i given tokens 0..i-1
        shifted_targets = targets[:, 1:]  # Remove first token
        shifted_logits = logits[:, :-1, :]  # Remove last prediction

        # Compute cross-entropy loss
        loss = jnp.sum(
            -jax.nn.log_softmax(shifted_logits) * jax.nn.one_hot(shifted_targets, self.vocab_size),
            axis=-1,
        )  # [batch_size, sequence_length-1]

        # Apply mask if provided
        if mask is not None:
            shifted_mask = mask[:, 1:]  # Remove first mask position
            loss = loss * shifted_mask
            # Normalize by valid positions
            loss = jnp.sum(loss) / (jnp.sum(shifted_mask) + 1e-8)
        else:
            loss = jnp.mean(loss)

        return loss

    def loss_fn(
        self,
        batch: Any,
        model_outputs: dict[str, Any],
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute loss for autoregressive model.

        Args:
            batch: Token sequences, or a dict with them under ``inputs``, ``x``, ``sequences``
                or ``targets`` and an optional ``mask``
            model_outputs: Model outputs from forward pass
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Dictionary containing canonical loss terms.
        """
        x = self._extract_data_from_batch(batch, ("inputs", "x", "sequences", "targets"))
        mask = batch.get("mask") if isinstance(batch, dict) else None

        # Extract logits from model outputs
        logits = jnp.asarray(model_outputs["logits"])

        # Compute autoregressive loss
        loss = self.compute_loss(logits, x, mask)

        # Compute accuracy for the shifted prediction task
        shifted_targets = x[:, 1:]
        shifted_logits = logits[:, :-1, :]
        predictions = jnp.argmax(shifted_logits, axis=-1)

        if mask is not None:
            shifted_mask = mask[:, 1:]
            correct = (predictions == shifted_targets) * shifted_mask
            accuracy = jnp.sum(correct) / (jnp.sum(shifted_mask) + 1e-8)
        else:
            correct = predictions == shifted_targets
            accuracy = jnp.mean(correct)

        # Compute perplexity
        perplexity = jnp.exp(loss)

        return {
            "total_loss": loss,
            "nll_loss": loss,
            "accuracy": accuracy,
            "perplexity": perplexity,
        }

    def log_prob(self, x: jax.Array, *, rngs: nnx.Rngs | None = None, **kwargs: Any) -> jax.Array:
        """Compute the log probability of sequences given their first token.

        Args:
            x: Input sequences [batch_size, sequence_length]
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Log probabilities [batch_size]
        """
        # Get model outputs
        outputs = self(x, rngs=rngs, **kwargs)
        logits = jnp.asarray(outputs["logits"])

        # Compute log probabilities
        log_probs = jax.nn.log_softmax(logits, axis=-1)

        # Extract probabilities for actual tokens (shifted for autoregressive)
        shifted_targets = x[:, 1:]  # Remove first token
        shifted_log_probs = log_probs[:, :-1, :]  # Remove last prediction

        # Gather log probabilities for actual tokens
        token_log_probs = jnp.take_along_axis(
            shifted_log_probs, jnp.expand_dims(shifted_targets, -1), axis=-1
        ).squeeze(-1)  # [batch_size, sequence_length-1]

        # Sum over sequence length to get total log probability
        sequence_log_probs = jnp.sum(token_log_probs, axis=-1)

        return sequence_log_probs

    def sample_with_conditioning(
        self,
        conditioning: jax.Array,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate samples conditioned on a prefix.

        Args:
            conditioning: Conditioning prefix [batch_size, prefix_length]
            n_samples: Number of samples per conditioning
            rngs: Call-time random number generators
            temperature: Sampling temperature
            **kwargs: Additional keyword arguments

        Returns:
            Generated sequences [batch_size * n_samples, total_length]
        """
        batch_size, prefix_length = conditioning.shape
        remaining_length = self.sequence_length - prefix_length

        if remaining_length <= 0:
            # If conditioning is already full length, just repeat it
            return jnp.tile(conditioning, (n_samples, 1))

        # Expand conditioning for multiple samples
        expanded_conditioning = jnp.tile(conditioning, (n_samples, 1))

        # Initialize full sequences with conditioning - ensure integer dtype
        sequences = jnp.zeros((batch_size * n_samples, self.sequence_length), dtype=jnp.int32)
        sequences = sequences.at[:, :prefix_length].set(expanded_conditioning.astype(jnp.int32))

        return self._continue(
            sequences, prefix_length, rngs=rngs, temperature=temperature, **kwargs
        )

    def _get_rng_key(self, rngs: nnx.Rngs | jax.Array | None, key_name: str) -> jax.Array:
        """Take a key from the caller's ``rngs``: the named stream, else the sampling streams.

        Args:
            rngs: The key's owner, an ``nnx.Rngs`` or a key; ``None`` is refused, nothing is
                drawn from a default seed.
            key_name: Name of the stream to draw from first.

        Returns:
            JAX random key

        Raises:
            TypeError: If ``rngs`` is ``None`` or neither an ``nnx.Rngs`` nor a valid JAX PRNG key.
            ValueError: If ``rngs`` is an ``nnx.Rngs`` lacking the expected streams.
        """
        if rngs is None:
            msg = "autoregressive generation requires an explicit rngs or PRNG key, got None"
            raise TypeError(msg)
        if isinstance(rngs, nnx.Rngs):
            streams = tuple(dict.fromkeys((key_name, "sample", "params", "default")))
            for stream in streams:
                if stream in rngs:
                    return rngs[stream]()
            msg = f"autoregressive generation requires one of {streams} in rngs"
            raise ValueError(msg)
        return require_key(rngs, name="rngs")
