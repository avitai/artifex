"""Word-level tokenizer for text modalities, with padding, special tokens and masking.

The vocabulary holds the special tokens followed by placeholder words ``token_<id>``. It maps
text to integer arrays and back on the host; ``create_attention_mask``, ``apply_masking`` and
``create_position_ids`` are array functions that also run under ``jax.jit``.
"""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np


DEFAULT_SPECIAL_TOKENS: Mapping[str, str] = {
    "pad": "<PAD>",
    "unk": "<UNK>",
    "bos": "<BOS>",
    "eos": "<EOS>",
    "mask": "<MASK>",
}


class TextTokenizer:
    """Word-level tokenizer over a fixed vocabulary."""

    def __init__(
        self,
        *,
        vocab_size: int = 50000,
        max_length: int = 512,
        special_tokens: Mapping[str, str] | None = None,
    ) -> None:
        """Build the vocabulary.

        Args:
            vocab_size: Number of entries, special tokens included.
            max_length: Length every tokenized sequence is padded or truncated to.
            special_tokens: Spellings that replace the defaults, by role (``pad``, ``unk``,
                ``bos``, ``eos``, ``mask``).

        Raises:
            ValueError: If the vocabulary cannot hold the special tokens.
        """
        self.special_tokens = {**DEFAULT_SPECIAL_TOKENS, **(special_tokens or {})}
        if vocab_size < len(self.special_tokens):
            raise ValueError(
                f"vocab_size must be at least {len(self.special_tokens)}, the number of special"
                f" tokens, got {vocab_size}"
            )
        self.vocab_size = vocab_size
        self.max_length = max_length

        words = list(self.special_tokens.values())
        words.extend(f"token_{i}" for i in range(len(words), vocab_size))
        self.id_to_token = dict(enumerate(words))
        self.token_to_id = {token: i for i, token in self.id_to_token.items()}

    def _special_id(self, role: str) -> int:
        """Return the id of the special token with this role."""
        return self.token_to_id[self.special_tokens[role]]

    def _pad_to(self, ids: list[int], length: int) -> jax.Array:
        """Return ``ids`` as an array, padded on the right to ``length``."""
        return jnp.array(ids + [self._special_id("pad")] * (length - len(ids)), dtype=jnp.int32)

    def tokenize(self, text: str) -> jax.Array:
        """Tokenize text into ids of shape ``(max_length,)``.

        Args:
            text: Input text, lower-cased and split on whitespace.

        Returns:
            Token ids, truncated or padded to ``max_length``.
        """
        unknown = self._special_id("unk")
        ids = [self.token_to_id.get(word, unknown) for word in text.lower().split()]
        return self._pad_to(ids[: self.max_length], self.max_length)

    def detokenize(self, tokens: jax.Array) -> str:
        """Convert ids back to text, stopping at the padding and skipping special tokens.

        Args:
            tokens: Token ids of one sequence.

        Returns:
            The reconstructed text.
        """
        special = set(self.special_tokens.values())
        words = []
        for token_id in np.asarray(tokens).tolist():
            if token_id == self._special_id("pad"):
                break
            token = self.id_to_token.get(token_id)
            if token is not None and token not in special:
                words.append(token)
        return " ".join(words)

    def encode_batch(self, texts: list[str]) -> jax.Array:
        """Tokenize several texts into an array of shape ``(len(texts), max_length)``."""
        return jnp.stack([self.tokenize(text) for text in texts])

    def decode_batch(self, token_batch: jax.Array) -> list[str]:
        """Convert a batch of id sequences back to texts."""
        return [self.detokenize(tokens) for tokens in token_batch]

    def add_special_tokens(
        self, tokens: jax.Array, add_bos: bool = True, add_eos: bool = True
    ) -> jax.Array:
        """Put BOS before and EOS after the text of one sequence.

        EOS goes before any padding at the end of ``tokens``. When the result would exceed
        ``max_length``, the text is shortened and both markers stay.

        Args:
            tokens: Token ids of one sequence.
            add_bos: Whether to add the beginning-of-sequence token.
            add_eos: Whether to add the end-of-sequence token.

        Returns:
            The sequence with its markers, one longer per marker up to ``max_length``.
        """
        ids = np.asarray(tokens)
        text_positions = np.flatnonzero(ids != self._special_id("pad"))
        text = ids[: text_positions[-1] + 1].tolist() if text_positions.size else []

        markers = int(add_bos) + int(add_eos)
        length = min(len(ids) + markers, self.max_length)
        text = text[: length - markers]
        if add_bos:
            text = [self._special_id("bos"), *text]
        if add_eos:
            text = [*text, self._special_id("eos")]
        return self._pad_to(text, length)

    def truncate_sequences(
        self,
        tokens_a: jax.Array,
        tokens_b: jax.Array | None = None,
        max_total_length: int | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Shorten one sequence or a pair to a total length, taking from the longer one first.

        The result equals removing one token at a time from the end of whichever sequence is
        longer (from ``tokens_b`` when they are equal).

        Args:
            tokens_a: First token sequence.
            tokens_b: Optional second token sequence.
            max_total_length: Largest combined length; ``max_length`` when omitted.

        Returns:
            The shortened sequences.
        """
        limit = self.max_length if max_total_length is None else max_total_length
        if tokens_b is None:
            return tokens_a[:limit], None

        keep_a = min(len(tokens_a), max(limit - len(tokens_b), (limit + 1) // 2))
        return tokens_a[:keep_a], tokens_b[: limit - keep_a]

    def compute_token_frequencies(self, token_sequences: jax.Array) -> dict[int, int]:
        """Count how often each id occurs in an array of token ids."""
        ids, counts = np.unique(np.asarray(token_sequences), return_counts=True)
        return dict(zip(ids.tolist(), counts.tolist(), strict=True))

    def get_vocabulary_info(self) -> dict[str, int | dict[str, str] | dict[str, int]]:
        """Return the vocabulary size, the sequence length and the special tokens with their ids."""
        return {
            "vocab_size": self.vocab_size,
            "max_length": self.max_length,
            "special_tokens": self.special_tokens,
            "special_token_ids": {
                token: self.token_to_id[token] for token in self.special_tokens.values()
            },
        }

    def create_attention_mask(self, tokens: jax.Array) -> jax.Array:
        """Return 1.0 where ``tokens`` holds text and 0.0 where it holds padding."""
        return (tokens != self._special_id("pad")).astype(jnp.float32)

    def create_position_ids(self, tokens: jax.Array) -> jax.Array:
        """Return the position of each token along the last axis."""
        return jnp.broadcast_to(jnp.arange(tokens.shape[-1]), tokens.shape)

    def apply_masking(
        self, tokens: jax.Array, mask_probability: float = 0.15, *, key: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Replace random text tokens by the mask token, for masked language modelling.

        Args:
            tokens: Token ids of any shape.
            mask_probability: Probability of masking each token that is not a special token.
            key: Random key for the choice of positions.

        Returns:
            The masked tokens, and an integer array that is 1 at the masked positions.
        """
        special_ids = jnp.array([self.token_to_id[t] for t in self.special_tokens.values()])
        is_text = ~jnp.isin(tokens, special_ids)
        is_masked = is_text & jax.random.bernoulli(key, mask_probability, tokens.shape)
        return jnp.where(is_masked, self._special_id("mask"), tokens), is_masked.astype(jnp.int32)
