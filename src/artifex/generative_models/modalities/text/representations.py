"""Text representation processing for the text modality.

This module provides utilities for text representation processing,
including tokenization, position encoding, and sequence processing.
"""

from typing import TypeAlias

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import DROPOUT_STREAM, SAMPLE_STREAM, stream_key

from artifex.generative_models.core.configuration import ModalityConfig
from artifex.generative_models.modalities.text.base import resolve_text_params


class TextProcessor(nnx.Module):
    """Base text processor for sequence handling."""

    def __init__(
        self,
        config: ModalityConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize text processor.

        Args:
            config: Text modality configuration (ModalityConfig)
            rngs: Random number generators
        """
        super().__init__()
        del rngs
        self.config = config

        # Extract text-specific parameters from config metadata
        text_params = resolve_text_params(self.config)
        self.vocab_size = text_params["vocab_size"]
        self.max_length = text_params["max_length"]
        self.pad_token_id = text_params["pad_token_id"]
        self.unk_token_id = text_params["unk_token_id"]
        self.bos_token_id = text_params["bos_token_id"]
        self.eos_token_id = text_params["eos_token_id"]
        self.case_sensitive = text_params["case_sensitive"]
        self.handle_oov = text_params["handle_oov"]

    def process_sequences(
        self,
        sequences: jax.Array,
        mask: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Process text sequences.

        Args:
            sequences: Token sequences [batch_size, seq_len]
            mask: Optional attention mask

        Returns:
            Processed sequences with metadata
        """
        batch_size, seq_len = sequences.shape

        # Create attention mask if not provided
        resolved_mask = sequences != self.pad_token_id if mask is None else jnp.asarray(mask)

        # Compute sequence lengths
        seq_lengths = jnp.sum(resolved_mask, axis=1)

        return {
            "sequences": sequences,
            "mask": resolved_mask,
            "lengths": seq_lengths,
            "batch_size": jnp.array(batch_size),
            "seq_len": jnp.array(seq_len),
        }

    def create_causal_mask(self, seq_len: int) -> jax.Array:
        """Create boolean causal attention mask via ``flax.nnx.make_causal_mask``.

        Args:
            seq_len: Sequence length.

        Returns:
            Boolean causal mask ``[seq_len, seq_len]`` where ``True`` allows attention.
        """
        return nnx.make_causal_mask(jnp.ones((1, seq_len), dtype=jnp.bool_), dtype=jnp.bool_)[0, 0]

    def truncate_sequences(
        self,
        sequences: jax.Array,
        max_length: int | None = None,
    ) -> jax.Array:
        """Truncate sequences to maximum length.

        Args:
            sequences: Input sequences
            max_length: Maximum length (uses config default if None)

        Returns:
            Truncated sequences
        """
        max_len = self.max_length if max_length is None else max_length
        return sequences[:, :max_len]

    def pad_sequences(
        self,
        sequences: list[jax.Array],
        max_length: int | None = None,
    ) -> jax.Array:
        """Pad sequences to same length.

        Args:
            sequences: List of variable-length sequences
            max_length: Target length (uses config default if None)

        Returns:
            Padded sequences
        """
        max_len = self.max_length if max_length is None else max_length
        padded = []

        for seq in sequences:
            if len(seq) > max_len:
                padded_seq = seq[:max_len]
            else:
                pad_length = max_len - len(seq)
                pad_tokens = jnp.full((pad_length,), self.pad_token_id)
                padded_seq = jnp.concatenate([seq, pad_tokens])
            padded.append(padded_seq)

        return jnp.stack(padded)


class TokenizationProcessor(nnx.Module):
    """Tokenization processor for text sequences."""

    def __init__(
        self,
        config: ModalityConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize tokenization processor.

        Args:
            config: Text modality configuration (ModalityConfig)
            rngs: Random number generators
        """
        super().__init__()
        del rngs
        self.config = config

        # Extract text-specific parameters from config metadata
        text_params = resolve_text_params(self.config)
        self.vocab_size = text_params["vocab_size"]
        self.max_length = text_params["max_length"]
        self.pad_token_id = text_params["pad_token_id"]
        self.unk_token_id = text_params["unk_token_id"]
        self.bos_token_id = text_params["bos_token_id"]
        self.eos_token_id = text_params["eos_token_id"]
        self.case_sensitive = text_params["case_sensitive"]
        self.handle_oov = text_params["handle_oov"]

        self._build_vocab()

    def _build_vocab(self):
        """Build vocabulary for tokenization."""
        # Simple vocabulary for demonstration
        # In practice, this would be loaded from a file or trained
        self.vocab = {
            "<PAD>": self.pad_token_id,
            "<UNK>": self.unk_token_id,
            "<BOS>": self.bos_token_id,
            "<EOS>": self.eos_token_id,
        }

        # Add common words
        common_words = [
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "up",
            "about",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "among",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "can",
            "must",
            "hello",
            "world",
            "machine",
            "learning",
            "deep",
            "neural",
            "network",
            "model",
            "data",
            "train",
            "test",
            "validation",
        ]

        for i, word in enumerate(common_words):
            if len(self.vocab) < self.vocab_size:
                self.vocab[word] = len(self.vocab)

        # Fill remaining slots with placeholder tokens
        while len(self.vocab) < self.vocab_size:
            token = f"token_{len(self.vocab)}"
            self.vocab[token] = len(self.vocab)

        # Create reverse mapping
        self.idx_to_token = {v: k for k, v in self.vocab.items()}

    def tokenize_text(self, text: str) -> jax.Array:
        """Tokenize text into token IDs.

        Args:
            text: Input text

        Returns:
            Token ID sequence
        """
        if not self.case_sensitive:
            text = text.lower()

        words = text.strip().split()
        tokens = [self.bos_token_id]

        for word in words:
            if word in self.vocab:
                tokens.append(self.vocab[word])
            else:
                if self.handle_oov == "unk":
                    tokens.append(self.unk_token_id)
                elif self.handle_oov == "skip":
                    continue
                else:  # error
                    raise ValueError(f"Unknown word: {word}")

        tokens.append(self.eos_token_id)

        # Pad or truncate
        if len(tokens) > self.max_length:
            tokens = tokens[: self.max_length]
        else:
            tokens.extend([self.pad_token_id] * (self.max_length - len(tokens)))

        return jnp.array(tokens, dtype=jnp.int32)

    def detokenize_sequence(self, tokens: jax.Array) -> str:
        """Convert token sequence back to text.

        Args:
            tokens: Token ID sequence

        Returns:
            Reconstructed text
        """
        words = []
        for token_id in tokens:
            if token_id == self.pad_token_id:
                continue
            elif token_id == self.bos_token_id:
                continue
            elif token_id == self.eos_token_id:
                break
            elif int(token_id) in self.idx_to_token:
                words.append(self.idx_to_token[int(token_id)])
            else:
                words.append("<UNK>")

        return " ".join(words)

    def encode_batch(self, texts: list[str]) -> jax.Array:
        """Encode batch of texts.

        Args:
            texts: List of text strings

        Returns:
            Batch of token sequences
        """
        return jnp.stack([self.tokenize_text(text) for text in texts])

    def decode_batch(self, token_batch: jax.Array) -> list[str]:
        """Decode batch of token sequences.

        Args:
            token_batch: Batch of token sequences

        Returns:
            List of decoded texts
        """
        return [self.detokenize_sequence(seq) for seq in token_batch]

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.vocab)

    def get_special_tokens(self) -> dict[str, jax.Array]:
        """Get special token IDs."""
        return {
            "pad": jnp.array(self.pad_token_id),
            "unk": jnp.array(self.unk_token_id),
            "bos": jnp.array(self.bos_token_id),
            "eos": jnp.array(self.eos_token_id),
        }


class PositionEncodingProcessor(nnx.Module):
    """Position encoding processor for text sequences."""

    def __init__(
        self,
        config: ModalityConfig,
        embedding_dim: int = 512,
        encoding_type: str = "sinusoidal",
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize position encoding processor.

        Args:
            config: Text modality configuration (ModalityConfig)
            embedding_dim: Embedding dimension
            encoding_type: Type of position encoding ('sinusoidal', 'learned')
            rngs: Random number generators
        """
        super().__init__()
        self.config = config
        self.embedding_dim = embedding_dim
        self.encoding_type = encoding_type

        # Extract text-specific parameters from config metadata
        text_params = resolve_text_params(self.config)
        self.max_length = text_params["max_length"]

        if encoding_type == "sinusoidal":
            self.pos_encoding = self._create_sinusoidal_encoding()
        elif encoding_type == "learned":
            self.pos_embedding = nnx.Embed(
                num_embeddings=self.max_length,
                features=embedding_dim,
                rngs=rngs,
            )
        else:
            raise ValueError(f"Unknown encoding type: {encoding_type}")

    def _create_sinusoidal_encoding(self) -> jax.Array:
        """Create sinusoidal position encoding.

        Returns:
            Position encoding matrix [max_length, embedding_dim]
        """
        pos = jnp.arange(self.max_length)[:, None]
        div_term = jnp.exp(
            jnp.arange(0, self.embedding_dim, 2) * -(jnp.log(10000.0) / self.embedding_dim)
        )

        pe = jnp.zeros((self.max_length, self.embedding_dim))
        pe = pe.at[:, 0::2].set(jnp.sin(pos * div_term))

        if self.embedding_dim > 1:
            pe = pe.at[:, 1::2].set(jnp.cos(pos * div_term[: self.embedding_dim // 2]))

        return pe

    def apply_position_encoding(
        self,
        embeddings: jax.Array,
        positions: jax.Array | None = None,
    ) -> jax.Array:
        """Apply position encoding to embeddings.

        Args:
            embeddings: Token embeddings [batch_size, seq_len, embedding_dim]
            positions: Position indices (uses sequential if None)

        Returns:
            Position-encoded embeddings
        """
        batch_size, seq_len, _ = embeddings.shape

        if positions is None:
            positions = jnp.arange(seq_len)

        if self.encoding_type == "sinusoidal":
            pos_enc = self.pos_encoding[positions]
            return embeddings + pos_enc
        else:  # learned
            pos_enc = self.pos_embedding(positions)
            return embeddings + pos_enc

    def get_position_embeddings(
        self,
        positions: jax.Array,
    ) -> jax.Array:
        """Get position embeddings for given positions.

        Args:
            positions: Position indices

        Returns:
            Position embeddings
        """
        if self.encoding_type == "sinusoidal":
            return self.pos_encoding[positions]
        else:  # learned
            return self.pos_embedding(positions)


class SequenceAugmentationProcessor(nnx.Module):
    """Random changes to a batch of token sequences, for training.

    Every method draws from the keys of its call. The padding, start and end tokens never change.
    ``eval()`` turns the changes off.
    """

    def __init__(self, config: ModalityConfig, dropout_rate: float = 0.1) -> None:
        """Initialize sequence augmentation processor.

        Args:
            config: Text modality configuration (ModalityConfig)
            dropout_rate: Token dropout rate
        """
        super().__init__()
        self.config = config
        self.dropout_rate = dropout_rate
        # The mode, as nnx.Dropout keeps it: a fresh module trains; .train(), .eval() and
        # nnx.view set it.
        self.deterministic = False

        # Extract text-specific parameters from config metadata
        text_params = resolve_text_params(self.config)
        self.vocab_size = text_params["vocab_size"]
        self.pad_token_id = text_params["pad_token_id"]
        self.unk_token_id = text_params["unk_token_id"]
        self.bos_token_id = text_params["bos_token_id"]
        self.eos_token_id = text_params["eos_token_id"]

    def set_view(self, deterministic: bool | None = None) -> None:
        """Set the mode for ``nnx.view``.

        Args:
            deterministic: If True, sequences pass through unchanged; ``None`` keeps the mode.
        """
        if deterministic is not None:
            self.deterministic = deterministic

    def _is_special(self, sequences: jax.Array) -> jax.Array:
        """Return where the padding, start and end tokens are."""
        special = jnp.array([self.pad_token_id, self.bos_token_id, self.eos_token_id])
        return jnp.isin(sequences, special)

    def apply_token_dropout(self, sequences: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Replace words with the unknown token.

        Args:
            sequences: Token sequences
            rngs: Keys for this call, from its ``dropout`` stream

        Returns:
            Sequences with each word replaced with probability ``dropout_rate``
        """
        if self.deterministic or self.dropout_rate <= 0:
            return sequences

        is_dropped = jax.random.bernoulli(
            stream_key(rngs, DROPOUT_STREAM), self.dropout_rate, sequences.shape
        )
        is_dropped &= ~self._is_special(sequences)
        return jnp.where(is_dropped, self.unk_token_id, sequences)

    def apply_random_substitution(
        self, sequences: jax.Array, substitution_rate: float = 0.15, *, rngs: nnx.Rngs
    ) -> jax.Array:
        """Replace words with words drawn uniformly from the vocabulary.

        Args:
            sequences: Token sequences
            substitution_rate: Probability of replacing each word
            rngs: Keys for this call, from its ``sample`` stream

        Returns:
            Sequences with random substitutions, none of them a special or unknown token
        """
        if self.deterministic or substitution_rate <= 0:
            return sequences

        place_key, word_key = jax.random.split(stream_key(rngs, SAMPLE_STREAM))
        is_replaced = jax.random.bernoulli(place_key, substitution_rate, sequences.shape)
        is_replaced &= ~self._is_special(sequences)

        # Draw the rank of a word among the words, then step over each reserved id below it.
        reserved = sorted(
            {self.pad_token_id, self.unk_token_id, self.bos_token_id, self.eos_token_id}
        )
        words = jax.random.randint(
            word_key, sequences.shape, 0, self.vocab_size - len(reserved), sequences.dtype
        )
        for token_id in reserved:
            words += words >= token_id

        return jnp.where(is_replaced, words, sequences)

    def apply_sequence_shuffle(
        self, sequences: jax.Array, window_size: int = 3, *, rngs: nnx.Rngs
    ) -> jax.Array:
        """Shuffle the words of each sequence within windows of consecutive words.

        Args:
            sequences: Token sequences (batch, length)
            window_size: Number of words in a window; the last window holds what is left
            rngs: Keys for this call, from its ``sample`` stream

        Returns:
            Sequences with each window in a random order of its own. Special tokens, and
            everything after the first end token, stay in place
        """
        if self.deterministic or window_size <= 1:
            return sequences

        is_ended = jnp.cumsum(sequences == self.eos_token_id, axis=-1) > 0
        is_fixed = self._is_special(sequences) | is_ended
        window = (jnp.cumsum(~is_fixed, axis=-1) - 1) // window_size
        noise = jax.random.uniform(stream_key(rngs, SAMPLE_STREAM), sequences.shape)

        # Both orders list the words first: one as they stand, one shuffled in each window.
        places = jnp.argsort(is_fixed, axis=-1)
        order = jnp.lexsort(
            (jnp.where(is_fixed, 0.0, noise), jnp.where(is_fixed, 0, window), is_fixed), axis=-1
        )
        shuffled = jnp.take_along_axis(sequences, order, axis=-1)
        return jnp.put_along_axis(sequences, places, shuffled, axis=-1, inplace=False)


TextProcessorVariant: TypeAlias = (
    TextProcessor
    | TokenizationProcessor
    | PositionEncodingProcessor
    | SequenceAugmentationProcessor
)


def create_text_processor(
    config: ModalityConfig,
    processor_type: str = "basic",
    *,
    rngs: nnx.Rngs,
    **kwargs,
) -> TextProcessorVariant:
    """Factory function to create text processors.

    Args:
        config: Text modality configuration
        processor_type: Type of processor ('basic', 'tokenization', 'position', 'augmentation')
        rngs: Random number generators
        **kwargs: Additional arguments for specific processors

    Returns:
        Text processor instance
    """
    if processor_type == "basic":
        return TextProcessor(config=config, rngs=rngs)
    elif processor_type == "tokenization":
        return TokenizationProcessor(config=config, rngs=rngs)
    elif processor_type == "position":
        embedding_dim = kwargs.get("embedding_dim", 512)
        encoding_type = kwargs.get("encoding_type", "sinusoidal")
        return PositionEncodingProcessor(
            config=config,
            embedding_dim=embedding_dim,
            encoding_type=encoding_type,
            rngs=rngs,
        )
    elif processor_type == "augmentation":
        dropout_rate = kwargs.get("dropout_rate", 0.1)
        return SequenceAugmentationProcessor(config=config, dropout_rate=dropout_rate)
    else:
        raise ValueError(f"Unknown processor type: {processor_type}")
