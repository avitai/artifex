"""Base classes and protocols for text modality.

The retained text modality surface is a typed-config preprocessing and
lightweight feature-processing helper. `TextModality` does not expose a
standalone `generate()` method; model-specific generation remains model-owned
through `TextGenerationProtocol`.
"""

from enum import Enum
from typing import Any, Protocol, TypedDict

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import BaseConfig, ModalityConfig
from artifex.generative_models.modalities.text.datasets import simple_tokenize


class TextRepresentation(Enum):
    """Text representation formats supported by the modality."""

    WORD_LEVEL = "word_level"
    SUBWORD = "subword"
    CHARACTER = "character"
    BYTE_LEVEL = "byte_level"


class TokenizationStrategy(Enum):
    """Tokenization strategies for text processing."""

    SIMPLE = "simple"  # Basic whitespace tokenization
    BPE = "bpe"  # Byte-pair encoding
    WORDPIECE = "wordpiece"  # WordPiece tokenization
    SENTENCEPIECE = "sentencepiece"  # SentencePiece tokenization


DEFAULT_PAD_TOKEN_ID = 0
DEFAULT_UNK_TOKEN_ID = 1
DEFAULT_BOS_TOKEN_ID = 2
DEFAULT_EOS_TOKEN_ID = 3
DEFAULT_HANDLE_OOV = "unk"


class TextParams(TypedDict):
    """The text settings a ``ModalityConfig`` keeps under ``metadata["text_params"]``."""

    representation: str
    vocab_size: int
    max_length: int
    min_length: int
    tokenization_strategy: str
    pad_token_id: int
    unk_token_id: int
    bos_token_id: int
    eos_token_id: int
    case_sensitive: bool
    handle_oov: str


def create_default_text_params(
    *,
    vocab_size: int = 10000,
    max_length: int = 512,
    min_length: int = 1,
    representation: str = TextRepresentation.WORD_LEVEL.value,
    tokenization_strategy: str = TokenizationStrategy.SIMPLE.value,
    case_sensitive: bool = False,
    handle_oov: str = DEFAULT_HANDLE_OOV,
) -> TextParams:
    """Create the default retained text parameter contract."""
    return {
        "representation": representation,
        "vocab_size": vocab_size,
        "max_length": max_length,
        "min_length": min_length,
        "tokenization_strategy": tokenization_strategy,
        "pad_token_id": DEFAULT_PAD_TOKEN_ID,
        "unk_token_id": DEFAULT_UNK_TOKEN_ID,
        "bos_token_id": DEFAULT_BOS_TOKEN_ID,
        "eos_token_id": DEFAULT_EOS_TOKEN_ID,
        "case_sensitive": case_sensitive,
        "handle_oov": handle_oov,
    }


def resolve_text_params(config: ModalityConfig) -> TextParams:
    """Return the text settings of ``config``, with the default for each one left out.

    Args:
        config: Text modality configuration.

    Returns:
        Every text setting.
    """
    return create_default_text_params() | config.metadata.get("text_params", {})


def create_default_text_modality_config() -> ModalityConfig:
    """Create default text modality configuration.

    Returns:
        ModalityConfig with text-specific parameters
    """
    return ModalityConfig(
        name="text_modality",
        modality_name="text",
        supported_models=("transformer", "vae", "diffusion"),
        default_metrics=("perplexity", "bleu", "rouge"),
        preprocessing_steps=(
            {"type": "tokenize", "strategy": "simple"},
            {"type": "pad", "max_length": 512},
        ),
        metadata={
            "text_params": create_default_text_params(),
        },
    )


class TextGenerationProtocol(Protocol):
    """Protocol for text generation models."""

    def generate_text(
        self,
        n_samples: int = 1,
        max_length: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs,
    ) -> jax.Array:
        """Generate text samples.

        Args:
            n_samples: Number of text samples to generate
            max_length: Maximum length override (uses config default if None)
            temperature: Sampling temperature for generation
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            rngs: Random number generators
            **kwargs: Additional generation parameters

        Returns:
            Generated token sequences of shape (n_samples, max_length)
        """
        ...

    def compute_likelihood(self, tokens: jax.Array) -> jax.Array:
        """Compute likelihood of token sequences.

        Args:
            tokens: Token sequences to evaluate

        Returns:
            Log-likelihood values
        """
        ...

    def compute_perplexity(self, tokens: jax.Array) -> jax.Array:
        """Compute perplexity of token sequences.

        Args:
            tokens: Token sequences to evaluate

        Returns:
            Perplexity values
        """
        ...


class TextModality(nnx.Module):
    """Text preprocessing helper for generative-model workflows.

    `TextModality` owns tokenization, detokenization, and lightweight
    fusion-oriented processing. It is not a standalone text generator; model-
    owned generation remains outside this helper surface.
    """

    def __init__(
        self,
        config: ModalityConfig | None = None,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize text modality.

        Args:
            config: Configuration for text processing (ModalityConfig)
            rngs: Random number generators
        """
        super().__init__()
        self.config = config or create_default_text_modality_config()
        self.name = "text"

        # Extract text-specific parameters
        text_params = resolve_text_params(self.config)
        self.vocab_size = text_params["vocab_size"]
        self.max_length = text_params["max_length"]
        self.min_length = text_params["min_length"]
        self.pad_token_id = text_params["pad_token_id"]
        self.unk_token_id = text_params["unk_token_id"]
        self.bos_token_id = text_params["bos_token_id"]
        self.eos_token_id = text_params["eos_token_id"]
        self.case_sensitive = text_params["case_sensitive"]
        self.handle_oov = text_params["handle_oov"]

    def get_extensions(self, config: BaseConfig) -> dict[str, Any]:
        """Get text-specific extensions.

        Args:
            config: Extension configuration (BaseConfig)

        Returns:
            Dictionary of extension configurations
        """
        # Config validation is now handled by dataclass __post_init__
        extensions = {}

        # Extract extension settings from metadata
        ext_metadata = config.metadata if hasattr(config, "metadata") else {}

        # Position encoding extension
        if ext_metadata.get("use_position_encoding", True):
            extensions["position_encoding"] = {
                "type": ext_metadata.get("position_encoding_type", "sinusoidal"),
                "max_length": ext_metadata.get("max_length", self.max_length),
                "embedding_dim": ext_metadata.get("embedding_dim", 512),
            }

        # Attention monitoring extension
        if ext_metadata.get("use_attention_monitoring", False):
            extensions["attention_monitoring"] = {
                "track_head_importance": ext_metadata.get("track_head_importance", True),
                "visualize_attention": ext_metadata.get("visualize_attention", False),
            }

        # Tokenization extension
        if ext_metadata.get("use_custom_tokenizer", False):
            extensions["tokenization"] = {
                "strategy": ext_metadata.get("tokenization_strategy", "simple"),
                "vocab_size": ext_metadata.get("vocab_size", self.vocab_size),
                "case_sensitive": ext_metadata.get("case_sensitive", self.case_sensitive),
            }

        return extensions

    def preprocess_text(self, text: str | list[str]) -> jax.Array:
        """Preprocess text into token sequences.

        Args:
            text: Input text (single string or list of strings)

        Returns:
            Token sequences as JAX array
        """
        texts = [text] if isinstance(text, str) else text
        return jnp.stack(
            [
                simple_tokenize(
                    sample,
                    vocab_size=self.vocab_size,
                    max_length=self.max_length,
                    pad_token_id=self.pad_token_id,
                    bos_token_id=self.bos_token_id,
                    eos_token_id=self.eos_token_id,
                    case_sensitive=self.case_sensitive,
                )
                for sample in texts
            ]
        )

    def postprocess_tokens(self, tokens: jax.Array) -> list[str]:
        """Convert token sequences back to text.

        Args:
            tokens: Token sequences to convert

        Returns:
            List of text strings
        """
        texts = []
        for token_seq in tokens:
            # Simple reverse mapping (replace with real detokenizer)
            words = []
            for token_id in token_seq:
                if token_id == self.pad_token_id:
                    continue
                elif token_id == self.bos_token_id:
                    continue
                elif token_id == self.eos_token_id:
                    break
                else:
                    # Simple mapping back to word (placeholder)
                    words.append(f"token_{int(token_id)}")

            texts.append(" ".join(words))

        return texts

    def process(self, data: jax.Array, **kwargs) -> jax.Array:
        """Process text data for multi-modal fusion.

        Args:
            data: Text token sequences with shape (sequence_length,) or (batch, sequence_length)
            **kwargs: Additional processing arguments

        Returns:
            Processed text features as flattened array
        """
        # Ensure we have a batch dimension
        if data.ndim == 1:
            data = data[jnp.newaxis, ...]

        batch_size, seq_len = data.shape

        # Simple processing: flatten the sequence and pad/truncate to consistent size
        # This creates a basic feature representation for multi-modal fusion
        target_size = 50  # Fixed size for multi-modal compatibility

        processed_batch = []
        for i in range(batch_size):
            sequence = data[i]

            # Convert to float for processing
            features = sequence.astype(jnp.float32)

            # Pad or truncate to target size
            if seq_len > target_size:
                features = features[:target_size]
            elif seq_len < target_size:
                # Pad with zeros
                padding = jnp.zeros(target_size - seq_len)
                features = jnp.concatenate([features, padding])

            processed_batch.append(features)

        result = jnp.stack(processed_batch)

        # If batch size is 1, return without batch dimension for compatibility
        if batch_size == 1:
            return result[0]

        return result


def create_text_modality(
    config: ModalityConfig | None = None,
    *,
    rngs: nnx.Rngs,
) -> TextModality:
    """Factory function to create text modality.

    Args:
        config: Configuration for text modality
        rngs: Random number generators

    Returns:
        Initialized text modality instance
    """
    return TextModality(config=config, rngs=rngs)
