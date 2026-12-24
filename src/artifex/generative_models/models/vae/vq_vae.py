"""Vector Quantized VAE Implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.configuration.vae_config import VQVAEConfig
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.models.vae.base import _extract_vae_inputs, VAE


class VQVAE(VAE):
    """Vector Quantized Variational Autoencoder implementation.

    Extends the base VAE with discrete latent variables using a codebook. The latent vector of an
    input is ``latent_dim // embedding_dim`` entries of the codebook, and the decoder only sees
    such entries: ``decode`` replaces each part of its argument with the nearest one.
    """

    def __init__(
        self,
        config: VQVAEConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the VQ-VAE.

        Args:
            config: VQVAEConfig with encoder, decoder, encoder_type, and VQ settings
            rngs: Random number generators for initialization
        """
        super().__init__(config=config, rngs=rngs)

        # Store VQ-VAE specific parameters from config
        self.num_embeddings = config.num_embeddings
        self.embedding_dim = config.embedding_dim
        self.commitment_cost = config.commitment_cost

        # Initialize embedding table
        self.embeddings = nnx.Embed(
            num_embeddings=self.num_embeddings, features=self.embedding_dim, rngs=rngs
        )

    def _compute_codebook_perplexity(self, encoding_indices: jax.Array) -> jax.Array:
        """Compute codebook-usage perplexity from the selected embedding indices."""
        assignments = jax.nn.one_hot(
            encoding_indices,
            self.num_embeddings,
            dtype=self.embeddings.embedding.dtype,
        )
        average_probs = jnp.mean(assignments, axis=0)
        entropy = -jnp.sum(average_probs * jnp.log(average_probs + 1e-10))
        return jnp.exp(entropy)

    def quantize(self, encoding: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Quantize the input using the codebook.

        Args:
            encoding: Continuous encoding from the encoder

        Returns:
            Tuple of (quantized encoding, auxiliary dict containing losses and indices)
        """
        encoding_shape = encoding.shape

        # Flatten the encoding to [batch_size * height * width, embedding_dim]
        flat_encoding = encoding.reshape((-1, self.embedding_dim))

        # Calculate distances to embeddings
        distances = (
            (flat_encoding**2).sum(axis=1, keepdims=True)
            + (self.embeddings.embedding**2).sum(axis=1)
            - 2 * jnp.matmul(flat_encoding, self.embeddings.embedding.T)
        )

        # Get nearest embedding indices
        encoding_indices = jnp.argmin(distances, axis=1)

        # Get the nearest embeddings
        quantized_flat = self.embeddings(encoding_indices)

        # Reshape back to original shape
        quantized = quantized_flat.reshape(encoding_shape)

        # Compute commitment and codebook loss
        commitment_loss = jnp.mean((jax.lax.stop_gradient(quantized) - encoding) ** 2)
        codebook_loss = jnp.mean((quantized - jax.lax.stop_gradient(encoding)) ** 2)

        perplexity = self._compute_codebook_perplexity(encoding_indices)

        # Create auxiliary dict
        aux = {
            "commitment_loss": commitment_loss,
            "codebook_loss": codebook_loss,
            "encoding_indices": encoding_indices,
            "perplexity": perplexity,
        }

        # Straight-through estimator, as in the JAX autodiff cookbook: the difference is exactly
        # zero, so the value is the codebook entry itself, and its gradient is exactly one.
        quantized_st = jax.lax.stop_gradient(quantized) + (
            encoding - jax.lax.stop_gradient(encoding)
        )

        return quantized_st, aux

    def encode(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Encode input to continuous latent representation (before quantization).

        Args:
            x: Input data, shape [batch_size, ...]

        Returns:
            Tuple of (mean, log_var) for VAE interface compatibility.
            For VQ-VAE, log_var is zeros since encoding is deterministic.
        """
        # Use the encoder to get the continuous representation
        encoder_output = self.encoder(x)

        # Extract mean from encoder output (depending on encoder implementation)
        if isinstance(encoder_output, dict) and "mean" in encoder_output:
            encoding = encoder_output["mean"]
        elif isinstance(encoder_output, tuple) and len(encoder_output) > 0:
            encoding = encoder_output[0]
        elif isinstance(encoder_output, jax.Array):
            encoding = encoder_output
        else:
            raise ValueError("Unexpected encoder output format")

        if not isinstance(encoding, jax.Array):
            raise ValueError("Unexpected encoder output format")

        # Return (mean, log_var) for VAE interface compatibility
        # VQ-VAE has deterministic encoding, so log_var is zeros
        log_var = jnp.zeros_like(encoding)
        return encoding, log_var

    def reparameterize(self, mean: jax.Array, log_var: jax.Array) -> jax.Array:
        """Return the encoding itself: the posterior over codes has no noise to draw.

        Args:
            mean: Encodings of the inputs
            log_var: Zeros, part of the VAE interface

        Returns:
            The encodings
        """
        del log_var
        return mean

    def decode(self, z: jax.Array) -> jax.Array:
        """Decode latent vectors through their nearest codebook entries.

        Args:
            z: Encodings, or vectors that are codebook entries already

        Returns:
            Reconstructed output
        """
        quantized, _ = self.quantize(z)
        return super().decode(quantized)

    def reconstruct(
        self,
        x: jax.Array,
        *,
        deterministic: bool = False,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Reconstruct inputs deterministically through codebook quantization.

        Args:
            x: Input data
            deterministic: Unused; VQ-VAE quantization is always deterministic
            rngs: Unused; VQ-VAE reconstruction draws no random numbers

        Returns:
            Reconstructed outputs
        """
        del deterministic, rngs
        view = inference_view(self)
        encoding, _ = view.encode(x)
        return view.decode(encoding)

    def __call__(self, x: jax.Array) -> dict[str, Any]:
        """Forward pass through the VQ-VAE.

        Args:
            x: Input tensor

        Returns:
            Dictionary containing model outputs
        """
        # Encode input (returns mean, log_var for VAE interface compatibility)
        encoding, log_var = self.encode(x)

        # Quantize the encoding (returns quantized and aux dict)
        quantized, aux = self.quantize(encoding)

        # Decode quantized vector to get reconstruction
        reconstruction = super().decode(quantized)

        # Return one canonical VQ-VAE output structure.
        return {
            "reconstructed": reconstruction,
            "encoding": encoding,  # Pre-quantization encoding
            "quantized": quantized,  # Quantized encoding
            "mean": encoding,  # For VAE interface compatibility
            "log_var": log_var,  # Include for VAE base class compatibility
            "commitment_loss": aux["commitment_loss"],
            "codebook_loss": aux["codebook_loss"],
            "encoding_indices": aux["encoding_indices"],
            "perplexity": aux["perplexity"],
            "quantization_aux": aux,
        }

    def loss_fn(
        self, batch: Any, model_outputs: dict[str, jax.Array], **kwargs: Any
    ) -> dict[str, jax.Array]:
        """Compute the VQ-VAE loss.

        Args:
            batch: Input batch as an array or dict containing the model inputs.
            model_outputs: Dictionary of model outputs from forward pass
            **kwargs: Additional arguments

        Returns:
            Dictionary of loss components
        """
        del kwargs
        x = _extract_vae_inputs(batch)

        # Get reconstruction and auxiliary data
        recon_x = model_outputs["reconstructed"]

        # Get losses from outputs if available, otherwise from aux
        if "commitment_loss" in model_outputs and "codebook_loss" in model_outputs:
            commitment_loss = model_outputs["commitment_loss"]
            codebook_loss = model_outputs["codebook_loss"]
        else:
            aux = model_outputs["quantization_aux"]
            commitment_loss = aux["commitment_loss"]
            codebook_loss = aux["codebook_loss"]

        perplexity = model_outputs.get("perplexity")
        if perplexity is None:
            perplexity = model_outputs["quantization_aux"]["perplexity"]

        # Compute reconstruction loss (binary cross entropy)
        if len(x.shape) > 2:  # Multi-dimensional input (like images)
            recon_loss = -jnp.sum(
                x * jnp.log(recon_x + 1e-8) + (1 - x) * jnp.log(1 - recon_x + 1e-8),
                axis=tuple(range(1, len(x.shape))),
            )
        else:  # 1D input
            recon_loss = -jnp.sum(
                x * jnp.log(recon_x + 1e-8) + (1 - x) * jnp.log(1 - recon_x + 1e-8), axis=1
            )
        recon_loss = jnp.mean(recon_loss)

        # Compute VQ loss (combination of commitment and codebook loss)
        vq_loss = self.commitment_cost * commitment_loss + codebook_loss

        # Compute the total loss
        total_loss = recon_loss + vq_loss

        # Return dictionary of losses
        return {
            "total_loss": total_loss,
            "reconstruction_loss": recon_loss,
            "commitment_loss": commitment_loss,
            "codebook_loss": codebook_loss,
            "vq_loss": vq_loss,
            "perplexity": perplexity,
        }

    def sample(self, n_samples: int = 1, *, rngs: nnx.Rngs) -> jax.Array:
        """Decode codes drawn from the uniform prior the model is trained with.

        The codes of a trained model are not uniform. For samples that look like the data, fit a
        prior over ``encoding_indices`` and decode the codes it draws.

        Args:
            n_samples: Number of samples to generate
            rngs: Call-time random number generators

        Returns:
            Generated samples
        """
        codes_per_sample = self.latent_dim // self.embedding_dim
        sample_key = stream_key(rngs, self.rng_collection)
        indices = jax.random.randint(
            sample_key, (n_samples, codes_per_sample), 0, self.num_embeddings
        )
        z = self.embeddings(indices).reshape(n_samples, self.latent_dim)
        return inference_view(self).decode(z)

    def generate(self, n_samples: int = 1, *, rngs: nnx.Rngs) -> jax.Array:
        """Generate samples from the model, as ``sample`` does.

        Args:
            n_samples: Number of samples to generate
            rngs: Call-time random number generators

        Returns:
            Generated samples
        """
        return self.sample(n_samples, rngs=rngs)
