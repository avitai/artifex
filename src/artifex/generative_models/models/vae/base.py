"""VAE base class definition."""

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import SAMPLE_STREAM, stream_key

from artifex.generative_models.core.base import GenerativeModel, require_rngs
from artifex.generative_models.core.configuration.vae_config import VAEConfig
from artifex.generative_models.core.losses.vae import vae_elbo_terms
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.models.vae.decoders import create_decoder
from artifex.generative_models.models.vae.encoders import create_encoder


def _extract_vae_inputs(batch: Any) -> jax.Array:
    """Extract the input tensor from a canonical VAE batch."""
    if isinstance(batch, dict):
        for key in ("inputs", "input", "x", "data"):
            if key in batch:
                return batch[key]
        raise KeyError("Batch must contain one of ('inputs', 'input', 'x', 'data').")
    return batch


class VAE(GenerativeModel):
    """Base class for Variational Autoencoders.

    This class provides a foundation for implementing various VAE models
    using Flax NNX. All VAE models should inherit from this class and
    implement the required methods.

    ``sample``, ``generate``, ``reconstruct``, ``interpolate`` and ``latent_traversal`` run the
    networks in inference mode, whatever the mode of the model. ``encode``, ``decode`` and the
    forward pass are the training path, so they follow the mode of the model.
    """

    def __init__(
        self,
        config: VAEConfig,
        *,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ) -> None:
        """Initialize a VAE.

        Args:
            config: VAEConfig with encoder, decoder, encoder_type, and kl_weight settings
            rngs: Random number generators
            precision: Numerical precision for computations
        """
        super().__init__(
            rngs=rngs,
            precision=precision,
        )

        # Extract settings from config
        self.latent_dim = config.encoder.latent_dim
        self.kl_weight = config.kl_weight
        self.deterministic = False
        encoder_type = config.encoder_type

        # Create encoder and decoder from nested configs
        self.encoder = create_encoder(config.encoder, encoder_type, rngs=rngs)
        self.decoder = create_decoder(config.decoder, encoder_type, rngs=rngs)

    def set_view(self, deterministic: bool | None = None) -> None:
        """Update deterministic flag when creating a mode view with ``nnx.view``.

        Args:
            deterministic: When provided, sets whether forward passes run deterministically.
        """
        if deterministic is not None:
            self.deterministic = deterministic

    def encode(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Encode input to the latent space.

        Args:
            x: Input data

        Returns:
            Tuple of (mean, log_var) of the latent distribution

        Raises:
            ValueError: If encoder output format is invalid
        """
        # Call the encoder and handle different possible return formats
        result = self.encoder(x)

        # Return format handling
        if isinstance(result, tuple) and len(result) == 2:
            return cast(tuple[jax.Array, jax.Array], result)
        elif isinstance(result, dict):
            # Try different common key naming conventions
            mean = result.get("mean", result.get("mu", None))
            log_var = result.get("log_var", result.get("logvar", result.get("log_variance", None)))
            if mean is not None and log_var is not None:
                return mean, log_var

        raise ValueError("Encoder must return a tuple of (mean, log_var) or a dict with these keys")

    def decode(self, z: jax.Array) -> jax.Array:
        """Decode latent vectors to the output space.

        Args:
            z: Latent vectors

        Returns:
            Reconstructed outputs

        Raises:
            ValueError: If decoder output format is invalid
        """
        # Call the decoder and handle different possible return formats
        result = self.decoder(z)

        # Return format handling
        if isinstance(result, jax.Array):
            return result
        elif isinstance(result, dict):
            for key in ["reconstructed", "reconstruction", "output", "x_hat"]:
                if key in result:
                    return result[key]

        raise ValueError(
            "Decoder must return an array or a dict with reconstructed output under a standard key"
        )

    def reparameterize(
        self,
        mean: jax.Array,
        log_var: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply the reparameterization trick.

        Args:
            mean: Mean vectors of the latent distribution
            log_var: Log variance vectors of the latent distribution
            rngs: Call-time random number generators

        Returns:
            Sampled latent vectors
        """
        sample_key = stream_key(require_rngs(rngs, "VAE.reparameterize"), SAMPLE_STREAM)

        # Ensure numerical stability by clipping log_var
        log_var_clipped = jnp.clip(log_var, -20.0, 20.0)
        std = jnp.exp(0.5 * log_var_clipped)
        eps = jax.random.normal(sample_key, mean.shape)
        return mean + eps * std

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, Any]:
        """Forward pass through the VAE.

        Args:
            x: Input data
            rngs: Optional call-time random number generators; omitted or in
                ``.eval()`` mode uses the posterior mean deterministically.

        Returns:
            Dictionary containing model outputs (reconstructed data, latent vectors,
            and distribution parameters)
        """
        # Encode
        mean, log_var = self.encode(x)

        # Sample from the latent distribution only during training with call-time rngs
        if self.deterministic or rngs is None:
            z = mean
        else:
            z = self.reparameterize(mean, log_var, rngs=rngs)

        # Decode
        reconstructed = self.decode(z)

        return {
            "reconstructed": reconstructed,
            "mean": mean,
            "log_var": log_var,
            "z": z,
        }

    def loss_fn(
        self,
        batch: Any,
        model_outputs: dict[str, jax.Array],
        *,
        beta: float | None = None,
        reconstruction_loss_fn: Callable | None = None,
        **kwargs: Any,
    ) -> dict[str, jax.Array]:
        """Calculate loss for VAE.

        Args:
            batch: Input batch as an array or dict containing the model inputs.
            model_outputs: Dictionary of model outputs from the forward pass.
            beta: Weight for KL divergence term
            reconstruction_loss_fn: Optional custom reconstruction loss function.
                Signature: fn(predictions, targets) -> loss (JAX/Optax convention)
            **kwargs: Additional arguments

        Returns:
            Dictionary of loss components
        """
        del kwargs
        x = _extract_vae_inputs(batch)

        reconstructed = model_outputs.get("reconstructed")
        if reconstructed is None:
            raise KeyError("Missing required output key: 'reconstructed'")
        mean = model_outputs["mean"]
        log_var = model_outputs.get("log_var")
        if log_var is None:
            raise KeyError("Missing required output key: 'log_var'")

        # Use provided beta or default to instance kl_weight
        beta_value = beta if beta is not None else self.kl_weight
        return vae_elbo_terms(
            reconstructed=reconstructed,
            targets=x,
            mean=mean,
            log_var=log_var,
            beta=beta_value,
            reconstruction_loss_fn=reconstruction_loss_fn,
        )

    def sample(
        self,
        n_samples: int = 1,
        *,
        temperature: float = 1.0,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Sample from the prior distribution.

        Args:
            n_samples: Number of samples to generate. Must be a Python int (static value).
                When JIT-compiling, mark this as a static argument.
            temperature: Scaling factor for the standard deviation (higher = more diverse)
            rngs: Call-time random number generators

        Returns:
            Generated samples

        Note:
            When JIT-compiling functions that call this method, mark n_samples as static:
            Example: `@nnx.jit(static_argnums=(1,))` or `@jax.jit(static_argnums=(1,))`
        """
        sample_key = stream_key(require_rngs(rngs, "VAE.sample"), SAMPLE_STREAM)

        # Sample from the prior (standard normal)
        # n_samples must be a static/concrete value for JIT compatibility
        z = jax.random.normal(sample_key, (n_samples, self.latent_dim))

        # Apply temperature scaling
        z = z * temperature

        # Decode
        return inference_view(self).decode(z)

    def reconstruct(
        self,
        x: jax.Array,
        *,
        deterministic: bool = False,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Reconstruct inputs.

        Args:
            x: Input data
            deterministic: If True, use mean of the latent distribution instead of sampling
            rngs: Call-time random number generators (required when ``deterministic=False``)

        Returns:
            Reconstructed outputs
        """
        # Encode
        view = inference_view(self)
        mean, log_var = view.encode(x)

        if deterministic or rngs is None:
            # Use the mean for deterministic reconstruction (no randomness)
            z = mean
        else:
            # Sample from the latent distribution
            z = self.reparameterize(mean, log_var, rngs=rngs)

        # Decode
        return view.decode(z)

    def generate(
        self,
        n_samples: int = 1,
        *,
        temperature: float = 1.0,
        rngs: nnx.Rngs | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate samples from the model.

        This is an alias for the sample method to maintain consistency
        with the GenerativeModel interface.

        Args:
            n_samples: Number of samples to generate
            temperature: Scaling factor for the standard deviation (higher = more diverse)
            rngs: Call-time random number generators
            **kwargs: Additional arguments (unused, for compatibility)

        Returns:
            Generated samples
        """
        del kwargs
        return self.sample(n_samples, temperature=temperature, rngs=rngs)

    def interpolate(
        self,
        x1: jax.Array,
        x2: jax.Array,
        steps: int = 10,
    ) -> jax.Array:
        """Interpolate between two inputs in latent space.

        Args:
            x1: First input
            x2: Second input
            steps: Number of interpolation steps (including endpoints).
                Must be a Python int (static value) when JIT-compiling.

        Returns:
            Interpolated outputs

        Note:
            When JIT-compiling functions that call this method, mark steps as static:
            Example: `@nnx.jit(static_argnums=(3,))` for the third argument.
        """
        # Ensure inputs are batched
        if x1.ndim == 1:
            x1 = x1[None, ...]
        if x2.ndim == 1:
            x2 = x2[None, ...]

        # Encode both inputs (deterministic)
        view = inference_view(self)
        mean1, _ = view.encode(x1)
        mean2, _ = view.encode(x2)

        # Create interpolation path in latent space
        # steps must be a static/concrete value for JIT compatibility
        alphas = jnp.linspace(0, 1, steps)

        # Vectorized interpolation: broadcast and compute all interpolations at once
        # alphas shape: (steps,) -> (steps, 1)
        # mean1[0] shape: (latent_dim,) -> (1, latent_dim)
        alphas_expanded = alphas[:, None]
        z_interp = mean1[0] * (1 - alphas_expanded) + mean2[0] * alphas_expanded

        # Decode interpolated latent vectors
        return view.decode(z_interp)

    def latent_traversal(
        self,
        x: jax.Array,
        dim: int,
        range_vals: tuple[float, float] = (-3.0, 3.0),
        steps: int = 10,
    ) -> jax.Array:
        """Traverse a single dimension of the latent space.

        Args:
            x: Input data
            dim: Dimension to traverse
            range_vals: Range of values for traversal
            steps: Number of steps in the traversal

        Returns:
            Decoded outputs from the traversal

        Raises:
            ValueError: If dim is out of range
        """
        if dim < 0 or dim >= self.latent_dim:
            raise ValueError(f"Dimension {dim} out of range [0, {self.latent_dim})")

        # Ensure input is batched
        if x.ndim == 1:
            x = x[None, ...]

        # Encode input (deterministic)
        view = inference_view(self)
        mean, _ = view.encode(x)
        mean = mean[0]  # Use first example if batched

        # Create traversal values
        traversal_values = jnp.linspace(range_vals[0], range_vals[1], steps)

        # Create traversal vectors by modifying only the specified dimension
        z_traversal = jnp.tile(mean, (steps, 1))
        z_traversal = z_traversal.at[:, dim].set(traversal_values)

        # Decode traversal vectors
        return view.decode(z_traversal)
