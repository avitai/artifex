"""Latent Diffusion Model implementation.

This module provides a Latent Diffusion Model (LDM) that combines a VAE
encoder/decoder with a diffusion model operating in the compressed latent space.

The implementation supports both:
- Flat latent codes with 1D backbones (UNet1D)
- Spatial latent codes with 2D backbones (UNet, DiT, etc.)

For 2D backbones, flat latent codes are automatically reshaped to spatial format
(batch, H, W, C) before being passed to the backbone.
"""

import math
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key, TIMESTEP_STREAM

from artifex.generative_models.core.configuration import LatentDiffusionConfig
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.sampling.diffusion import (
    DDIMStep,
    DDPMStep,
    DiffusionSampler,
    DiscreteTimeSchedule,
    sample_batch_normal,
)
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.vae.decoders import MLPDecoder
from artifex.generative_models.models.vae.encoders import MLPEncoder


class SimpleEncoder(nnx.Module):
    """Simple encoder for latent diffusion model."""

    def __init__(
        self,
        input_dim: int | tuple[int, ...],
        latent_dim: int,
        hidden_dims: list[int] | None = None,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the encoder.

        Args:
            input_dim: Input dimensions (H, W, C) for images or (D,) for vectors
            latent_dim: Latent dimension
            hidden_dims: Hidden layer dimensions
            rngs: Random number generators
        """
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims or [32, 64]
        input_shape = input_dim if isinstance(input_dim, tuple) else None

        # Determine if input is image or vector
        self.is_image = input_shape is not None and len(input_shape) >= 2

        # Calculate flattened dimension
        if self.is_image:
            # Image input: calculate flattened dimension
            if input_shape is None:
                raise ValueError("Image inputs must provide tuple dimensions")
            if len(input_shape) == 3:  # (H, W, C)
                self.flat_dim = input_shape[0] * input_shape[1] * input_shape[2]
            elif len(input_shape) == 2:  # (H, W) - grayscale
                self.flat_dim = input_shape[0] * input_shape[1]
            else:
                raise ValueError(f"Unsupported input_dim shape: {input_dim}")
        else:
            # Vector input
            if isinstance(input_dim, int):
                self.flat_dim = input_dim
            elif input_shape is not None and len(input_shape) == 1:
                self.flat_dim = input_shape[0]
            else:
                raise ValueError(f"Vector input_dim must be int or length-1 tuple, got {input_dim}")

        # Create encoder layers
        self.layers = nnx.List([])
        in_features = self.flat_dim
        for hidden_dim in self.hidden_dims:
            self.layers.append(nnx.Linear(in_features, hidden_dim, rngs=rngs))
            in_features = hidden_dim

        # Output layers for mean and log variance
        self.mean_layer = nnx.Linear(in_features, latent_dim, rngs=rngs)
        self.logvar_layer = nnx.Linear(in_features, latent_dim, rngs=rngs)

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Encode input to latent space.

        Args:
            x: Input tensor

        Returns:
            Tuple of (mean, log_variance)
        """
        # Flatten input if needed
        if self.is_image:
            batch_size = x.shape[0]
            x = x.reshape(batch_size, -1)

        # Pass through encoder layers
        h = x
        for layer in self.layers:
            h = nnx.relu(layer(h))

        # Get mean and log variance
        mean = self.mean_layer(h)
        logvar = self.logvar_layer(h)

        return mean, logvar


class SimpleDecoder(nnx.Module):
    """Simple decoder for latent diffusion model."""

    def __init__(
        self,
        latent_dim: int,
        output_dim: int | tuple[int, ...],
        hidden_dims: list[int] | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        """Initialize the decoder.

        Args:
            latent_dim: Latent dimension
            output_dim: Output dimensions (H, W, C) for images or (D,) for vectors
            hidden_dims: Hidden layer dimensions (in reverse order)
            rngs: Random number generators
        """
        super().__init__()
        if rngs is None:
            raise ValueError("rngs must be provided for SimpleDecoder")

        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims or [64, 32]
        output_shape = output_dim if isinstance(output_dim, tuple) else None
        self.output_shape = output_shape

        # Determine if output is image or vector
        self.is_image = output_shape is not None and len(output_shape) >= 2

        # Calculate flattened dimension
        if self.is_image:
            if output_shape is None:
                raise ValueError("Image outputs must provide tuple dimensions")
            if len(output_shape) == 3:  # (H, W, C)
                self.flat_dim = output_shape[0] * output_shape[1] * output_shape[2]
            elif len(output_shape) == 2:  # (H, W) - grayscale
                self.flat_dim = output_shape[0] * output_shape[1]
            else:
                raise ValueError(f"Unsupported output_dim shape: {output_dim}")
        else:
            if isinstance(output_dim, int):
                self.flat_dim = output_dim
            elif output_shape is not None and len(output_shape) == 1:
                self.flat_dim = output_shape[0]
            else:
                raise ValueError(
                    f"Vector output_dim must be int or length-1 tuple, got {output_dim}"
                )

        # Create decoder layers
        self.layers = nnx.List([])
        in_features = latent_dim
        for hidden_dim in self.hidden_dims:
            self.layers.append(nnx.Linear(in_features, hidden_dim, rngs=rngs))
            in_features = hidden_dim

        # Output layer
        self.output_layer = nnx.Linear(in_features, self.flat_dim, rngs=rngs)

    def __call__(self, z: jax.Array) -> jax.Array:
        """Decode latent code to output space.

        Args:
            z: Latent code

        Returns:
            Decoded output
        """
        # Pass through decoder layers
        h = z
        for layer in self.layers:
            h = nnx.relu(layer(h))

        # Get output
        output = self.output_layer(h)

        # Reshape to image if needed
        if self.is_image:
            batch_size = output.shape[0]
            if self.output_shape is None:
                raise ValueError("Image decoder output requires tuple dimensions")
            output = output.reshape(batch_size, *self.output_shape)

        return output


class LDMModel(DDPMModel):
    """Latent Diffusion Model implementation.

    This model combines a VAE for encoding/decoding with a diffusion model
    that operates in the latent space.

    Uses nested LatentDiffusionConfig with:
    - backbone: BackboneConfig (polymorphic) for the denoising network
    - noise_schedule: NoiseScheduleConfig for the diffusion schedule
    - encoder: EncoderConfig for encoding to latent space
    - decoder: DecoderConfig for decoding from latent space
    - latent_scale_factor: Scaling factor for latent codes

    Supports both 1D and 2D backbones:
    - UNet1D: Works with (batch, sequence, channels) format
    - UNet/DiT: Works with (batch, H, W, C) spatial format

    Flat latent codes from the MLP encoder are automatically reshaped to the
    appropriate format for the backbone.
    """

    def __init__(
        self,
        config: LatentDiffusionConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the Latent Diffusion Model.

        Args:
            config: LatentDiffusionConfig with nested configs for backbone,
                    noise_schedule, encoder, and decoder.
                    The backbone field accepts any BackboneConfig type and the
                    appropriate backbone is created based on backbone_type.
            rngs: Random number generators
        """
        # Store config and LDM-specific parameters
        self.original_input_dim = config.input_shape  # Store original for output_dim property
        self.latent_dim = config.encoder.latent_dim
        self.scale_factor = config.latent_scale_factor
        self.deterministic = False

        # Determine backbone type and compute latent spatial shape
        self._backbone_type = config.backbone.backbone_type
        self._uses_spatial_backbone = self._backbone_type not in ("unet_1d",)

        # Get expected channels from backbone config if using spatial backbone
        if self._uses_spatial_backbone and hasattr(config.backbone, "in_channels"):
            expected_channels = config.backbone.in_channels
        else:
            expected_channels = None

        self._latent_spatial_shape = self._compute_latent_spatial_shape(
            self.latent_dim, expected_channels
        )

        latent_input_shape = (
            self._latent_spatial_shape if self._uses_spatial_backbone else (self.latent_dim,)
        )

        # Create encoder and decoder from nested configs
        self.encoder = MLPEncoder(config=config.encoder, rngs=rngs)
        self.decoder = MLPDecoder(config=config.decoder, rngs=rngs)
        self.use_pretrained_vae = False

        # Initialize parent DDPM model - operates in latent space
        # The parent must validate against latent-space shapes, not the original image shape.
        super().__init__(replace(config, input_shape=latent_input_shape), rngs=rngs)

        # Override input_dim for latent space operations
        # For spatial backbones, use spatial shape; otherwise use flat
        if self._uses_spatial_backbone:
            self.input_dim = self._latent_spatial_shape
        else:
            self.input_dim = (self.latent_dim,)

    def set_view(self, deterministic: bool | None = None) -> None:
        """Update deterministic flag when creating a mode view with ``nnx.view``.

        Args:
            deterministic: When provided, sets whether forward passes run deterministically.
        """
        if deterministic is not None:
            self.deterministic = deterministic

    def _compute_latent_spatial_shape(
        self, latent_dim: int, expected_channels: int | None = None
    ) -> tuple[int, int, int]:
        """Compute spatial shape (H, W, C) for latent codes.

        For 2D backbones like UNet, we need to reshape flat latent codes
        to spatial format. This method finds suitable (H, W, C) dimensions
        such that H * W * C = latent_dim.

        Args:
            latent_dim: Total dimension of latent codes
            expected_channels: If provided, use this exact number of channels
                             (from backbone's in_channels)

        Returns:
            Tuple of (H, W, C) spatial dimensions
        """
        # If expected channels are specified, use them
        if expected_channels is not None and latent_dim % expected_channels == 0:
            remaining = latent_dim // expected_channels
            sqrt_remaining = int(math.sqrt(remaining))

            # Check for perfect square
            if sqrt_remaining * sqrt_remaining == remaining:
                return (sqrt_remaining, sqrt_remaining, expected_channels)

            # Try to find H, W factors that are close to square
            for h in range(sqrt_remaining, 0, -1):
                if remaining % h == 0:
                    w = remaining // h
                    if w <= h * 4:  # Allow aspect ratio up to 1:4
                        return (h, w, expected_channels)

        # Fallback: Try common channel counts
        for c in [4, 3, 2, 1]:
            if latent_dim % c == 0:
                remaining = latent_dim // c
                sqrt_remaining = int(math.sqrt(remaining))

                # Check for perfect square
                if sqrt_remaining * sqrt_remaining == remaining:
                    return (sqrt_remaining, sqrt_remaining, c)

                # Try to find H, W factors that are close to square
                for h in range(sqrt_remaining, 0, -1):
                    if remaining % h == 0:
                        w = remaining // h
                        # Prefer roughly square dimensions
                        if w <= h * 4:  # Allow aspect ratio up to 1:4
                            return (h, w, c)

        # Fallback: treat as 1D with single channel
        return (latent_dim, 1, 1)

    def _reshape_to_spatial(self, z: jax.Array) -> jax.Array:
        """Reshape flat latent codes to spatial format for 2D backbones.

        Args:
            z: Flat latent codes with shape (batch, latent_dim)

        Returns:
            Spatial latent codes with shape (batch, H, W, C)
        """
        batch_size = z.shape[0]
        return z.reshape(batch_size, *self._latent_spatial_shape)

    def _reshape_from_spatial(self, z: jax.Array) -> jax.Array:
        """Reshape spatial latent codes back to flat format.

        Args:
            z: Spatial latent codes with shape (batch, H, W, C)

        Returns:
            Flat latent codes with shape (batch, latent_dim)
        """
        batch_size = z.shape[0]
        return z.reshape(batch_size, -1)

    @property
    def output_dim(self):
        """Get output dimensions."""
        return self.original_input_dim

    def encode(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Encode input to latent space.

        Args:
            x: Input tensor

        Returns:
            Tuple of (latent_code, posterior_params)
        """
        if self.use_pretrained_vae:
            raise NotImplementedError("Pre-trained VAE encoding not implemented")

        mean, logvar = self.encoder(x)
        return mean, logvar

    def decode(self, z: jax.Array) -> jax.Array:
        """Decode latent code to output space.

        Args:
            z: Latent code

        Returns:
            Decoded output
        """
        if self.use_pretrained_vae:
            raise NotImplementedError("Pre-trained VAE decoding not implemented")

        return self.decoder(z)

    def reparameterize(self, mean: jax.Array, logvar: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Reparameterization trick.

        Args:
            mean: Mean of the latent distribution
            logvar: Log variance of the latent distribution
            rngs: Random number generators

        Returns:
            Sampled latent code
        """
        std = jnp.exp(0.5 * logvar)
        eps = jax.random.normal(stream_key(rngs, self.rng_collection), mean.shape)
        return mean + eps * std

    def denoise(self, x: jax.Array, t: jax.Array) -> jax.Array:
        """Predict noise from noisy input using the backbone.

        Handles reshaping between flat and spatial formats as needed
        by the backbone type.

        Args:
            x: Noisy input (flat format: batch, latent_dim)
            t: Timestep indices

        Returns:
            Predicted noise (same shape as input)
        """
        if self._uses_spatial_backbone:
            # Reshape to spatial format for 2D backbone
            x_spatial = self._reshape_to_spatial(x)
            noise_pred_spatial = self.backbone(x_spatial, t)
            # Reshape back to flat format
            return self._reshape_from_spatial(noise_pred_spatial)
        else:
            # For 1D backbone, pass through directly
            return self.backbone(x, t)

    def _forward_with_timesteps(
        self,
        x: jax.Array,
        t: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """Run latent forward diffusion and return ``(outputs, timesteps)``."""
        # Encode to latent space
        mean, logvar = self.encode(x)
        if self.deterministic:
            z = mean * self.scale_factor
            if t is None:
                t = jnp.zeros((x.shape[0],), dtype=jnp.int32)
            noise = jnp.zeros_like(z)
            z_noisy = self.q_sample(z, t, noise=noise)
        else:
            active_rngs = cast(nnx.Rngs, rngs)
            z = self.reparameterize(mean, logvar, rngs=active_rngs) * self.scale_factor
            if t is None:
                batch_size = x.shape[0]
                t = jax.random.randint(
                    stream_key(active_rngs, TIMESTEP_STREAM), (batch_size,), 0, self.noise_steps
                )
            z_noisy, noise = self.forward_diffusion(z, t, rngs=active_rngs)

        # Predict target quantity in latent space (epsilon, x0, or v per prediction_type)
        predicted = self.denoise(z_noisy, t)

        # Recover clean latent prediction according to self.prediction_type and decode
        z_recon, _ = self.noise_schedule.convert_predictions(
            predicted, z_noisy, t, prediction_type=self.prediction_type
        )
        x_recon = self.decode(z_recon / self.scale_factor)

        outputs = {
            "reconstructed": x_recon,
            "mean": mean,
            "log_var": logvar,
            "latent": z,
            "noisy_latent": z_noisy,
            "predicted_noise": predicted,
            "true_noise": noise,
        }
        return outputs, t

    def __call__(
        self,
        x: jax.Array,
        t: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        """Forward pass through the model.

        Args:
            x: Input images
            t: Timesteps (optional)
            rngs: Random number generators

        Returns:
            Dictionary with model outputs
        """
        outputs, _ = self._forward_with_timesteps(x, t, rngs=rngs)
        return outputs

    def sample(  # noqa: PLR0913  # mirrors DDPMModel.sample scheduler/steps/eta + return_trajectory
        self,
        n_samples: int,
        *,
        rngs: nnx.Rngs,
        scheduler: str = "ddpm",
        steps: int | None = None,
        eta: float = 0.0,
        return_trajectory: bool = False,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array | list[jax.Array]:
        """Sample from the model in latent space via :class:`DiffusionSampler`.

        Reuses the same stochastic :class:`DDPMStep` and strided :class:`DDIMStep`
        samplers as :class:`DDPMModel`, then decodes the resulting latent(s) to data space.

        Args:
            n_samples: Number of samples to generate
            rngs: Call-time random number generators
            scheduler: ``"ddpm"`` for stochastic ancestral sampling or ``"ddim"`` for strided DDIM
            steps: Number of reverse sampling steps (defaults to ``self.noise_steps``)
            eta: DDIM stochasticity parameter (ignored for ``"ddpm"``)
            return_trajectory: If True, return decoded states along the trajectory
            x0_projection: Optional call-time clean-estimate projection overriding config

        Returns:
            Generated samples (decoded to image space) or list of decoded trajectory states

        Raises:
            ValueError: If ``scheduler`` is neither ``"ddpm"`` nor ``"ddim"``.
        """
        if scheduler not in ("ddpm", "ddim"):
            raise ValueError(f"Unknown scheduler: {scheduler}")
        latent_shape = (
            self._latent_spatial_shape if self._uses_spatial_backbone else (self.latent_dim,)
        )
        key, init_key = jax.random.split(stream_key(rngs, self.rng_collection))
        z_init = sample_batch_normal(
            init_key, (n_samples, *latent_shape), dtype=self.alphas_cumprod.dtype
        )
        num_steps = self.noise_steps if steps is None else steps
        active_projection = self.config.x0_projection if x0_projection is None else x0_projection

        if return_trajectory:
            latents_seq = run_in_inference_mode(
                _draw_latent_samples,
                self,
                z_init,
                key,
                scheduler=scheduler,
                num_steps=num_steps,
                eta=eta,
                return_trajectory=True,
                x0_projection=active_projection,
            )
            return [
                self.decode(
                    (self._reshape_from_spatial(z_step) if self._uses_spatial_backbone else z_step)
                    / self.scale_factor
                )
                for z_step in latents_seq
            ]

        z_final = run_in_inference_mode(
            _draw_latent_samples,
            self,
            z_init,
            key,
            scheduler=scheduler,
            num_steps=num_steps,
            eta=eta,
            return_trajectory=False,
            x0_projection=active_projection,
        )
        if self._uses_spatial_backbone:
            z_final = self._reshape_from_spatial(z_final)
        return self.decode(z_final / self.scale_factor)

    def loss(
        self, x: jax.Array, t: jax.Array | None = None, *, rngs: nnx.Rngs | None = None
    ) -> jax.Array:
        """Compute LDM loss honoring ``prediction_type`` and ``snr_gamma``.

        Args:
            x: Input images
            t: Timesteps (optional)
            rngs: Random number generators

        Returns:
            Loss value
        """
        outputs, timesteps = self._forward_with_timesteps(x, t, rngs=rngs)

        # Diffusion loss in latent space using base target parameterization and Min-SNR-gamma
        target = self._target_for_prediction_type(
            outputs["latent"],
            outputs["true_noise"],
            timesteps,
        )
        diffusion_loss = self._reduce_diffusion_loss(
            outputs["predicted_noise"],
            target,
            timesteps,
            None,
        )

        # KL divergence loss
        kl_loss = -0.5 * jnp.mean(
            1 + outputs["log_var"] - outputs["mean"] ** 2 - jnp.exp(outputs["log_var"])
        )

        # Total loss
        kl_weight = 1e-6  # Small weight for KL loss
        return diffusion_loss + kl_weight * kl_loss


def _draw_latent_samples(  # noqa: PLR0913  # compiled latent sampler inputs + DDPM/DDIM options
    model: LDMModel,
    z_init: jax.Array,
    key: jax.Array,
    *,
    scheduler: str = "ddpm",
    num_steps: int,
    eta: float = 0.0,
    return_trajectory: bool = False,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Run the compiled latent reverse diffusion scan through :class:`DiffusionSampler`."""

    def inference_fn(
        xt: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: object | None = None,
    ) -> jax.Array:
        del conditioning
        return model.backbone(xt, timesteps)

    if scheduler == "ddpm":
        spacing = "leading" if num_steps == model.noise_schedule.num_timesteps else "linspace"
        stepper: DDPMStep | DDIMStep = DDPMStep(
            noise_schedule=model.noise_schedule,
            prediction_type=model.prediction_type,
            x0_projection=x0_projection,
        )
    else:
        spacing = model._ddim_spacing()
        stepper = DDIMStep(
            noise_schedule=model.noise_schedule,
            eta=eta,
            prediction_type=model.prediction_type,
            x0_projection=x0_projection,
        )

    sampler = DiffusionSampler(
        time_schedule=DiscreteTimeSchedule(
            num_train_timesteps=model.noise_schedule.num_timesteps, spacing=spacing
        ),
        stepper=stepper,
        num_steps=num_steps,
        store_trajectory=return_trajectory,
    )
    final_step, trajectory = sampler(inference_fn, z_init, key=key)
    if return_trajectory and trajectory is not None:
        return trajectory.xt[1:]
    return final_step.xt
