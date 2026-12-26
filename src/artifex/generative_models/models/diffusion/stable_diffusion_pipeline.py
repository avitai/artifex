"""Stable Diffusion Pipeline implementation.

Composes :class:`StableDiffusionModel` with the shared :class:`DiffusionSampler`
and :class:`ClassifierFreeGuidance` so text-to-image generation runs inside a
single compiled ``jax.lax.scan`` without duplicating noise schedule or stepping logic.
"""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import SAMPLE_STREAM, stream_key

from artifex.generative_models.core.configuration import (
    CleanEstimateProjection,
    StableDiffusionConfig,
)
from artifex.generative_models.core.sampling.diffusion import (
    DDPMStep,
    DiffusionSampler,
    DiscreteTimeSchedule,
    make_cfg_inference_fn,
    sample_batch_normal,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector
from artifex.generative_models.models.diffusion.stable_diffusion import StableDiffusionModel


def _draw_stable_diffusion_latents(  # noqa: PLR0913  # compiled loop inputs + sampling options
    model: StableDiffusionModel,
    initial_latents: jax.Array,
    key: jax.Array,
    text_embeddings: jax.Array,
    uncond_embeddings: jax.Array | None,
    guidance_scale: jax.Array,
    *,
    num_inference_steps: int,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Run the compiled reverse diffusion loop in latent space."""
    active_projection = model.config.x0_projection if x0_projection is None else x0_projection

    def base_inference(
        xt: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None = None,
    ) -> jax.Array:
        return model.unet(xt, timesteps, conditioning=conditioning)

    inference_fn = base_inference
    if uncond_embeddings is not None:
        guidance = ClassifierFreeGuidance(
            unconditional_conditioning=uncond_embeddings,
            scale=guidance_scale,
        )
        inference_fn = make_cfg_inference_fn(base_inference, guidance)

    sampler = DiffusionSampler(
        time_schedule=DiscreteTimeSchedule(
            num_train_timesteps=model.noise_schedule.num_timesteps,
            spacing="leading",
        ),
        stepper=DDPMStep(
            noise_schedule=model.noise_schedule,
            prediction_type="epsilon",
            x0_projection=active_projection,
        ),
        num_steps=num_inference_steps,
    )
    final_step, _ = sampler(
        inference_fn,
        initial_latents,
        key=key,
        conditioning=text_embeddings,
    )
    return final_step.xt


class StableDiffusionPipeline(nnx.Module):
    """Stable Diffusion Pipeline.

    Wraps :class:`StableDiffusionModel` and delegates text-to-image sampling to
    the shared :class:`DiffusionSampler` and :class:`ClassifierFreeGuidance`.
    """

    def __init__(self, config: StableDiffusionConfig, *, rngs: nnx.Rngs):
        """Initialize Stable Diffusion Pipeline.

        Args:
            config: StableDiffusionConfig with nested configs for all components.
            rngs: Random number generators.
        """
        super().__init__()
        self.config = config
        self.model = StableDiffusionModel(config, rngs=rngs)
        self.noise_schedule = self.model.noise_schedule
        self.default_guidance_scale = config.guidance_scale
        self.default_num_inference_steps = 50
        self.vae_scaling_factor = config.latent_scale_factor

    def encode_text(
        self, token_ids: jax.Array, attention_mask: jax.Array | None = None
    ) -> jax.Array:
        """Encode text tokens to embeddings."""
        return self.model.encode_text(token_ids, attention_mask=attention_mask)

    def encode_image(self, images: jax.Array) -> jax.Array:
        """Encode images to scaled latent representations."""
        mean, _ = self.model.encode_image(images)
        return mean * self.vae_scaling_factor

    def decode_latents(self, latents: jax.Array) -> jax.Array:
        """Decode scaled latent representations to images in ``[0, 1]``."""
        unscaled_latents = latents / self.vae_scaling_factor
        images = self.model.decode_latent(unscaled_latents)
        return jnp.clip(images, 0.0, 1.0)

    def generate_from_text(  # noqa: PLR0913  # standard text-to-image generation options
        self,
        token_ids: jax.Array,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        height: int = 512,
        width: int = 512,
        *,
        rngs: nnx.Rngs,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Generate images from text prompts using the shared diffusion sampler.

        Args:
            token_ids: Text token IDs ``[batch_size, seq_len]``.
            num_inference_steps: Number of denoising steps.
            guidance_scale: Classifier-free guidance scale.
            height: Output image height.
            width: Output image width.
            rngs: Call-time random number generators.
            x0_projection: Optional runtime clean-estimate projector overriding
                ``config.x0_projection``.

        Returns:
            Generated images ``[batch_size, height, width, 3]``.
        """
        steps = (
            self.default_num_inference_steps if num_inference_steps is None else num_inference_steps
        )
        resolved_guidance = (
            self.default_guidance_scale if guidance_scale is None else guidance_scale
        )
        batch_size = token_ids.shape[0]
        text_embeddings = self.encode_text(token_ids)
        uncond_embeddings: jax.Array | None = None
        if resolved_guidance > 1.0:
            uncond_embeddings = self.encode_text(jnp.zeros_like(token_ids))

        latent_shape = (batch_size, height // 8, width // 8, self.model.latent_channels)
        key, init_key = jax.random.split(stream_key(rngs, SAMPLE_STREAM))
        initial_latents = sample_batch_normal(init_key, latent_shape)
        scale_arr = jnp.asarray(resolved_guidance, dtype=initial_latents.dtype)

        latents = run_in_inference_mode(
            _draw_stable_diffusion_latents,
            self.model,
            initial_latents,
            key,
            text_embeddings,
            uncond_embeddings,
            scale_arr,
            num_inference_steps=steps,
            x0_projection=x0_projection,
        )
        return self.decode_latents(latents)

    def train_step(
        self,
        batch: dict[str, jax.Array],
        *,
        rngs: nnx.Rngs,
    ) -> dict[str, jax.Array]:
        """Perform a single training step by delegating to the underlying model."""
        return self.model.train_step(
            images=batch["images"],
            text_tokens=batch["token_ids"],
            rngs=rngs,
        )

    def train(self) -> None:
        """Set pipeline to training mode."""
        self.model.text_encoder.train()
        self.model.unet.train()
        self.model.encoder.train()
        self.model.decoder.train()

    def eval(self) -> None:
        """Set pipeline to evaluation mode."""
        self.model.text_encoder.eval()
        self.model.unet.eval()
        self.model.encoder.eval()
        self.model.decoder.eval()

    @property
    def encoder(self):
        """Access to image encoder."""
        return self.model.encoder

    @property
    def decoder(self):
        """Access to image decoder."""
        return self.model.decoder

    @property
    def text_encoder(self):
        """Access to text encoder."""
        return self.model.text_encoder

    @property
    def unet(self):
        """Access to UNet."""
        return self.model.unet
