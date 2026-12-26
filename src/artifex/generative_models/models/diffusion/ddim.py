"""DDIM (Denoising Diffusion Implicit Models) implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import DDIMConfig
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.sampling.diffusion import (
    convert_discrete_prediction,
    discrete_timesteps,
    TimestepSpacing,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector
from artifex.generative_models.extensions.base.constraints import PotentialGuidanceExtension
from artifex.generative_models.models.diffusion.ddpm import DDPMModel


class DDIMModel(DDPMModel):
    """DDIM (Denoising Diffusion Implicit Models) implementation.

    This model implements deterministic sampling from diffusion models
    as described in the DDIM paper by Song et al. DDIM enables faster
    sampling with fewer steps while maintaining high quality.

    Uses nested DDIMConfig with:
    - backbone: BackboneConfig (polymorphic) for the denoising network
    - noise_schedule: NoiseScheduleConfig for the diffusion schedule
    - eta: Stochasticity parameter (0=deterministic, 1=DDPM)
    - num_inference_steps: Number of sampling steps
    - skip_type: Timestep skip strategy
    """

    def __init__(
        self,
        config: DDIMConfig,
        *,
        rngs: nnx.Rngs,
        backbone: nnx.Module | None = None,
    ):
        """Initialize the DDIM model.

        Args:
            config: DDIMConfig with nested backbone and noise_schedule configs.
                    The backbone field accepts any BackboneConfig type and the
                    appropriate backbone is created based on backbone_type when
                    ``backbone`` is omitted.
            rngs: Random number generators
            backbone: Optional pre-built ``nnx.Module`` denoiser overriding ``create_backbone``.
        """
        # Initialize parent DDPM model
        super().__init__(config, rngs=rngs, backbone=backbone)

        # DDIM-specific parameters from config
        self.eta: float = float(config.eta)  # 0 = deterministic, 1 = stochastic (DDPM)
        self.ddim_steps: int = int(config.num_inference_steps)
        self.skip_type = config.skip_type  # "uniform" or "quadratic"

    def _ddim_spacing(self) -> TimestepSpacing:
        """Map ``skip_type`` to the shared :func:`discrete_timesteps` spacing rule."""
        if self.skip_type == "uniform":
            return "linspace"
        if self.skip_type == "quadratic":
            return "quadratic"
        raise ValueError(f"Unknown skip_type: {self.skip_type}")

    def get_ddim_timesteps(self, ddim_steps: int) -> jax.Array:
        """Get timesteps for DDIM sampling via :func:`discrete_timesteps`.

        Args:
            ddim_steps: Number of DDIM sampling steps

        Returns:
            Array of timesteps for DDIM sampling
        """
        return discrete_timesteps(self.noise_steps, ddim_steps, spacing=self._ddim_spacing())

    def ddim_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        t_prev: jax.Array,
        predicted_noise: jax.Array,
        eta: float | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Perform a single DDIM sampling step.

        Args:
            x_t: Current sample at timestep t
            t: Current timestep
            t_prev: Previous timestep (``-1`` denotes the clean terminal state)
            predicted_noise: Raw model prediction (epsilon, x_0, or v per ``prediction_type``)
            eta: DDIM interpolation parameter (0=deterministic, 1=DDPM)
            rngs: Call-time RNG streams (required when ``eta > 0``; unused when ``eta == 0``)
            x0_projection: Optional runtime clean-estimate projector overriding
                ``self.config.x0_projection``

        Returns:
            Sample at timestep t_prev
        """
        eta_value = self.eta if eta is None else eta
        return self._ddim_step(
            x_t,
            t,
            t_prev,
            predicted_noise,
            eta=eta_value,
            rngs=rngs,
            x0_projection=x0_projection,
        )

    # PLR0913: the count every model's sample takes, then the options of strided DDIM sampling.
    def sample(  # noqa: PLR0913
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs,
        shape: tuple[int, ...] | None = None,
        scheduler: str = "ddim",
        steps: int | None = None,
        eta: float | None = None,
        conditioning: Any | None = None,
        guidance: ClassifierFreeGuidance | None = None,
        potential_guidance: PotentialGuidanceExtension | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Draw samples with DDIM (the default) or with DDPM's ancestral sampler.

        Args:
            n_samples: Number of samples to draw
            rngs: Call-time RNG streams
            shape: Shape of one sample (the configured input shape if None)
            scheduler: ``"ddim"`` for DDIM over the configured ``skip_type`` levels, or
                ``"ddpm"`` for the ancestral sampler, one step per timestep
            steps: Number of sampling steps (defaults to ``self.ddim_steps`` for ``"ddim"``
                or ``self.noise_steps`` for ``"ddpm"`` when ``None``)
            eta: DDIM stochasticity (the configured ``eta`` if None); the ancestral sampler
                does not read it
            conditioning: Optional conditioning of every step, one entry per sample
            guidance: Optional classifier-free guidance towards ``conditioning``; traced, so a
                new scale compiles nothing
            potential_guidance: Optional guidance by the gradient of a log-potential, in both
                samplers (see ``DiffusionModel.prediction``), whose ``post_process_sample``
                then runs once on the samples
            x0_projection: Optional runtime :class:`CleanEstimateProjector` or declarative
                projection config overriding ``self.config.x0_projection`` for this draw

        Returns:
            Samples of shape ``(n_samples, *shape)``
        """
        return super().sample(
            n_samples,
            rngs=rngs,
            shape=shape,
            scheduler=scheduler,
            steps=self.ddim_steps if (steps is None and scheduler == "ddim") else steps,
            eta=self.eta if eta is None else eta,
            conditioning=conditioning,
            guidance=guidance,
            potential_guidance=potential_guidance,
            x0_projection=x0_projection,
        )

    def ddim_reverse(self, x0: jax.Array, ddim_steps: int) -> jax.Array:
        """DDIM reverse process (encoding) from x_0 to noise.

        This is useful for image editing applications where you want to
        encode a real image into the noise space and then decode it.

        Args:
            x0: Clean image to encode
            ddim_steps: Number of DDIM steps

        Returns:
            Encoded noise
        """
        timesteps = jnp.flip(self.get_ddim_timesteps(ddim_steps))
        if timesteps.shape[0] <= 1:
            return x0

        return run_in_inference_mode(_encode_with_ddim, self, x0, timesteps)

    def _ddim_reverse_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        t_next: jax.Array,
        predicted_noise: jax.Array,
    ) -> jax.Array:
        """Reverse DDIM step for encoding."""
        sqrt_alpha_t_next = self._extract_into_tensor(self.sqrt_alphas_cumprod, t_next, x_t.shape)
        sqrt_one_minus_alpha_t_next = self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t_next, x_t.shape
        )
        pred_x0, pred_eps = convert_discrete_prediction(
            predicted_noise,
            x_t,
            t,
            self.noise_schedule,
            prediction_type=self.prediction_type,
            x0_projection=self.config.x0_projection,
        )
        return sqrt_alpha_t_next * pred_x0 + sqrt_one_minus_alpha_t_next * pred_eps


def _encode_with_ddim(model: DDIMModel, x: jax.Array, levels: jax.Array) -> jax.Array:
    """Take clean ``x`` up through the increasing noise ``levels`` with reversed DDIM steps."""
    n_samples = x.shape[0]

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def step(
        carry: tuple[DDIMModel, jax.Array], pair: tuple[jax.Array, jax.Array]
    ) -> tuple[DDIMModel, jax.Array]:
        model, x = carry
        timesteps, later = (jnp.full((n_samples,), level, dtype=jnp.int32) for level in pair)
        prediction = model.prediction(x, timesteps)
        return model, model._ddim_reverse_step(x, timesteps, later, prediction)

    return step((model, x), (levels[:-1], levels[1:]))[1]
