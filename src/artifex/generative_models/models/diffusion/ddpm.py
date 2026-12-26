"""DDPM (Denoising Diffusion Probabilistic Models) implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import NOISE_STREAM, stream_key

from artifex.generative_models.core.configuration import DDPMConfig
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.sampling.diffusion import (
    convert_discrete_prediction,
    DDIMStep,
    DiffusionSampler,
    DiffusionStep,
    DiscreteTimeSchedule,
    sample_batch_normal,
    StepInfo,
    TimestepSpacing,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector
from artifex.generative_models.extensions.base.constraints import PotentialGuidanceExtension
from artifex.generative_models.models.diffusion.base import _draw_ancestrally, DiffusionModel


class DDPMModel(DiffusionModel):
    """DDPM (Denoising Diffusion Probabilistic Models) implementation.

    This model implements the denoising diffusion probabilistic model
    as described in the DDPM paper by Ho et al.

    Uses nested DDPMConfig with:
    - backbone: BackboneConfig (polymorphic) for the denoising network
    - noise_schedule: NoiseScheduleConfig for the diffusion schedule
    - loss_type: Loss function type (mse, l1, huber)
    - x0_projection: Projection of the clean-signal estimate while sampling

    Backbone type is determined by config.backbone.backbone_type discriminator.
    """

    def __init__(
        self,
        config: DDPMConfig,
        *,
        rngs: nnx.Rngs,
        backbone: nnx.Module | None = None,
    ):
        """Initialize the DDPM model.

        Args:
            config: DDPMConfig with nested backbone and noise_schedule configs.
                    The backbone field accepts any BackboneConfig type and the
                    appropriate backbone is created based on backbone_type when
                    ``backbone`` is omitted.
            rngs: Random number generators
            backbone: Optional pre-built ``nnx.Module`` denoiser overriding ``create_backbone``.
        """
        # Store DDPM-specific parameters
        self.loss_type = config.loss_type

        # Store input shape from config using the public HWC image convention.
        self.input_dim = config.input_shape
        if len(config.input_shape) > 0:
            self.in_channels = config.input_shape[-1]
        else:
            self.in_channels = 1

        if (
            config.backbone is not None
            and len(config.input_shape) == 3
            and hasattr(config.backbone, "in_channels")
        ):
            expected_channels = config.input_shape[-1]
            backbone_channels = config.backbone.in_channels
            if backbone_channels != expected_channels:
                raise ValueError(
                    "DDPMConfig.input_shape must use the public HWC convention "
                    "and match the backbone channel count; expected "
                    f"last-dimension channel count {expected_channels}, got "
                    f"backbone.in_channels={backbone_channels}"
                )

        # Store noise schedule parameters for convenience
        self.noise_steps = config.noise_schedule.num_timesteps
        self.beta_start = config.noise_schedule.beta_start
        self.beta_end = config.noise_schedule.beta_end
        self.beta_schedule = config.noise_schedule.schedule_type

        # Initialize parent class - handles backbone and noise schedule
        super().__init__(config, rngs=rngs, backbone=backbone)

    def forward_diffusion(
        self,
        x: jax.Array,
        t: jax.Array,
        *,
        rngs: nnx.Rngs,
    ) -> tuple[jax.Array, jax.Array]:
        """Forward diffusion process q(x_t | x_0).

        Args:
            x: Input data tensor
            t: Timestep indices
            rngs: Call-time random number generators

        Returns:
            Tuple of (noisy_x, noise)
        """
        noise_key = stream_key(rngs, NOISE_STREAM)
        noise = jax.random.normal(noise_key, x.shape)

        # Apply noise according to schedule
        noisy_x = self.q_sample(x, t, noise)

        return noisy_x, noise

    def denoise_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        predicted_noise: jax.Array,
        *,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Perform a single denoising step: x_{t-1} = f(x_t, t, noise).

        Args:
            x_t: Noisy input at timestep t
            t: Current timestep indices
            predicted_noise: Predicted noise from the model
            x0_projection: Optional runtime clean-estimate projector overriding
                ``self.config.x0_projection``.

        Returns:
            Denoised x_{t-1}
        """
        active_projection = self.config.x0_projection if x0_projection is None else x0_projection
        pred_x0, _ = convert_discrete_prediction(
            predicted_noise,
            x_t,
            t,
            self.noise_schedule,
            prediction_type=self.prediction_type,
            x0_projection=active_projection,
        )

        # Get posterior parameters
        posterior_mean, _, _ = self.q_posterior_mean_variance(pred_x0, x_t, t)

        # Return posterior mean (deterministic step)
        return posterior_mean

    # PLR0913: the count every model's sample takes, then the options of strided DDIM sampling.
    def sample(  # noqa: PLR0913
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs,
        shape: tuple[int, ...] | None = None,
        scheduler: str = "ddpm",
        steps: int | None = None,
        eta: float = 0.0,
        conditioning: Any | None = None,
        guidance: ClassifierFreeGuidance | None = None,
        potential_guidance: PotentialGuidanceExtension | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Draw samples with DDPM's ancestral sampler or with strided DDIM.

        Args:
            n_samples: Number of samples to draw
            rngs: Call-time RNG streams
            shape: Shape of one sample (the configured input shape if None)
            scheduler: ``"ddpm"`` for the ancestral sampler, one step per timestep, or
                ``"ddim"`` for strided DDIM
            steps: Number of reverse sampling steps (defaults to ``self.noise_steps``
                when ``None``) for both ``"ddpm"`` and ``"ddim"``
            eta: DDIM stochasticity, 0 for deterministic steps and 1 for DDPM's variance;
                the ancestral sampler does not read it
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

        Raises:
            ValueError: If ``scheduler`` is neither ``"ddpm"`` nor ``"ddim"``
        """
        if scheduler not in ("ddpm", "ddim"):
            raise ValueError(f"Unknown scheduler: {scheduler}")
        sample_shape = self._get_sample_shape() if shape is None else shape
        key, init_key = jax.random.split(stream_key(rngs, self.rng_collection))
        noise = sample_batch_normal(
            init_key, (n_samples, *sample_shape), dtype=self.alphas_cumprod.dtype
        )
        num_steps = self.noise_steps if steps is None else steps
        prediction_arguments = {"conditioning": conditioning, "guidance": guidance}
        if scheduler == "ddpm":
            return run_in_inference_mode(
                _draw_ancestrally,
                self,
                noise,
                key,
                prediction_arguments,
                num_steps=num_steps,
                potential_guidance=potential_guidance,
                x0_projection=x0_projection,
            )
        return run_in_inference_mode(
            draw_with_ddim,
            self,
            noise,
            key,
            prediction_arguments,
            num_steps=num_steps,
            spacing=self._ddim_spacing(),
            potential_guidance=potential_guidance,
            eta=eta,
            x0_projection=x0_projection,
        )

    def _ddim_spacing(self) -> TimestepSpacing:
        """Return the timestep spacing strategy used by DDIM draws."""
        return "linspace"

    def _get_sample_shape(self) -> tuple[int, ...]:
        """Get the shape for sampling.

        Returns:
            Shape tuple for samples
        """
        if self.input_dim is not None:
            if isinstance(self.input_dim, (tuple, list)):
                return tuple(self.input_dim)
            else:
                raise ValueError(f"Cannot determine sample shape from input_dim: {self.input_dim}")
        else:
            # Default fallback
            return (32, 32, 3)

    def _ddim_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        t_prev: jax.Array,
        predicted_noise: jax.Array,
        eta: float = 0.0,
        *,
        rngs: nnx.Rngs | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Single DDIM step via the public :class:`DDIMStep` protocol."""
        if eta > 0.0:
            if rngs is None:
                raise TypeError("_ddim_step requires call-time rngs when eta > 0.0")
            step_key: jax.Array | None = stream_key(rngs, self.rng_collection)
        else:
            step_key = None
        active_projection = self.config.x0_projection if x0_projection is None else x0_projection
        stepper = DDIMStep(
            noise_schedule=self.noise_schedule,
            eta=eta,
            prediction_type=self.prediction_type,
            x0_projection=active_projection,
        )
        info = StepInfo(
            step=jnp.int32(0),
            time=jnp.asarray(t, dtype=jnp.int32),
            next_time=jnp.asarray(t_prev, dtype=jnp.int32),
            key=step_key,
        )
        next_info = StepInfo(
            step=jnp.int32(1),
            time=jnp.asarray(t_prev, dtype=jnp.int32),
            next_time=jnp.asarray(t_prev, dtype=jnp.int32),
            key=step_key,
        )
        step_state = DiffusionStep(xt=x_t, step_info=info)
        if eta > 0.0:
            return stepper.update(predicted_noise, step_state, next_info).xt
        return stepper.finalize(predicted_noise, step_state, next_info).xt

    def __call__(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass through the DDPM model."""
        return super().__call__(x, timesteps, conditioning=conditioning, **kwargs)


def draw_with_ddim(  # noqa: PLR0913  # the traced arrays of sample, then its options
    model: DDPMModel,
    x: jax.Array,
    key: jax.Array,
    prediction_arguments: dict[str, Any],
    *,
    num_steps: int,
    spacing: TimestepSpacing = "linspace",
    potential_guidance: PotentialGuidanceExtension | None = None,
    eta: float = 0.0,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Take ``x`` through a decreasing DDIM chain using :class:`DiffusionSampler`."""
    active_projection = model.config.x0_projection if x0_projection is None else x0_projection
    guidance = prediction_arguments["guidance"]
    conditioning = prediction_arguments["conditioning"]

    def inference_fn(
        xt: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None = None,
    ) -> jax.Array:
        return model.prediction(
            xt,
            timesteps,
            conditioning=conditioning,
            guidance=guidance,
            potential_guidance=potential_guidance,
        )

    sampler = DiffusionSampler(
        time_schedule=DiscreteTimeSchedule(
            num_train_timesteps=model.noise_schedule.num_timesteps,
            spacing=spacing,
        ),
        stepper=DDIMStep(
            noise_schedule=model.noise_schedule,
            eta=eta,
            prediction_type=model.prediction_type,
            x0_projection=active_projection,
        ),
        num_steps=num_steps,
    )
    final_step, _ = sampler(inference_fn, x, key=key, conditioning=conditioning)
    samples = final_step.xt
    if potential_guidance is None:
        return samples
    return potential_guidance.post_process_sample(samples, {})
