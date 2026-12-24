"""DDPM (Denoising Diffusion Probabilistic Models) implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import safe_divide, safe_sqrt
from substrax.rng import stream_key

from artifex.generative_models.core.base import require_rngs
from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration import DDPMConfig
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector
from artifex.generative_models.extensions.base.constraints import PotentialGuidanceExtension
from artifex.generative_models.models.diffusion.base import DiffusionModel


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
        rngs: nnx.Rngs | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Forward diffusion process q(x_t | x_0).

        Args:
            x: Input data tensor
            t: Timestep indices
            rngs: Call-time random number generators

        Returns:
            Tuple of (noisy_x, noise)
        """
        noise_key = stream_key(require_rngs(rngs, "DDPMModel.forward_diffusion"), "noise")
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
        pred_x0, _ = self._sampling_predictions(
            predicted_noise, x_t, t, x0_projection=x0_projection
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
        rngs: nnx.Rngs | None = None,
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
            rngs: Optional RNG streams overriding the model-owned RNGs
            shape: Shape of one sample (the configured input shape if None)
            scheduler: ``"ddpm"`` for the ancestral sampler, one step per timestep, or
                ``"ddim"`` for strided DDIM
            steps: Number of DDIM steps (every timestep if None); the ancestral sampler
                does not read it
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
        if scheduler == "ddpm":
            return super().sample(
                n_samples,
                rngs=rngs,
                shape=shape,
                conditioning=conditioning,
                guidance=guidance,
                potential_guidance=potential_guidance,
                x0_projection=x0_projection,
            )
        if scheduler != "ddim":
            raise ValueError(f"Unknown scheduler: {scheduler}")
        sample_shape = self._get_sample_shape() if shape is None else shape
        active_rngs = require_rngs(rngs, "DDPMModel.sample")
        key, init_key = jax.random.split(stream_key(active_rngs, "sample"))
        noise = jax.random.normal(init_key, (n_samples, *sample_shape))
        levels = self._ddim_levels(self.noise_steps if steps is None else steps)
        prediction_arguments = {"conditioning": conditioning, "guidance": guidance}
        return run_in_inference_mode(
            draw_with_ddim,
            self,
            noise,
            key,
            levels,
            prediction_arguments,
            potential_guidance=potential_guidance,
            eta=eta,
            x0_projection=x0_projection,
        )

    def _ddim_levels(self, steps: int) -> jax.Array:
        """The ``steps`` noise levels of a DDIM draw, evenly spaced and decreasing."""
        return jnp.linspace(self.noise_steps - 1, 0, steps, dtype=jnp.int32)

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

    def _prev_step_schedule_terms(
        self,
        t_prev: jax.Array,
        broadcast_shape: tuple[int, ...],
        dtype: jnp.dtype,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Extract ``(alpha, 1 - alpha, sqrt(alpha))`` at ``t_prev`` with ``t_prev < 0`` clean."""
        t_prev_arr = jnp.asarray(t_prev, dtype=jnp.int32)
        clamped = jnp.maximum(t_prev_arr, 0)
        alpha_prev = self._extract_into_tensor(self.alphas_cumprod, clamped, broadcast_shape)
        one_minus_prev = self._extract_into_tensor(
            self.one_minus_alphas_cumprod, clamped, broadcast_shape
        )
        sqrt_alpha_prev = self._extract_into_tensor(
            self.sqrt_alphas_cumprod, clamped, broadcast_shape
        )
        terminal_mask = expand_dims_to_match(t_prev_arr < 0, len(broadcast_shape))
        ones = jnp.ones(broadcast_shape, dtype=dtype)
        zeros = jnp.zeros(broadcast_shape, dtype=dtype)
        return (
            jnp.where(terminal_mask, ones, alpha_prev),
            jnp.where(terminal_mask, zeros, one_minus_prev),
            jnp.where(terminal_mask, ones, sqrt_alpha_prev),
        )

    def _ddim_step_from_key(  # noqa: PLR0913  # mirrors DDIM step args + x0_projection
        self,
        x_t: jax.Array,
        step_pair: tuple[jax.Array, jax.Array],
        model_output: jax.Array,
        *,
        eta: float,
        step_key: jax.Array | None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Execute one singularity-safe DDIM transition using an explicit step PRNG key."""
        t, t_prev = step_pair
        pred_x0, pred_eps = self._sampling_predictions(
            model_output, x_t, t, x0_projection=x0_projection
        )

        if eta == 0.0:
            t_prev_arr = jnp.asarray(t_prev, dtype=jnp.int32)
            clamped = jnp.maximum(t_prev_arr, 0)
            sqrt_alpha_prev = self._extract_into_tensor(
                self.sqrt_alphas_cumprod, clamped, x_t.shape
            )
            sqrt_one_minus_prev = self._extract_into_tensor(
                self.sqrt_one_minus_alphas_cumprod, clamped, x_t.shape
            )
            terminal_mask = expand_dims_to_match(t_prev_arr < 0, len(x_t.shape))
            sqrt_alpha_t_prev = jnp.where(
                terminal_mask, jnp.ones(x_t.shape, dtype=x_t.dtype), sqrt_alpha_prev
            )
            sqrt_one_minus_alpha_t_prev = jnp.where(
                terminal_mask, jnp.zeros(x_t.shape, dtype=x_t.dtype), sqrt_one_minus_prev
            )
            return sqrt_alpha_t_prev * pred_x0 + sqrt_one_minus_alpha_t_prev * pred_eps

        alpha_t_prev, one_minus_alpha_t_prev, sqrt_alpha_t_prev = self._prev_step_schedule_terms(
            t_prev, x_t.shape, x_t.dtype
        )
        alpha_t = self._extract_into_tensor(self.alphas_cumprod, t, x_t.shape)
        one_minus_alpha_t = self._extract_into_tensor(self.one_minus_alphas_cumprod, t, x_t.shape)
        ratio_prev = jnp.maximum(safe_divide(one_minus_alpha_t_prev, one_minus_alpha_t), 0.0)
        # Complementary-representation switching avoids catastrophic cancellation at both
        # ends of the schedule (alpha_t_prev near 1 vs near 0) in pure float32.
        alpha_delta = jnp.where(
            alpha_t_prev > 0.5,
            one_minus_alpha_t - one_minus_alpha_t_prev,
            alpha_t_prev - alpha_t,
        )
        ratio_step = jnp.maximum(safe_divide(alpha_delta, alpha_t_prev, fill_value=0.0), 0.0)
        sigma_t = eta * safe_sqrt(ratio_prev * ratio_step)

        # Exact algebraic factorization of (1 - alpha_t_prev) - sigma_t^2 avoids
        # total float32 cancellation near t = T - 1 when eta = 1.
        dir_factor = (1.0 - eta) * (1.0 + eta) + (eta * eta) * safe_divide(
            alpha_t, alpha_t_prev
        ) * ratio_prev
        dir_radicand = jnp.maximum(one_minus_alpha_t_prev * dir_factor, 0.0)
        pred_dir = safe_sqrt(dir_radicand) * pred_eps

        if eta > 0.0 and step_key is not None:
            noise = jax.random.normal(step_key, x_t.shape, dtype=x_t.dtype)
            return sqrt_alpha_t_prev * pred_x0 + pred_dir + sigma_t * noise
        return sqrt_alpha_t_prev * pred_x0 + pred_dir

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
        """Single DDIM step."""
        step_key: jax.Array | None = None
        if eta > 0.0:
            active_rngs = require_rngs(rngs, "DDPMModel._ddim_step")
            step_key = stream_key(active_rngs, "sample")
        return self._ddim_step_from_key(
            x_t,
            (t, t_prev),
            predicted_noise,
            eta=eta,
            step_key=step_key,
            x0_projection=x0_projection,
        )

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
    levels: jax.Array,
    prediction_arguments: dict[str, Any],
    *,
    potential_guidance: PotentialGuidanceExtension | None = None,
    **step_options: Any,
) -> jax.Array:
    """Take ``x`` through the decreasing noise ``levels`` with DDIM steps, then to clean samples.

    The loop of ``run_in_inference_mode`` for the DDIM samplers of ``DDPMModel`` and
    ``DDIMModel``.

    Args:
        model: The model, in inference mode
        x: Noise at the first of ``levels``
        key: The key from which each step's key is split
        levels: The noise levels to visit, decreasing
        prediction_arguments: The keyword arguments of every step's ``model.prediction``:
            ``conditioning`` and ``guidance``
        potential_guidance: Optional guidance by the gradient of a log-potential, applied in
            every step's ``model.prediction``, then post-processing the samples once
        **step_options: Those of ``_ddim_step_from_key`` but its key: ``eta``

    Returns:
        The samples
    """
    n_samples = x.shape[0]
    previous = jnp.concatenate([levels[1:], jnp.full((1,), -1, dtype=jnp.int32)])

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def step(
        carry: tuple[DDPMModel, jax.Array, jax.Array], pair: tuple[jax.Array, jax.Array]
    ) -> tuple[DDPMModel, jax.Array, jax.Array]:
        model, x, key = carry
        key, step_key = jax.random.split(key)
        timesteps, earlier = (jnp.full((n_samples,), level, dtype=jnp.int32) for level in pair)
        prediction = model.prediction(
            x, timesteps, potential_guidance=potential_guidance, **prediction_arguments
        )
        x = model._ddim_step_from_key(
            x, (timesteps, earlier), prediction, step_key=step_key, **step_options
        )
        return model, x, key

    samples = step((model, x, key), (levels, previous))[1]
    if potential_guidance is None:
        return samples
    return potential_guidance.post_process_sample(samples, {})
