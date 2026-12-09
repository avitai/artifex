"""DDPM (Denoising Diffusion Probabilistic Models) implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import safe_divide, safe_sqrt

from artifex.generative_models.core.configuration import DDPMConfig
from artifex.generative_models.models.diffusion.base import DiffusionModel
from artifex.generative_models.training.utils import extract_model_prediction


class DDPMModel(DiffusionModel):
    """DDPM (Denoising Diffusion Probabilistic Models) implementation.

    This model implements the denoising diffusion probabilistic model
    as described in the DDPM paper by Ho et al.

    Uses nested DDPMConfig with:
    - backbone: BackboneConfig (polymorphic) for the denoising network
    - noise_schedule: NoiseScheduleConfig for the diffusion schedule
    - loss_type: Loss function type (mse, l1, huber)
    - clip_denoised: Whether to clip denoised samples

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
        self.clip_denoised = config.clip_denoised

        # Store input shape from config using the public HWC image convention.
        self.input_dim = config.input_shape
        if len(config.input_shape) > 0:
            self.in_channels = config.input_shape[-1]
        else:
            self.in_channels = 1

        if (
            backbone is None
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

    def forward_diffusion(self, x: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Forward diffusion process q(x_t | x_0).

        Args:
            x: Input data tensor
            t: Timestep indices

        Returns:
            Tuple of (noisy_x, noise)
        """
        # Generate noise using self.rngs
        noise = jax.random.normal(self.rngs.noise(), x.shape)

        # Apply noise according to schedule
        noisy_x = self.q_sample(x, t, noise)

        return noisy_x, noise

    def denoise_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        predicted_noise: jax.Array,
        clip_denoised: bool = True,
    ) -> jax.Array:
        """Perform a single denoising step: x_{t-1} = f(x_t, t, noise).

        Args:
            x_t: Noisy input at timestep t
            t: Current timestep indices
            predicted_noise: Predicted noise from the model
            clip_denoised: Whether to clip values to [-1, 1]

        Returns:
            Denoised x_{t-1}
        """
        pred_x0, _ = self._predictions_from_model_output(
            predicted_noise,
            x_t,
            t,
            clip_denoised=clip_denoised,
        )

        # Get posterior parameters
        posterior_mean, _, _ = self.q_posterior_mean_variance(pred_x0, x_t, t)

        # Return posterior mean (deterministic step)
        return posterior_mean

    def sample(
        self,
        n_samples_or_shape: int | tuple[int, ...],
        scheduler: str = "ddpm",
        steps: int | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Sample from the diffusion model.

        Args:
            n_samples_or_shape: Number of samples or full shape including batch dimension
            scheduler: Sampling scheduler to use ('ddpm', 'ddim')
            steps: Number of sampling steps (if None, use default)
            rngs: Optional RNG streams overriding the model-owned RNGs

        Returns:
            Generated samples
        """
        # Handle both int (n_samples) and tuple (full_shape) inputs
        if isinstance(n_samples_or_shape, int):
            n_samples = n_samples_or_shape
            input_shape = self._get_sample_shape()
        else:
            # Extract n_samples and shape from the full shape tuple
            full_shape = n_samples_or_shape
            n_samples = full_shape[0]
            input_shape = full_shape[1:]  # Remove batch dimension

        # Set default steps if not provided
        if steps is None:
            steps = self.noise_steps
        assert steps is not None

        # Sample using selected scheduler
        if scheduler == "ddpm":
            # Default DDPM sampling
            return self.generate(
                n_samples,
                shape=input_shape,
                clip_denoised=self.clip_denoised,
                rngs=rngs,
            )
        elif scheduler == "ddim":
            # DDIM sampling (deterministic)
            return self._sample_ddim(n_samples, input_shape, steps, rngs=rngs)
        else:
            raise ValueError(f"Unknown scheduler: {scheduler}")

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

    def _alpha_cumprod_for_prev_step(
        self,
        t_prev: jax.Array,
        broadcast_shape: tuple[int, ...],
        dtype: jnp.dtype,
    ) -> jax.Array:
        """Extract ``alphas_cumprod[t_prev]`` with ``t_prev < 0`` mapped to clean ``1.0``."""
        t_prev_arr = jnp.asarray(t_prev, dtype=jnp.int32)
        clamped = jnp.maximum(t_prev_arr, 0)
        extracted = self._extract_into_tensor(self.alphas_cumprod, clamped, broadcast_shape)
        if t_prev_arr.ndim == 0:
            terminal_mask = jnp.broadcast_to(t_prev_arr < 0, broadcast_shape)
        else:
            batch_size = broadcast_shape[0]
            mask_1d = jnp.broadcast_to(t_prev_arr < 0, (batch_size,))
            target_shape = (batch_size,) + (1,) * (len(broadcast_shape) - 1)
            terminal_mask = jnp.broadcast_to(mask_1d.reshape(target_shape), broadcast_shape)
        return jnp.where(terminal_mask, jnp.ones(broadcast_shape, dtype=dtype), extracted)

    def _ddim_step_from_key(
        self,
        x_t: jax.Array,
        step_pair: tuple[jax.Array, jax.Array],
        model_output: jax.Array,
        *,
        eta: float,
        step_key: jax.Array | None,
    ) -> jax.Array:
        """Execute one singularity-safe DDIM transition using an explicit step PRNG key."""
        t, t_prev = step_pair
        alpha_t = self._extract_into_tensor(self.alphas_cumprod, t, x_t.shape)
        alpha_t_prev = self._alpha_cumprod_for_prev_step(t_prev, x_t.shape, x_t.dtype)

        pred_x0, pred_eps = self._predictions_from_model_output(
            model_output,
            x_t,
            t,
            clip_denoised=self.clip_denoised,
        )

        ratio_prev = jnp.maximum(safe_divide(1.0 - alpha_t_prev, 1.0 - alpha_t), 0.0)
        ratio_step = jnp.maximum(1.0 - safe_divide(alpha_t, alpha_t_prev, fill_value=1.0), 0.0)
        sigma_t = eta * safe_sqrt(ratio_prev * ratio_step)

        dir_radicand = jnp.maximum(1.0 - alpha_t_prev - jnp.square(sigma_t), 0.0)
        pred_dir = safe_sqrt(dir_radicand) * pred_eps

        if eta > 0.0 and step_key is not None:
            noise = jax.random.normal(step_key, x_t.shape, dtype=x_t.dtype)
            random_noise = sigma_t * noise
        else:
            random_noise = jnp.zeros_like(x_t)

        return safe_sqrt(alpha_t_prev) * pred_x0 + pred_dir + random_noise

    def _sample_ddim(
        self,
        n_samples: int,
        shape: tuple[int, ...],
        steps: int,
        eta: float = 0.0,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Strided DDIM sampling via ``jax.lax.scan``."""
        active_rngs = self.rngs if rngs is None else rngs
        key = active_rngs.sample()
        key, init_key = jax.random.split(key)
        x_init = jax.random.normal(init_key, (n_samples, *shape))

        timesteps = jnp.linspace(self.noise_steps - 1, 0, steps, dtype=jnp.int32)
        t_prevs = jnp.concatenate(
            [timesteps[1:], jnp.full((1,), -1, dtype=jnp.int32)],
            axis=0,
        )
        eval_self = nnx.view(
            self,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )
        graphdef, params, mut_state = nnx.split(eval_self, nnx.Param, ...)

        def scan_step(
            carry: tuple[nnx.State, jax.Array, jax.Array],
            step_pair: tuple[jax.Array, jax.Array],
        ) -> tuple[tuple[nnx.State, jax.Array, jax.Array], None]:
            curr_mut, x_curr, rng = carry
            step_model = nnx.merge(graphdef, params, curr_mut)
            t_curr, t_prev = step_pair
            rng, step_key = jax.random.split(rng)
            t_batch = jnp.full((n_samples,), t_curr, dtype=jnp.int32)
            t_prev_batch = jnp.full((n_samples,), t_prev, dtype=jnp.int32)
            model_out = extract_model_prediction(step_model(x_curr, t_batch))
            x_next = step_model._ddim_step_from_key(
                x_curr,
                (t_batch, t_prev_batch),
                model_out,
                eta=eta,
                step_key=step_key,
            )
            _, _, next_mut = nnx.split(step_model, nnx.Param, ...)
            return (next_mut, x_next, rng), None

        (_, x_final, _), _ = jax.lax.scan(scan_step, (mut_state, x_init, key), (timesteps, t_prevs))
        return x_final

    def _ddim_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        t_prev: jax.Array,
        predicted_noise: jax.Array,
        eta: float = 0.0,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Single DDIM step."""
        step_key: jax.Array | None = None
        if eta > 0.0:
            active_rngs = self.rngs if rngs is None else rngs
            step_key = active_rngs.sample()
        return self._ddim_step_from_key(
            x_t,
            (t, t_prev),
            predicted_noise,
            eta=eta,
            step_key=step_key,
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
