"""DDIM (Denoising Diffusion Implicit Models) implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import safe_sqrt

from artifex.generative_models.core.configuration import DDIMConfig
from artifex.generative_models.core.model_outputs import extract_model_prediction
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.models.diffusion.ddpm import DDPMModel, draw_with_ddim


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

    def get_ddim_timesteps(self, ddim_steps: int) -> jax.Array:
        """Get timesteps for DDIM sampling.

        Args:
            ddim_steps: Number of DDIM sampling steps

        Returns:
            Array of timesteps for DDIM sampling
        """
        if self.skip_type == "uniform":
            # Uniform spacing
            timesteps = jnp.linspace(0, self.noise_steps - 1, ddim_steps, dtype=jnp.int32)
        elif self.skip_type == "quadratic":
            # Quadratic spacing (more steps near the end)
            seq = jnp.linspace(0, jnp.sqrt(self.noise_steps * 0.8), ddim_steps) ** 2
            timesteps = jnp.asarray(seq, dtype=jnp.int32)
        else:
            raise ValueError(f"Unknown skip_type: {self.skip_type}")

        return jnp.flip(timesteps)  # Reverse order for sampling

    def ddim_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        t_prev: jax.Array,
        predicted_noise: jax.Array,
        eta: float | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Perform a single DDIM sampling step.

        Args:
            x_t: Current sample at timestep t
            t: Current timestep
            t_prev: Previous timestep (``-1`` denotes the clean terminal state)
            predicted_noise: Raw model prediction (epsilon, x_0, or v per ``prediction_type``)
            eta: DDIM interpolation parameter (0=deterministic, 1=DDPM)
            rngs: Optional RNG streams overriding the model-owned RNGs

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
        )

    def ddim_sample(
        self,
        n_samples: int,
        steps: int | None = None,
        eta: float | None = None,
        rngs: nnx.Rngs | None = None,
        *,
        conditioning: Any | None = None,
    ) -> jax.Array:
        """Generate samples using strided DDIM.

        Args:
            n_samples: Number of samples to generate
            steps: Number of DDIM steps (default: self.ddim_steps)
            eta: DDIM interpolation parameter
            rngs: Optional RNG streams overriding the model-owned RNGs
            conditioning: Optional conditioning forwarded to the model

        Returns:
            Generated samples
        """
        steps_value = self.ddim_steps if steps is None else steps
        eta_value = self.eta if eta is None else eta
        active_rngs = self.rngs if rngs is None else rngs
        key, init_key = jax.random.split(active_rngs.sample())
        noise = jax.random.normal(init_key, (n_samples, *self._get_sample_shape()))
        levels = self.get_ddim_timesteps(steps_value)
        forward_arguments = {} if conditioning is None else {"conditioning": conditioning}
        return run_in_inference_mode(
            draw_with_ddim, self, noise, key, levels, forward_arguments, eta=eta_value
        )

    def sample(
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs | None = None,
        shape: tuple[int, ...] | None = None,
        scheduler: str = "ddim",
        steps: int | None = None,
    ) -> jax.Array:
        """Draw samples with DDIM (the default) or with DDPM's ancestral sampler.

        Args:
            n_samples: Number of samples to draw
            rngs: Optional RNG streams overriding the model-owned RNGs
            shape: Shape of one sample; DDIM takes only the configured shape
            scheduler: ``"ddim"`` for DDIM with the configured ``eta``, or ``"ddpm"`` for the
                ancestral sampler, one step per timestep
            steps: Number of DDIM steps (the configured number if None); the ancestral
                sampler does not read it

        Returns:
            Samples of shape ``(n_samples, *shape)``

        Raises:
            ValueError: If DDIM is given a shape other than the configured one
        """
        if scheduler != "ddim":
            return super().sample(
                n_samples, rngs=rngs, shape=shape, scheduler=scheduler, steps=steps
            )
        configured_shape = self._get_sample_shape()
        if shape is not None and tuple(shape) != tuple(configured_shape):
            raise ValueError(
                "DDIMModel.sample(...) with DDIM takes only the configured sample shape; "
                f"expected {configured_shape}, got {shape}"
            )
        return self.ddim_sample(n_samples, steps=steps, rngs=rngs)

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
        alpha_t_next = self._extract_into_tensor(self.alphas_cumprod, t_next, x_t.shape)
        pred_x0, pred_eps = self._sampling_predictions(predicted_noise, x_t, t)
        return safe_sqrt(alpha_t_next) * pred_x0 + safe_sqrt(1.0 - alpha_t_next) * pred_eps


def _encode_with_ddim(model: DDIMModel, x: jax.Array, levels: jax.Array) -> jax.Array:
    """Take clean ``x`` up through the increasing noise ``levels`` with reversed DDIM steps."""
    n_samples = x.shape[0]

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def step(
        carry: tuple[DDIMModel, jax.Array], pair: tuple[jax.Array, jax.Array]
    ) -> tuple[DDIMModel, jax.Array]:
        model, x = carry
        timesteps, later = (jnp.full((n_samples,), level, dtype=jnp.int32) for level in pair)
        prediction = extract_model_prediction(model(x, timesteps))
        return model, model._ddim_reverse_step(x, timesteps, later, prediction)

    return step((model, x), (levels[:-1], levels[1:]))[1]
