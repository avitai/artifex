"""DDIM (Denoising Diffusion Implicit Models) implementation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import safe_sqrt

from artifex.generative_models.core.configuration import DDIMConfig
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.training.utils import extract_model_prediction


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
        """Generate samples using strided DDIM over ``jax.lax.scan``.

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

        input_shape = self._get_sample_shape()
        key = active_rngs.sample()
        key, init_key = jax.random.split(key)
        x_init = jax.random.normal(init_key, (n_samples, *input_shape))

        timesteps = self.get_ddim_timesteps(steps_value)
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
            out_dict = (
                step_model(x_curr, t_batch, conditioning=conditioning)
                if conditioning is not None
                else step_model(x_curr, t_batch)
            )
            model_out = extract_model_prediction(out_dict)
            x_next = step_model._ddim_step_from_key(
                x_curr,
                (t_batch, t_prev_batch),
                model_out,
                eta=eta_value,
                step_key=step_key,
            )
            _, _, next_mut = nnx.split(step_model, nnx.Param, ...)
            return (next_mut, x_next, rng), None

        (_, x_final, _), _ = jax.lax.scan(scan_step, (mut_state, x_init, key), (timesteps, t_prevs))
        if self.clip_denoised:
            x_final = jnp.clip(x_final, -1.0, 1.0)
        return x_final

    def generate(
        self,
        n_samples: int = 1,
        *,
        shape: tuple[int, ...] | None = None,
        clip_denoised: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Generate samples using the retained DDIM fast-sampling path.

        Args:
            n_samples: Number of samples to generate
            shape: Optional sample shape override; must match the configured shape
            clip_denoised: Unused compatibility parameter kept for the diffusion interface
            rngs: Optional RNG streams overriding the model-owned RNGs

        Returns:
            Generated samples
        """
        del clip_denoised
        configured_shape = self._get_sample_shape()
        if shape is not None and tuple(shape) != tuple(configured_shape):
            raise ValueError(
                "DDIMModel.generate(...) only supports the configured sample shape; "
                f"expected {configured_shape}, got {shape}"
            )

        return self.ddim_sample(
            n_samples,
            steps=self.ddim_steps,
            eta=self.eta,
            rngs=rngs,
        )

    def sample(
        self,
        n_samples: int,
        scheduler: str = "ddim",
        steps: int | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Sample from the model.

        Args:
            n_samples: Number of samples to generate
            scheduler: Sampling scheduler ("ddim" or "ddpm")
            steps: Number of sampling steps
            rngs: Optional RNG streams overriding the model-owned RNGs

        Returns:
            Generated samples
        """
        if scheduler == "ddim":
            return self.ddim_sample(n_samples, steps=steps, rngs=rngs)
        elif scheduler == "ddpm":
            # Use parent DDPM sampling
            return super().sample(n_samples, scheduler="ddpm", steps=steps, rngs=rngs)
        else:
            raise ValueError(f"Unknown scheduler: {scheduler}")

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

        batch_size = x0.shape[0]
        t_currs = timesteps[:-1]
        t_nexts = timesteps[1:]
        eval_self = nnx.view(
            self,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )
        graphdef, params, mut_state = nnx.split(eval_self, nnx.Param, ...)

        def reverse_step(
            carry: tuple[nnx.State, jax.Array],
            step_pair: tuple[jax.Array, jax.Array],
        ) -> tuple[tuple[nnx.State, jax.Array], None]:
            curr_mut, x_curr = carry
            step_model = nnx.merge(graphdef, params, curr_mut)
            t_curr, t_next = step_pair
            t_batch = jnp.full((batch_size,), t_curr, dtype=jnp.int32)
            t_next_batch = jnp.full((batch_size,), t_next, dtype=jnp.int32)
            model_out = extract_model_prediction(step_model(x_curr, t_batch))
            x_next = step_model._ddim_reverse_step(x_curr, t_batch, t_next_batch, model_out)
            _, _, next_mut = nnx.split(step_model, nnx.Param, ...)
            return (next_mut, x_next), None

        (_, x_encoded), _ = jax.lax.scan(reverse_step, (mut_state, x0), (t_currs, t_nexts))
        return x_encoded

    def _ddim_reverse_step(
        self,
        x_t: jax.Array,
        t: jax.Array,
        t_next: jax.Array,
        predicted_noise: jax.Array,
    ) -> jax.Array:
        """Reverse DDIM step for encoding."""
        alpha_t_next = self._extract_into_tensor(self.alphas_cumprod, t_next, x_t.shape)
        pred_x0, pred_eps = self._predictions_from_model_output(
            predicted_noise,
            x_t,
            t,
            clip_denoised=self.clip_denoised,
        )
        return safe_sqrt(alpha_t_next) * pred_x0 + safe_sqrt(1.0 - alpha_t_next) * pred_eps
