"""Base Diffusion Model implementation."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import safe_divide

from artifex.generative_models.core.base import GenerativeModel
from artifex.generative_models.core.configuration import DiffusionConfig
from artifex.generative_models.core.configuration.diffusion_config import (
    VALID_DIFFUSION_LOSS_TYPES,
    VALID_DIFFUSION_PREDICTION_TYPES,
)
from artifex.generative_models.core.losses.reconstruction import (
    huber_loss,
    mae_loss,
    mse_loss,
)
from artifex.generative_models.core.noise_schedule import (
    create_noise_schedule,
    extract_timesteps_into_tensor,
    NoiseSchedule,
)
from artifex.generative_models.factory.builders.backbone_builder import create_backbone
from artifex.generative_models.training.utils import (
    extract_model_prediction,
    reduce_masked_per_sample_loss,
)


# Callables behind the loss names the configuration layer accepts. The
# configuration owns the vocabulary; this table must cover all of it, so adding
# a name there without a callable here fails at import rather than at the first
# training step.
DIFFUSION_LOSSES: dict[str, Callable[..., jax.Array]] = {
    "mse": mse_loss,
    "l1": mae_loss,
    "huber": huber_loss,
}

if set(DIFFUSION_LOSSES) != set(VALID_DIFFUSION_LOSS_TYPES):
    raise RuntimeError(
        "Diffusion loss dispatch is out of step with the configured vocabulary: "
        f"configuration accepts {sorted(VALID_DIFFUSION_LOSS_TYPES)}, "
        f"models implement {sorted(DIFFUSION_LOSSES)}"
    )


class DiffusionModel(GenerativeModel):
    """Base class for diffusion models.

    This implements a general diffusion model that can support various diffusion
    processes like DDPM (Denoising Diffusion Probabilistic Models) and
    DDIM (Denoising Diffusion Implicit Models).

    Uses the nested DiffusionConfig architecture with:
    - backbone: BackboneConfig (polymorphic) for the denoising network
    - noise_schedule: NoiseScheduleConfig for the diffusion schedule

    Backbone type is determined by config.backbone.backbone_type discriminator.
    Supported backbones: UNet, DiT, UNet2DCondition, and UNet1D.

    Attributes:
        config: DiffusionConfig for the model
        backbone: The denoising network (created from config.backbone)
        noise_schedule: NoiseSchedule instance for diffusion process
    """

    def __init__(
        self,
        config: DiffusionConfig,
        *,
        rngs: nnx.Rngs,
        backbone: nnx.Module | None = None,
    ):
        """Initialize diffusion model.

        Args:
            config: DiffusionConfig with nested backbone and noise_schedule configs.
                    The backbone field accepts any BackboneConfig type (UNetBackboneConfig,
                    DiTBackboneConfig, etc.) and the appropriate backbone is created
                    based on the backbone_type discriminator when ``backbone`` is omitted.
            rngs: Random number generators
            backbone: Optional pre-built ``nnx.Module`` denoiser overriding ``create_backbone``.

        Raises:
            TypeError: If ``backbone`` is provided and is not an ``nnx.Module``.
            ValueError: If both or neither of ``backbone`` and ``config.backbone`` are supplied,
                or if ``loss_type`` or ``prediction_type`` is unsupported.
        """
        if backbone is not None:
            if not isinstance(backbone, nnx.Module):
                raise TypeError(
                    "backbone must be an nnx.Module instance when provided, "
                    f"got {type(backbone).__name__}"
                )
            if config.backbone is not None:
                raise ValueError(
                    "config.backbone must be None when an external backbone module is injected"
                )
        elif config.backbone is None:
            raise ValueError("backbone config is required when no backbone module is injected")

        super().__init__(
            rngs=rngs,
        )
        self.config = config

        if backbone is not None:
            self.backbone = backbone
        elif config.backbone is not None:
            self.backbone = create_backbone(config.backbone, rngs=rngs)
        else:
            raise ValueError("backbone config is required when no backbone module is injected")

        # Create noise schedule from nested config
        # Supports linear, cosine, and quadratic schedules based on schedule_type
        self.noise_schedule: NoiseSchedule = create_noise_schedule(config.noise_schedule)

        # Expose schedule attributes directly for backward compatibility with subclasses
        # that access self.betas, self.alphas, etc.
        self.betas = self.noise_schedule.betas
        self.alphas = self.noise_schedule.alphas
        self.alphas_cumprod = self.noise_schedule.alphas_cumprod
        self.alphas_cumprod_prev = self.noise_schedule.alphas_cumprod_prev
        self.sqrt_alphas_cumprod = self.noise_schedule.sqrt_alphas_cumprod
        self.sqrt_one_minus_alphas_cumprod = self.noise_schedule.sqrt_one_minus_alphas_cumprod
        self.log_one_minus_alphas_cumprod = self.noise_schedule.log_one_minus_alphas_cumprod
        self.sqrt_recip_alphas_cumprod = self.noise_schedule.sqrt_recip_alphas_cumprod
        self.sqrt_recipm1_alphas_cumprod = self.noise_schedule.sqrt_recipm1_alphas_cumprod
        self.posterior_variance = self.noise_schedule.posterior_variance
        self.posterior_log_variance_clipped = self.noise_schedule.posterior_log_variance_clipped
        self.posterior_mean_coef1 = self.noise_schedule.posterior_mean_coef1
        self.posterior_mean_coef2 = self.noise_schedule.posterior_mean_coef2

        # Reconstruction loss used by loss_fn. Only the DDPM family of configs
        # declares one; score-based configs have no epsilon objective, so the
        # base falls back to the DDPM default.
        self.loss_type = getattr(config, "loss_type", "mse")
        if self.loss_type not in DIFFUSION_LOSSES:
            raise ValueError(
                f"Unsupported diffusion loss_type '{self.loss_type}'. "
                f"Valid options are: {sorted(DIFFUSION_LOSSES)}"
            )

        self.prediction_type: str = config.prediction_type
        if self.prediction_type not in VALID_DIFFUSION_PREDICTION_TYPES:
            raise ValueError(
                f"Unsupported diffusion prediction_type '{self.prediction_type}'. "
                f"Valid options are: {sorted(VALID_DIFFUSION_PREDICTION_TYPES)}"
            )
        self.snr_gamma: float | None = config.snr_gamma

    def __call__(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass through the diffusion model.

        Args:
            x: Input data
            timesteps: Diffusion timesteps
            conditioning: Optional conditioning information (for guided generation)
            **kwargs: Additional arguments passed to the backbone

        Returns:
            Dictionary containing model outputs

        Note:
            Train/eval mode controlled via model.train()/model.eval().
            RNGs stored at init time per NNX best practices.
        """
        # Apply the backbone network - always pass conditioning, let backbone handle None
        output = self.backbone(x, timesteps, conditioning=conditioning, **kwargs)

        # Return as dictionary for consistency with protocol
        if isinstance(output, dict):
            return output
        else:
            return {"predicted_noise": output}

    def q_sample(
        self,
        x_start: jax.Array,
        t: jax.Array,
        noise: jax.Array | None = None,
    ) -> jax.Array:
        """Sample from the forward diffusion process q(x_t | x_0).

        Args:
            x_start: Starting clean data (x_0)
            t: Timesteps
            noise: Optional pre-generated noise

        Returns:
            Noisy samples x_t
        """
        # Generate noise if not provided using self.rngs
        if noise is None:
            noise = jax.random.normal(self.rngs.noise(), x_start.shape)

        # Get the appropriate amount of noise for timesteps t
        sqrt_alphas_cumprod_t = self._extract_into_tensor(
            self.sqrt_alphas_cumprod, t, x_start.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        # Apply noise according to diffusion equation
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def _extract_into_tensor(
        self,
        arr: jax.Array,
        timesteps: jax.Array,
        broadcast_shape: tuple[int, ...],
    ) -> jax.Array:
        """Extract schedule values under the shared timestep contract."""
        return extract_timesteps_into_tensor(arr, timesteps, broadcast_shape)

    def predict_start_from_noise(self, x_t: jax.Array, t: jax.Array, noise: jax.Array) -> jax.Array:
        """Predict x_0 from noise model output.

        Args:
            x_t: Noisy input at timestep t
            t: Timesteps
            noise: Predicted noise

        Returns:
            Predicted x_0
        """
        sqrt_recip_alphas_cumprod_t = self._extract_into_tensor(
            self.sqrt_recip_alphas_cumprod, t, x_t.shape
        )
        sqrt_recipm1_alphas_cumprod_t = self._extract_into_tensor(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

        return sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise

    def predict_noise_from_start(
        self,
        x_t: jax.Array,
        t: jax.Array,
        x_start: jax.Array,
    ) -> jax.Array:
        """Recover epsilon from noisy input x_t and predicted clean x_0."""
        return self.noise_schedule.predict_noise_from_start(x_t, t, x_start)

    def predict_v(
        self,
        x_start: jax.Array,
        t: jax.Array,
        noise: jax.Array,
    ) -> jax.Array:
        """Compute velocity target v_t = sqrt(alpha_bar_t) * noise - sqrt(1 - alpha_bar_t) * x_0."""
        return self.noise_schedule.predict_v(x_start, t, noise)

    def predict_start_from_v(
        self,
        x_t: jax.Array,
        t: jax.Array,
        v: jax.Array,
    ) -> jax.Array:
        """Recover x_0 from noisy input x_t and velocity prediction v_t."""
        return self.noise_schedule.predict_start_from_v(x_t, t, v)

    def predict_noise_from_v(
        self,
        x_t: jax.Array,
        t: jax.Array,
        v: jax.Array,
    ) -> jax.Array:
        """Recover epsilon from noisy input x_t and velocity prediction v_t."""
        return self.noise_schedule.predict_noise_from_v(x_t, t, v)

    def _predictions_from_model_output(
        self,
        model_output: jax.Array,
        x_t: jax.Array,
        t: jax.Array,
        *,
        clip_denoised: bool,
    ) -> tuple[jax.Array, jax.Array]:
        """Map raw backbone output to ``(pred_x_start, pred_noise)``."""
        if self.prediction_type == "epsilon":
            pred_noise = model_output
            pred_x_start = self.predict_start_from_noise(x_t, t, pred_noise)
        elif self.prediction_type == "x0":
            pred_x_start = model_output
            pred_noise = self.predict_noise_from_start(x_t, t, pred_x_start)
        elif self.prediction_type == "v":
            pred_x_start = self.predict_start_from_v(x_t, t, model_output)
            pred_noise = self.predict_noise_from_v(x_t, t, model_output)
        else:
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type}")

        if clip_denoised:
            pred_x_start = jnp.clip(pred_x_start, -1.0, 1.0)
        return pred_x_start, pred_noise

    def q_posterior_mean_variance(
        self, x_start: jax.Array, x_t: jax.Array, t: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0).

        Args:
            x_start: Clean data (x_0)
            x_t: Noisy data (x_t)
            t: Timesteps

        Returns:
            Tuple of (posterior_mean, posterior_variance, posterior_log_variance_clipped)
        """
        posterior_mean_coef1_t = self._extract_into_tensor(
            self.posterior_mean_coef1, t, x_start.shape
        )
        posterior_mean_coef2_t = self._extract_into_tensor(
            self.posterior_mean_coef2, t, x_start.shape
        )

        # Compute posterior mean
        posterior_mean = posterior_mean_coef1_t * x_start + posterior_mean_coef2_t * x_t

        # Extract and broadcast posterior variance and log variance
        posterior_variance_t = self._extract_into_tensor(self.posterior_variance, t, x_start.shape)
        posterior_log_variance_clipped_t = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_start.shape
        )

        return posterior_mean, posterior_variance_t, posterior_log_variance_clipped_t

    def p_mean_variance(
        self,
        model_output: jax.Array,
        x_t: jax.Array,
        t: jax.Array,
        clip_denoised: bool = True,
    ) -> dict[str, jax.Array]:
        """Compute the model's predicted mean and variance for x_{t-1}.

        Args:
            model_output: Predicted noise or x_0
            x_t: Noisy input at timestep t
            t: Timesteps
            clip_denoised: Whether to clip the denoised signal to [-1, 1]
            rngs: Optional RNG streams overriding the model-owned RNGs

        Returns:
            dictionary with predicted mean and variance
        """
        pred_x_start, _ = self._predictions_from_model_output(
            model_output,
            x_t,
            t,
            clip_denoised=clip_denoised,
        )

        # Get the parameters for q(x_{t-1} | x_t, x_0)
        posterior_mean, posterior_variance, posterior_log_variance = self.q_posterior_mean_variance(
            pred_x_start, x_t, t
        )

        return {
            "mean": posterior_mean,
            "variance": posterior_variance,
            "log_variance": posterior_log_variance,
            "pred_x_start": pred_x_start,
        }

    def p_sample(
        self,
        model_output: jax.Array,
        x_t: jax.Array,
        t: jax.Array,
        clip_denoised: bool = True,
    ) -> jax.Array:
        """Sample from the denoising process p(x_{t-1} | x_t).

        Args:
            model_output: Predicted noise
            x_t: Noisy input at timestep t
            t: Timesteps
            clip_denoised: Whether to clip the denoised signal to [-1, 1]
            rngs: Optional RNG streams overriding the model-owned RNGs

        Returns:
            Denoised x_{t-1}
        """
        # Get predicted mean and variance
        out = self.p_mean_variance(model_output, x_t, t, clip_denoised=clip_denoised)

        # Create noise for sampling using self.rngs
        noise = jax.random.normal(self.rngs.sample(), x_t.shape)

        # Don't add noise for the last step (t=0)
        nonzero_mask = (t != 0).reshape((-1,) + (1,) * (len(x_t.shape) - 1))
        nonzero_mask = jnp.broadcast_to(nonzero_mask, x_t.shape)

        # Compute x_{t-1} = mean + sigma * z where z is random noise
        pred_prev_sample = out["mean"] + nonzero_mask * jnp.exp(0.5 * out["log_variance"]) * noise

        return pred_prev_sample

    def generate(
        self,
        n_samples: int = 1,
        *,
        shape: tuple[int, ...] | None = None,
        clip_denoised: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Generate samples from random noise.

        Args:
            n_samples: Number of samples to generate
            shape: Shape of samples to generate (excluding batch dimension)
            clip_denoised: Whether to clip the denoised signal to [-1, 1]
            rngs: Optional RNG streams overriding the model-owned RNGs

        Returns:
            Generated samples
        """
        # Determine shape of samples - use input_shape from config
        sample_shape = self.config.input_shape if shape is None else shape

        # Initialize noise — extract RNG key before entering lax.scan
        # to avoid mutating NNX RngCount inside a different trace level
        active_rngs = self.rngs if rngs is None else rngs
        key = active_rngs.sample()
        key, init_key = jax.random.split(key)
        img = jax.random.normal(init_key, (n_samples, *sample_shape))

        # Get number of timesteps from noise schedule
        num_timesteps = self.noise_schedule.num_timesteps

        # Split deterministic eval view into pure JAX state trees so jax.lax.scan
        # composes across eager, nnx.jit, and jax.jit / jax.vmap / jax.grad closures
        # without mutating self's BatchNorm stats or Dropout RNG counters.
        reversed_timesteps = jnp.arange(num_timesteps - 1, -1, -1, dtype=jnp.int32)
        eval_self = nnx.view(
            self,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )
        graphdef, params, mut_state = nnx.split(eval_self, nnx.Param, ...)

        def denoise_step(
            carry: tuple[nnx.State, jax.Array, jax.Array],
            t_scalar: jax.Array,
        ) -> tuple[tuple[nnx.State, jax.Array, jax.Array], None]:
            curr_mut, curr_img, rng = carry
            step_model = nnx.merge(graphdef, params, curr_mut)
            rng, step_key = jax.random.split(rng)
            timesteps = jnp.full((n_samples,), t_scalar, dtype=jnp.int32)

            model_output_dict = step_model(curr_img, timesteps)
            model_output = extract_model_prediction(model_output_dict)

            out = step_model.p_mean_variance(
                model_output,
                curr_img,
                timesteps,
                clip_denoised=clip_denoised,
            )
            noise = jax.random.normal(step_key, curr_img.shape, dtype=curr_img.dtype)
            nonzero_mask = (timesteps != 0).reshape((-1,) + (1,) * (len(curr_img.shape) - 1))
            nonzero_mask = jnp.broadcast_to(nonzero_mask, curr_img.shape)
            next_img = out["mean"] + nonzero_mask * jnp.exp(0.5 * out["log_variance"]) * noise
            _, _, next_mut = nnx.split(step_model, nnx.Param, ...)

            return (next_mut, next_img, rng), None

        (_, img, _), _ = jax.lax.scan(denoise_step, (mut_state, img, key), reversed_timesteps)

        return img

    def _target_for_prediction_type(
        self,
        x_start: jax.Array,
        noise: jax.Array,
        t: jax.Array,
    ) -> jax.Array:
        """Return training target tensor matching ``self.prediction_type``."""
        if self.prediction_type == "epsilon":
            return noise
        if self.prediction_type == "x0":
            return x_start
        return self.predict_v(x_start, t, noise)

    def _min_snr_weights(self, t: jax.Array, dtype: jnp.dtype) -> jax.Array:
        """Compute per-sample Min-SNR-gamma weights (Hang et al., ICCV 2023)."""
        if self.snr_gamma is None:
            return jnp.ones((t.shape[0],), dtype=dtype)
        snr_t = self.noise_schedule.snr(t)
        clipped_snr = jnp.minimum(snr_t, self.snr_gamma)
        if self.prediction_type == "epsilon":
            return safe_divide(clipped_snr, snr_t, fill_value=1.0)
        if self.prediction_type == "x0":
            return clipped_snr
        return safe_divide(clipped_snr, snr_t + 1.0)

    def _reduce_diffusion_loss(
        self,
        predicted: jax.Array,
        target: jax.Array,
        t: jax.Array,
        loss_mask: jax.Array | None,
    ) -> jax.Array:
        """Reduce element-wise reconstruction error with optional mask and Min-SNR-gamma."""
        if self.snr_gamma is None and loss_mask is None:
            return DIFFUSION_LOSSES[self.loss_type](predicted, target)

        element_loss = DIFFUSION_LOSSES[self.loss_type](predicted, target, reduction="none")
        snr_weights = self._min_snr_weights(t, element_loss.dtype)
        return reduce_masked_per_sample_loss(
            element_loss,
            loss_mask,
            sample_weights=snr_weights,
        )

    def loss_fn(
        self,
        batch: Any,
        model_outputs: dict[str, Any] | None = None,
        *,
        rngs: nnx.Rngs | None = None,
        noise: jax.Array | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute the denoising objective for training.

        The objective owns its forward pass, following the Flax NNX convention
        that a loss function takes the model and the raw batch and invokes the
        model itself. A diffusion prediction is only meaningful relative to the
        timestep and noise that produced its input, and neither is recoverable
        from a finished output dictionary, so `model_outputs` cannot be scored
        and is accepted only for protocol compatibility. `FlowModel.loss_fn`
        recomputes its own log-probability for the same reason.

        Args:
            batch: Input batch (should contain 'x' key with data, and optionally
                'conditioning', 'loss_mask', or custom base 'noise').
            model_outputs: Unused. A prediction alone does not identify the
                timestep and noise it was produced from.
            rngs: Optional RNG streams overriding the model-owned RNGs.
            noise: Optional caller-supplied base noise matching ``x.shape``
                (overrides ``batch['noise']`` and standard-normal sampling for
                correlated or manifold-isotropic priors).
            **kwargs: Additional arguments, ignored.

        Returns:
            Dictionary containing canonical loss terms.

        Raises:
            ValueError: If caller-supplied ``noise`` does not match ``x.shape``.
        """
        del model_outputs, kwargs

        conditioning: Any | None = None
        loss_mask: jax.Array | None = None
        batch_noise: jax.Array | None = None
        if isinstance(batch, dict):
            x = batch.get("x", batch.get("data", batch))
            conditioning = batch.get("conditioning")
            loss_mask = batch.get("loss_mask")
            batch_noise = batch.get("noise")
        else:
            x = batch

        batch_size = x.shape[0]
        active_rngs = self.rngs if rngs is None else rngs

        num_timesteps = self.noise_schedule.num_timesteps
        t = jax.random.randint(active_rngs.timestep(), (batch_size,), 0, num_timesteps)
        given_noise = batch_noise if noise is None else noise
        if given_noise is None:
            resolved_noise = jax.random.normal(active_rngs.noise(), x.shape).astype(x.dtype)
        else:
            resolved_noise = jnp.asarray(given_noise, dtype=x.dtype)
            if resolved_noise.shape != x.shape:
                msg = f"noise shape {resolved_noise.shape} must match data shape {x.shape}"
                raise ValueError(msg)

        noisy_x = self.q_sample(x, t, noise=resolved_noise)
        forward_out = (
            self(noisy_x, t, conditioning=conditioning)
            if conditioning is not None
            else self(noisy_x, t)
        )
        predicted = extract_model_prediction(forward_out)
        target = self._target_for_prediction_type(x, resolved_noise, t)
        loss = self._reduce_diffusion_loss(predicted, target, t, loss_mask)

        return {
            "total_loss": loss,
            f"{self.loss_type}_loss": loss,
            "avg_timestep": jnp.mean(t.astype(jnp.float32)),
        }
