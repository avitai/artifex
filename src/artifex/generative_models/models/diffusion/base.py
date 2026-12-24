"""Base Diffusion Model implementation."""

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.base import GenerativeModel, require_rngs
from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration import DiffusionConfig
from artifex.generative_models.core.configuration.diffusion_config import (
    DiffusionPredictionType,
    VALID_DIFFUSION_LOSS_TYPES,
    VALID_DIFFUSION_PREDICTION_TYPES,
)
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
)
from artifex.generative_models.core.losses.reconstruction import (
    huber_loss,
    mae_loss,
    mse_loss,
)
from artifex.generative_models.core.losses.reduction import reduce_masked_per_sample_loss
from artifex.generative_models.core.model_outputs import extract_model_prediction
from artifex.generative_models.core.noise_schedule import (
    create_noise_schedule,
    extract_timesteps_into_tensor,
    NoiseSchedule,
    weight_for_prediction_type,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)
from artifex.generative_models.extensions.base.constraints import PotentialGuidanceExtension
from artifex.generative_models.models.backbones.builder import create_backbone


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
        self.one_minus_alphas_cumprod = self.noise_schedule.one_minus_alphas_cumprod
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

        self.prediction_type: DiffusionPredictionType = config.prediction_type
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

    def prediction(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None = None,
        guidance: ClassifierFreeGuidance | None = None,
        potential_guidance: PotentialGuidanceExtension | None = None,
    ) -> jax.Array:
        """Return the prediction in the ``prediction_type`` space, guided when asked.

        Classifier-free ``guidance`` combines the predictions extracted from the model's
        output, never a learned variance; the combination is affine, so it commutes with the
        epsilon, x0 and v conversions at a fixed ``(x, timesteps)``.

        ``potential_guidance`` adds ``w_t g`` to the score, where ``g`` is the gradient of a
        log-potential, written in epsilon form as ``eps' = eps - sigma_t w_t g`` with
        ``sigma_t = sqrt(1 - alpha_bar_t)`` (Dhariwal and Nichol 2021, Algorithm 2). With
        ``config.evaluated_at="state"`` the potential is evaluated at ``x``; with
        ``"clean_estimate"`` it is evaluated at the clean estimate ``x0_hat(x)`` and ``g`` is
        its gradient in ``x``, through the denoiser by one vector-Jacobian product (Chung et
        al. 2023). The shift is applied in the model's own parameterization: with
        ``d = sigma_t w_t g``, an x0 prediction moves by ``sqrt(1 / alpha_bar_t - 1) d`` and a
        v prediction by ``-d / sqrt(alpha_bar_t)``, both equal to ``eps - d`` after the
        conversion to epsilon. A weight table ``w_t = zeta sqrt(alpha_t) / beta_t`` makes an
        ancestral step the unguided step plus ``zeta g``, the step of diffusion posterior
        sampling.

        Args:
            x: Noisy input of shape ``(batch, ...)``
            timesteps: Diffusion timesteps of shape ``(batch,)``
            conditioning: Optional conditioning forwarded to the backbone
            guidance: Optional classifier-free guidance towards ``conditioning``
            potential_guidance: Optional guidance by the gradient of a log-potential; a
                disabled extension leaves the prediction unchanged

        Returns:
            The prediction, of the shape of ``x``
        """
        if potential_guidance is None or not potential_guidance.is_enabled():
            return self._model_prediction(
                x, timesteps, conditioning=conditioning, guidance=guidance
            )
        return self._potential_guided_prediction(
            x, timesteps, potential_guidance, conditioning=conditioning, guidance=guidance
        )

    def _model_prediction(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None,
        guidance: ClassifierFreeGuidance | None,
    ) -> jax.Array:
        """The prediction of the model, with classifier-free guidance when it is set."""
        if guidance is None:
            return self._unguided_prediction(x, timesteps, conditioning=conditioning)
        return guidance(self._unguided_prediction, x, timesteps, conditioning=conditioning)

    def _potential_guided_prediction(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        potential_guidance: PotentialGuidanceExtension,
        *,
        conditioning: Any | None,
        guidance: ClassifierFreeGuidance | None,
    ) -> jax.Array:
        """The prediction with its epsilon moved by ``sigma_t w_t g``; see ``prediction``."""
        weight = potential_guidance.scale[...]
        num_timesteps = self.noise_schedule.num_timesteps
        if weight.ndim == 1 and weight.shape[0] != num_timesteps:
            raise ValueError(
                "a weight table needs one entry per timestep, num_timesteps="
                f"{num_timesteps}, got {weight.shape[0]}"
            )
        if potential_guidance.config.evaluated_at == "state":
            prediction = self._model_prediction(
                x, timesteps, conditioning=conditioning, guidance=guidance
            )
            gradient = potential_guidance.gradient(x, t=timesteps)
        else:

            def clean_estimate(
                model: DiffusionModel, state: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                prediction = model._model_prediction(
                    state, timesteps, conditioning=conditioning, guidance=guidance
                )
                clean, _ = model._predictions_from_model_output(prediction, state, timesteps)
                return clean, prediction

            # One forward pass gives the prediction and the clean estimate; the pullback
            # carries the potential's gradient at the clean estimate back to x. nnx.vjp, not
            # jax.vjp, because a model in training mode draws dropout keys, a state update a
            # plain JAX transform refuses. Its return type is the union of the with- and
            # without-aux tuples (has_aux is a plain bool), so the has_aux=True one is named.
            clean, pullback, prediction = cast(
                tuple[jax.Array, Callable[[jax.Array], tuple[Any, jax.Array]], jax.Array],
                nnx.vjp(clean_estimate, self, x, has_aux=True, graph=False),
            )
            _, gradient = pullback(potential_guidance.gradient(clean, t=timesteps))
        gradient = potential_guidance.clip(gradient)

        weight_t = expand_dims_to_match(potential_guidance.scale_at(timesteps), x.ndim)
        shift = self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x.shape
        ) * (weight_t * gradient)
        if self.prediction_type == "epsilon":
            return prediction - shift
        if self.prediction_type == "x0":
            factor = self.sqrt_recipm1_alphas_cumprod
            return prediction + self._extract_into_tensor(factor, timesteps, x.shape) * shift
        if self.prediction_type == "v":
            factor = self.sqrt_recip_alphas_cumprod
            return prediction - self._extract_into_tensor(factor, timesteps, x.shape) * shift
        raise ValueError(f"Unsupported prediction_type: {self.prediction_type}")

    def _unguided_prediction(
        self, x: jax.Array, timesteps: jax.Array, *, conditioning: Any | None
    ) -> jax.Array:
        """Extract the prediction from one forward pass."""
        return extract_model_prediction(self(x, timesteps, conditioning=conditioning))

    def q_sample(
        self,
        x_start: jax.Array,
        t: jax.Array,
        noise: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Sample from the forward diffusion process q(x_t | x_0).

        Args:
            x_start: Starting clean data (x_0)
            t: Timesteps
            noise: Optional pre-generated noise
            rngs: Call-time random number generators (required when ``noise`` is None)

        Returns:
            Noisy samples x_t
        """
        if noise is None:
            noise_key = stream_key(require_rngs(rngs, "DiffusionModel.q_sample"), "noise")
            noise = jax.random.normal(noise_key, x_start.shape)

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
        return pred_x_start, pred_noise

    def _sampling_predictions(
        self,
        model_output: jax.Array,
        x_t: jax.Array,
        t: jax.Array,
        *,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Map backbone output to the ``(pred_x_start, pred_noise)`` a sampling step uses.

        An optional call-time ``x0_projection`` overrides ``self.config.x0_projection`` to
        project the clean-signal estimate (passing ``t``, ``alpha = sqrt_alphas_cumprod[t]`` and
        ``sigma = sqrt_one_minus_alphas_cumprod[t]`` to runtime
        :class:`CleanEstimateProjector` callables), and the noise is re-derived from the
        projected estimate so the pair satisfies
        ``x_t = sqrt(alpha_bar) x_0 + sqrt(1 - alpha_bar) eps``.
        """
        pred_x_start, pred_noise = self._predictions_from_model_output(model_output, x_t, t)
        active_projection = self.config.x0_projection if x0_projection is None else x0_projection
        if active_projection is None:
            return pred_x_start, pred_noise
        index = jnp.asarray(t, dtype=jnp.int32)
        projected = project_clean_estimate(
            pred_x_start,
            active_projection,
            t=t,
            alpha=self.sqrt_alphas_cumprod[index],
            sigma=self.sqrt_one_minus_alphas_cumprod[index],
        )
        return projected, self.predict_noise_from_start(x_t, t, projected)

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
        *,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> dict[str, jax.Array]:
        """Compute the model's predicted mean and variance for x_{t-1}.

        Args:
            model_output: Predicted noise or x_0
            x_t: Noisy input at timestep t
            t: Timesteps
            x0_projection: Optional runtime clean-estimate projector overriding
                ``self.config.x0_projection``.

        Returns:
            dictionary with predicted mean and variance, and the clean-signal estimate after
            the active ``x0_projection``
        """
        pred_x_start, _ = self._sampling_predictions(
            model_output, x_t, t, x0_projection=x0_projection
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
        *,
        rngs: nnx.Rngs | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Sample from the denoising process p(x_{t-1} | x_t).

        Args:
            model_output: Predicted noise
            x_t: Noisy input at timestep t
            t: Timesteps
            rngs: Call-time random number generators
            x0_projection: Optional runtime clean-estimate projector overriding
                ``self.config.x0_projection``.

        Returns:
            Denoised x_{t-1}
        """
        # Get predicted mean and variance
        out = self.p_mean_variance(model_output, x_t, t, x0_projection=x0_projection)

        sample_key = stream_key(require_rngs(rngs, "DiffusionModel.p_sample"), "sample")
        noise = jax.random.normal(sample_key, x_t.shape)

        # Don't add noise for the last step (t=0)
        nonzero_mask = expand_dims_to_match(t != 0, x_t.ndim)

        # Compute x_{t-1} = mean + sigma * z where z is random noise
        pred_prev_sample = out["mean"] + nonzero_mask * jnp.exp(0.5 * out["log_variance"]) * noise

        return pred_prev_sample

    def sample(  # noqa: PLR0913  # diffusion sampling kwargs, guidance and x0_projection
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs | None = None,
        shape: tuple[int, ...] | None = None,
        conditioning: Any | None = None,
        guidance: ClassifierFreeGuidance | None = None,
        potential_guidance: PotentialGuidanceExtension | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Draw samples with the ancestral sampler, one step per timestep.

        The active ``x0_projection`` (call-time override or ``self.config.x0_projection``),
        if set, projects the estimate of the clean signal at each step.

        Args:
            n_samples: Number of samples to draw
            rngs: Optional RNG streams overriding the model-owned RNGs
            shape: Shape of one sample (the configured ``input_shape`` if None)
            conditioning: Optional conditioning of every step, one entry per sample
            guidance: Optional classifier-free guidance towards ``conditioning``; traced, so a
                new scale compiles nothing
            potential_guidance: Optional guidance by the gradient of a log-potential (see
                ``prediction``), whose ``post_process_sample`` then runs once on the samples;
                its arrays are traced, so a new measurement or weight compiles nothing, and its
                modules run in inference mode
            x0_projection: Optional runtime :class:`CleanEstimateProjector` or declarative
                projection config overriding ``self.config.x0_projection`` for this draw

        Returns:
            Samples of shape ``(n_samples, *shape)``
        """
        # Determine shape of samples - use input_shape from config
        sample_shape = self.config.input_shape if shape is None else shape

        active_rngs = require_rngs(rngs, "DiffusionModel.sample")
        key, init_key = jax.random.split(stream_key(active_rngs, "sample"))
        noise = jax.random.normal(init_key, (n_samples, *sample_shape))
        prediction_arguments = {"conditioning": conditioning, "guidance": guidance}
        return run_in_inference_mode(
            _draw_ancestrally,
            self,
            noise,
            key,
            prediction_arguments,
            potential_guidance=potential_guidance,
            x0_projection=x0_projection,
        )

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
        return weight_for_prediction_type(
            jnp.minimum(snr_t, self.snr_gamma), snr_t, self.prediction_type
        )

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
            batch: Input batch (should contain 'x' key with data)
            model_outputs: Unused. A prediction alone does not identify the
                timestep and noise it was produced from.
            rngs: Optional RNG streams overriding the model-owned RNGs
            **kwargs: Additional arguments, ignored

        Returns:
            Dictionary containing canonical loss terms.
        """
        del model_outputs, kwargs

        x = self._extract_data_from_batch(batch, ("x", "data"))
        conditioning: Any | None = None
        loss_mask: jax.Array | None = None
        if isinstance(batch, dict):
            conditioning = batch.get("conditioning")
            loss_mask = batch.get("loss_mask")

        batch_size = x.shape[0]
        active_rngs = require_rngs(rngs, "DiffusionModel.loss_fn")

        num_timesteps = self.noise_schedule.num_timesteps
        t = jax.random.randint(stream_key(active_rngs, "timestep"), (batch_size,), 0, num_timesteps)
        noise = jax.random.normal(stream_key(active_rngs, "noise"), x.shape).astype(x.dtype)

        noisy_x = self.q_sample(x, t, noise=noise)
        forward_out = (
            self(noisy_x, t, conditioning=conditioning)
            if conditioning is not None
            else self(noisy_x, t)
        )
        predicted = extract_model_prediction(forward_out)
        target = self._target_for_prediction_type(x, noise, t)
        loss = self._reduce_diffusion_loss(predicted, target, t, loss_mask)

        return {
            "total_loss": loss,
            f"{self.loss_type}_loss": loss,
            "avg_timestep": jnp.mean(t.astype(jnp.float32)),
        }


def _draw_ancestrally(  # noqa: PLR0913  # the traced arrays of sample, then its options
    model: DiffusionModel,
    x: jax.Array,
    key: jax.Array,
    prediction_arguments: dict[str, Any],
    *,
    potential_guidance: PotentialGuidanceExtension | None = None,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Take ``x`` from the last noise level to the clean sample, one level per step.

    ``potential_guidance`` steers every step and then post-processes the samples once.
    """
    n_samples = x.shape[0]
    levels = jnp.arange(model.noise_schedule.num_timesteps - 1, -1, -1, dtype=jnp.int32)

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def denoise(
        carry: tuple[DiffusionModel, jax.Array, jax.Array], level: jax.Array
    ) -> tuple[DiffusionModel, jax.Array, jax.Array]:
        model, x, key = carry
        key, step_key = jax.random.split(key)
        timesteps = jnp.full((n_samples,), level, dtype=jnp.int32)
        prediction = model.prediction(
            x, timesteps, potential_guidance=potential_guidance, **prediction_arguments
        )
        out = model.p_mean_variance(prediction, x, timesteps, x0_projection=x0_projection)
        noise = jax.random.normal(step_key, x.shape, dtype=x.dtype)
        is_noisy = expand_dims_to_match(timesteps != 0, x.ndim)
        return model, out["mean"] + is_noisy * jnp.exp(0.5 * out["log_variance"]) * noise, key

    samples = denoise((model, x, key), levels)[1]
    if potential_guidance is None:
        return samples
    return potential_guidance.post_process_sample(samples, {})
