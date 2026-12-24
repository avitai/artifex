"""Score-based diffusion models.

Implementation of score-based diffusion model for generating samples from the
data distribution by solving the reverse SDE.
"""

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.base import require_rngs
from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration import ScoreDiffusionConfig
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjection,
    CleanEstimateProjector,
    project_clean_estimate,
)
from artifex.generative_models.core.sampling.sde import sde_sampling, Time
from artifex.generative_models.models.diffusion.base import DiffusionModel


class ScoreDiffusionModel(DiffusionModel):
    """Score-based diffusion model.

    This model is based on score matching principles where the model
    predicts the score (gradient of log-likelihood) instead of noise directly.

    Uses nested ScoreDiffusionConfig with:
    - backbone: BackboneConfig (polymorphic) for the denoising network
    - noise_schedule: NoiseScheduleConfig for the diffusion schedule
    - sigma_min: Minimum noise level
    - sigma_max: Maximum noise level
    - score_scaling: Score function scaling factor

    Backbone type is determined by config.backbone.backbone_type discriminator.
    """

    def __init__(
        self,
        config: ScoreDiffusionConfig,
        *,
        rngs: nnx.Rngs,
        backbone: nnx.Module | None = None,
    ):
        """Initialize the score diffusion model.

        Args:
            config: ScoreDiffusionConfig with nested backbone and noise_schedule configs.
                    The backbone field accepts any BackboneConfig type and the
                    appropriate backbone is created based on backbone_type.
            rngs: Random number generators for initialization.
            backbone: Optional custom Flax NNX denoising backbone injected directly
                when ``config.backbone is None``.

        Raises:
            ValueError: If ``config.prediction_type != 'epsilon'`` or
                ``config.snr_gamma is not None``.
        """
        if config.prediction_type != "epsilon":
            raise ValueError(
                "ScoreDiffusionModel only supports score matching with "
                f"prediction_type='epsilon', got '{config.prediction_type}'"
            )
        if config.snr_gamma is not None:
            raise ValueError(
                "ScoreDiffusionModel does not support Min-SNR-gamma weighting "
                f"(expected snr_gamma=None, got {config.snr_gamma})"
            )

        # Initialize parent class - handles backbone and noise schedule
        super().__init__(config, rngs=rngs, backbone=backbone)

        # Extract score-specific parameters from config
        self.sigma_min = config.sigma_min
        self.sigma_max = config.sigma_max
        self.score_scaling = config.score_scaling

        # Use input_shape from config
        self.input_dim = config.input_shape

    def score(self, x: jax.Array, t: jax.Array) -> jax.Array:
        """Compute the score function.

        Args:
            x: Input samples
            t: Time steps

        Returns:
            Score values
        """
        # Convert time to noise level
        sigma = self._get_sigma(t)

        # Expand sigma for proper broadcasting with input dimensions
        sigma_expanded = expand_dims_to_match(sigma, x.ndim)

        # Scale input by sigma
        scaled_x = x / sigma_expanded

        # Get score from model
        score_pred = self.denoise(scaled_x, t)

        # Scale score appropriately
        return score_pred * self.score_scaling / sigma_expanded

    def _get_sigma(self, t: jax.Array) -> jax.Array:
        """Get noise level sigma for time t.

        Args:
            t: Time steps in [0, 1]

        Returns:
            Noise levels
        """
        # Log-linear interpolation between sigma_min and sigma_max
        log_sigma_min = jnp.log(self.sigma_min)
        log_sigma_max = jnp.log(self.sigma_max)

        log_sigma = log_sigma_min + t * (log_sigma_max - log_sigma_min)
        return jnp.exp(log_sigma)

    def loss(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Denoising score matching weighted by ``sigma**2``.

        ``mean((sigma * score(x + sigma z, t) + z)**2)`` with ``t`` uniform on ``[0, 1]``, as
        score_sde (Song et al., ICLR 2021) ``losses.get_sde_loss_fn`` without likelihood
        weighting. The weighting ``sigma**2`` (Song and Ermon, NeurIPS 2019) keeps the term of
        every noise level of order one.

        Args:
            x: Input samples.
            rngs: Random number generators.

        Returns:
            Loss value.
        """
        active_rngs = require_rngs(rngs, "ScoreDiffusionModel.loss")

        batch_size = x.shape[0]

        # Sample random time steps
        t = jax.random.uniform(stream_key(active_rngs, "timestep"), (batch_size,))

        # Get noise level and expand for broadcasting
        sigma = self._get_sigma(t)
        sigma_expanded = expand_dims_to_match(sigma, x.ndim)

        # Add isotropic Gaussian noise matching the reverse SDE prior
        eps = jax.random.normal(stream_key(active_rngs, "noise"), x.shape, dtype=x.dtype)
        noisy_x = x + sigma_expanded * eps

        # Predict score
        score_pred = self.score(noisy_x, t)

        return jnp.mean((sigma_expanded * score_pred + eps) ** 2)

    def sample(
        self,
        n_samples: int,
        *,
        rngs: nnx.Rngs | None = None,
        num_steps: int = 1000,
        return_trajectory: bool = False,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Draw samples by integrating the reverse variance-exploding SDE.

        Euler-Maruyama from ``t = 1`` to ``t = 0`` in ``num_steps`` equal steps, as in score_sde
        (Song et al., ICLR 2021) ``sde_lib.VESDE`` with ``sampling.EulerMaruyamaPredictor``: the
        reverse SDE is ``dx = -g(t)**2 score(x, t) dt + g(t) dW``, where
        ``g(t)**2 = d(sigma(t)**2)/dt = 2 sigma(t)**2 log(sigma_max / sigma_min)``. In the
        forward time ``s = 1 - t`` the drift is ``g**2 score``, and ``sde_sampling`` runs every
        step in one ``jax.lax.scan``. The active ``x0_projection`` (call-time override or
        config default) applies to the Tweedie estimate ``x + sigma**2 score`` of the clean
        signal, and the score is re-derived from the projected estimate.

        Args:
            n_samples: Number of samples to generate.
            rngs: Random number generators. The ``sample`` stream draws the initial noise and
                the ``noise`` stream the key of the steps.
            num_steps: Number of integration steps.
            return_trajectory: Whether to return every state rather than the last.
            x0_projection: Optional call-time clean-estimate projection or projector
                callable overriding ``config.x0_projection``.

        Returns:
            The samples, of shape ``(n_samples, *input_shape)``. With ``return_trajectory``,
            the initial noise followed by the state after each step, of shape
            ``(num_steps + 1, n_samples, *input_shape)``.
        """
        active_rngs = require_rngs(rngs, "ScoreDiffusionModel.sample")

        noise = jax.random.normal(stream_key(active_rngs, "sample"), (n_samples, *self.input_dim))
        return run_in_inference_mode(
            _integrate_reverse_sde,
            self,
            noise,
            stream_key(active_rngs, "noise"),
            num_steps=num_steps,
            return_trajectory=return_trajectory,
            x0_projection=x0_projection,
        )

    def _project_score(
        self,
        score: jax.Array,
        x: jax.Array,
        t: jax.Array,
        *,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Apply the active ``x0_projection`` to the score through its Tweedie estimate.

        For the variance-exploding process the clean-signal estimate is
        ``x0 = x + sigma**2 score``, so the projected score is ``(P(x0) - x) / sigma**2``; the
        projector gets ``alpha = 1`` with the step's ``sigma``.
        """
        projection = self.config.x0_projection if x0_projection is None else x0_projection
        if projection is None:
            return score
        sigma = self._get_sigma(t)
        sigma_squared = expand_dims_to_match(sigma**2, x.ndim)
        clean = project_clean_estimate(
            x + sigma_squared * score,
            projection,
            t=t,
            alpha=jnp.ones_like(sigma),
            sigma=sigma,
        )
        return (clean - x) / sigma_squared

    def denoise(self, x: jax.Array, t: jax.Array) -> jax.Array:
        """Predict denoised output.

        Args:
            x: Noisy input
            t: Time steps

        Returns:
            Denoised output
        """
        # Use the backbone network to predict score
        return self.backbone(x, t)


def _integrate_reverse_sde(  # noqa: PLR0913  # mirrors ScoreDiffusionModel.sample options
    model: ScoreDiffusionModel,
    noise: jax.Array,
    key: jax.Array,
    *,
    num_steps: int,
    return_trajectory: bool,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Integrate the reverse variance-exploding SDE from ``noise`` scaled to ``sigma_max``."""
    n_samples = noise.shape[0]
    log_ratio = jnp.log(model.sigma_max / model.sigma_min)

    def time_of(forward_time: Time) -> jax.Array:
        return jnp.full((n_samples,), 1.0 - forward_time)

    def drift(state: jax.Array, forward_time: Time) -> jax.Array:
        t = time_of(forward_time)
        g_squared = 2.0 * log_ratio * model._get_sigma(t) ** 2
        score = model._project_score(
            model.score(state, t),
            state,
            t,
            x0_projection=x0_projection,
        )
        return expand_dims_to_match(g_squared, state.ndim) * score

    def diffusion(state: jax.Array, forward_time: Time) -> jax.Array:
        g = model._get_sigma(time_of(forward_time)) * jnp.sqrt(2.0 * log_ratio)
        return expand_dims_to_match(g, state.ndim)

    result = sde_sampling(
        drift,
        diffusion,
        noise * model.sigma_max,
        (0.0, 1.0),
        key=key,
        n_steps=num_steps,
        return_trajectory=return_trajectory,
    )
    if isinstance(result, tuple):
        trajectory, _ = result
        return trajectory
    return result
