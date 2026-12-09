"""Guidance techniques for diffusion models.

This module implements various guidance methods including classifier-free guidance,
classifier guidance, and other conditional generation techniques.
"""

from typing import Any, cast

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.models.diffusion.base import DiffusionModel
from artifex.generative_models.training.utils import extract_model_prediction


class ClassifierFreeGuidance:
    """Classifier-free guidance for conditional diffusion models.

    This implements the classifier-free guidance technique that allows
    trading off between sample diversity and adherence to conditioning.
    """

    def __init__(self, guidance_scale: float = 7.5, unconditional_conditioning: Any | None = None):
        """Initialize classifier-free guidance.

        Args:
            guidance_scale: Guidance strength (higher = more conditioning)
            unconditional_conditioning: Unconditional conditioning token/embedding
        """
        self.guidance_scale = guidance_scale
        self.unconditional_conditioning = unconditional_conditioning

    def __call__(
        self,
        model: DiffusionModel,
        x: jax.Array,
        t: jax.Array,
        conditioning: Any,
        **kwargs,
    ) -> jax.Array:
        """Apply classifier-free guidance.

        Args:
            model: Diffusion model
            x: Noisy input
            t: Timesteps
            conditioning: Conditional information
            **kwargs: Additional model arguments

        Returns:
            Guided noise prediction
        """
        # Get conditional and unconditional predictions in model.prediction_type space
        # (affine combinations at fixed (x, t) commute with epsilon <-> x0 <-> v conversions).
        cond_output = model(x, t, conditioning=conditioning, **kwargs)
        cond_pred = extract_model_prediction(cond_output)

        uncond_output = model(x, t, conditioning=self.unconditional_conditioning, **kwargs)
        uncond_pred = extract_model_prediction(uncond_output)

        return uncond_pred + self.guidance_scale * (cond_pred - uncond_pred)


class ClassifierGuidance:
    """Classifier guidance for diffusion models.

    Uses a pre-trained classifier to guide the generation process
    towards desired classes.
    """

    def __init__(
        self, classifier: nnx.Module, guidance_scale: float = 1.0, class_label: int | None = None
    ):
        """Initialize classifier guidance.

        Args:
            classifier: Pre-trained classifier model
            guidance_scale: Guidance strength
            class_label: Target class label for guidance
        """
        self.classifier = classifier
        self.guidance_scale = guidance_scale
        self.class_label = class_label

    def __call__(
        self,
        model: DiffusionModel,
        x: jax.Array,
        t: jax.Array,
        *,
        class_label: int | None = None,
        **kwargs,
    ) -> jax.Array:
        """Apply classifier guidance.

        Args:
            model: Diffusion model
            x: Noisy input
            t: Timesteps
            class_label: Target class (overrides self.class_label)
            **kwargs: Additional model arguments

        Returns:
            Guided noise prediction
        """
        target_class = class_label if class_label is not None else self.class_label

        if target_class is None:
            raise ValueError("No target class specified for classifier guidance")

        # Convert raw model prediction to noise space before applying the score shift
        # eps_hat = eps - s * sqrt(1 - alpha_bar_t) * grad_x log p(y | x) (Dhariwal & Nichol,
        # NeurIPS 2021, Algorithm 2), then convert back into model.prediction_type.
        model_output = model(x, t, **kwargs)
        raw_pred = extract_model_prediction(model_output)
        _, pred_eps = model._predictions_from_model_output(
            raw_pred,
            x,
            t,
            clip_denoised=False,
        )

        # Compute classifier gradient in eval mode
        eval_classifier = nnx.view(
            self.classifier,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )

        def classifier_fn(x_input: jax.Array) -> jax.Array:
            x_scaled = self._scale_for_classifier(x_input)
            logits = eval_classifier(x_scaled)
            return logits[..., target_class]

        # Sum per-sample target-class scores so each example receives its exact
        # unscaled input gradient independent of batch size B.
        grad_fn = jax.grad(lambda x_input: jnp.sum(classifier_fn(x_input)))
        classifier_grad = grad_fn(x)

        sqrt_one_minus_alpha_bar_t = model._extract_into_tensor(
            model.sqrt_one_minus_alphas_cumprod,
            t,
            x.shape,
        )
        guided_eps = pred_eps - self.guidance_scale * sqrt_one_minus_alpha_bar_t * classifier_grad

        if model.prediction_type == "epsilon":
            return guided_eps
        guided_x0 = model.predict_start_from_noise(x, t, guided_eps)
        if model.prediction_type == "x0":
            return guided_x0
        return model.predict_v(guided_x0, t, guided_eps)

    def _scale_for_classifier(self, x: jax.Array) -> jax.Array:
        """Scale input for classifier (typically to [0, 1] range).

        Args:
            x: Input tensor (typically in [-1, 1] range)

        Returns:
            Scaled tensor for classifier
        """
        return (x + 1.0) / 2.0


class GuidedDiffusionModel(DiffusionModel):
    """Diffusion model with built-in guidance support.

    This extends the base diffusion model to support various guidance
    techniques during generation.

    Uses the polymorphic backbone system - backbone type is determined
    by config.backbone.backbone_type discriminator.
    """

    def __init__(  # noqa: PLR0913
        self,
        config: Any,
        *,
        rngs: nnx.Rngs,
        backbone: nnx.Module | None = None,
        guidance_method: str | None = None,
        guidance_scale: float = 7.5,
        classifier: nnx.Module | None = None,
    ):
        """Initialize guided diffusion model.

        Args:
            config: Model configuration with nested BackboneConfig (or ``backbone=None``
                when an explicit ``backbone`` module is injected).
            rngs: Random number generators
            backbone: Optional pre-built ``nnx.Module`` denoiser backbone
            guidance_method: Type of guidance ("classifier_free", "classifier", None)
            guidance_scale: Guidance strength
            classifier: Classifier for classifier guidance
        """
        super().__init__(config, rngs=rngs, backbone=backbone)

        self.guidance_method = guidance_method
        self.guidance_scale = guidance_scale

        # Initialize guidance
        if guidance_method == "classifier_free":
            self.guidance = ClassifierFreeGuidance(
                guidance_scale=guidance_scale,
                unconditional_conditioning=getattr(config, "unconditional_token", None),
            )
        elif guidance_method == "classifier":
            if classifier is None:
                raise ValueError("Classifier required for classifier guidance")
            self.guidance = ClassifierGuidance(classifier=classifier, guidance_scale=guidance_scale)
        else:
            self.guidance = None

    def guided_sample_step(
        self,
        x: jax.Array,
        t: jax.Array,
        conditioning: Any | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Single sampling step with guidance.

        Args:
            x: Current sample
            t: Timesteps
            conditioning: Conditioning information
            **kwargs: Additional arguments

        Returns:
            Guided noise prediction
        """
        if self.guidance is None:
            # No guidance - use standard model
            output = self(x, t, **kwargs)
            return extract_model_prediction(output)

        elif isinstance(self.guidance, ClassifierFreeGuidance):
            return self.guidance(self, x, t, conditioning, **kwargs)

        elif isinstance(self.guidance, ClassifierGuidance):
            return self.guidance(self, x, t, **kwargs)

        else:
            raise ValueError(f"Unknown guidance type: {type(self.guidance)}")

    def generate(
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs | None = None,
        conditioning: Any | None = None,
        shape: tuple[int, ...] | None = None,
        clip_denoised: bool = True,
        **kwargs: Any,
    ) -> jax.Array:
        """Generate samples with guidance.

        Args:
            n_samples: Number of samples to generate
            rngs: Random number generators
            conditioning: Conditioning information for guided generation
            shape: Sample shape
            clip_denoised: Whether to clip denoised samples
            **kwargs: Additional keyword arguments

        Returns:
            Generated samples
        """
        # Determine shape of samples
        if shape is None:
            config_shape = getattr(
                self.config,
                "input_shape",
                getattr(self.config, "data_shape", None),
            )
            sample_shape = (
                (32, 32, 3) if config_shape is None else tuple(int(dim) for dim in config_shape)
            )
        else:
            sample_shape = shape

        # Thread the sampling key locally to keep the denoising loop compatible
        # with traced execution instead of mutating model-owned RNG state each step.
        active_rngs = self.rngs if rngs is None else rngs
        sample_key = active_rngs.sample()
        sample_key, init_key = jax.random.split(sample_key)

        # Generate initial noise
        img = jax.random.normal(init_key, (n_samples, *sample_shape))

        # Get number of timesteps
        num_timesteps = self.noise_schedule.num_timesteps
        eval_self = nnx.view(
            self,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )

        # Iterate through timesteps in reverse
        for t in range(num_timesteps - 1, -1, -1):
            # Broadcast timestep to batch dimension
            timesteps = jnp.full((n_samples,), t, dtype=jnp.int32)

            # Get guided model output in deterministic eval mode
            guided_noise = eval_self.guided_sample_step(
                img, timesteps, conditioning, rngs=rngs, **kwargs
            )

            # Sample from p(x_{t-1} | x_t) using the guided prediction and an
            # explicitly threaded key rather than self.rngs mutation.
            sample_key, step_key = jax.random.split(sample_key)
            out = eval_self.p_mean_variance(
                guided_noise,
                img,
                timesteps,
                clip_denoised=clip_denoised,
            )
            noise = jax.random.normal(step_key, img.shape)
            nonzero_mask = (timesteps != 0).reshape((-1,) + (1,) * (len(img.shape) - 1))
            nonzero_mask = jnp.broadcast_to(nonzero_mask, img.shape)
            img = out["mean"] + nonzero_mask * jnp.exp(0.5 * out["log_variance"]) * noise

        return img


class ConditionalDiffusionMixin:
    """Mixin for adding conditional generation capabilities.

    This can be mixed into any diffusion model to add conditioning support.

    Follows Principle #4: Methods take configs, NOT individual parameters.
    The config must have a conditioning_dim field (e.g., ConditionalDiffusionConfig).
    """

    def __init__(self, config, *, rngs: nnx.Rngs):
        """Initialize conditional diffusion capabilities.

        Args:
            config: Configuration with conditioning_dim field (e.g., ConditionalDiffusionConfig)
            rngs: Random number generators
        """
        parent_init = cast(Any, super().__init__)
        parent_init(config, rngs=rngs)
        self.conditioning_dim = getattr(config, "conditioning_dim", None)

        # Initialize conditioning projection if needed
        backbone = getattr(self, "backbone", None)
        if self.conditioning_dim is not None and backbone is not None:
            # Add conditioning projection to backbone if it doesn't have one
            if not hasattr(backbone, "conditioning_proj"):
                # This would need to be adapted based on the specific backbone
                pass

    def __call__(
        self,
        x: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: jax.Array | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Forward pass with conditioning.

        Note: Use model.train() for training mode and model.eval() for evaluation mode.

        Args:
            x: Input data
            timesteps: Diffusion timesteps
            conditioning: Conditioning information
            **kwargs: Additional arguments

        Returns:
            Model outputs
        """
        parent_call = cast(Any, getattr(super(), "__call__"))
        return cast(dict[str, Any], parent_call(x, timesteps, conditioning=conditioning, **kwargs))


def apply_guidance(
    noise_pred_cond: jax.Array, noise_pred_uncond: jax.Array, guidance_scale: float
) -> jax.Array:
    """Apply classifier-free guidance to noise predictions.

    Args:
        noise_pred_cond: Conditional noise prediction
        noise_pred_uncond: Unconditional noise prediction
        guidance_scale: Guidance strength

    Returns:
        Guided noise prediction
    """
    return noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)


def linear_guidance_schedule(
    step: int, total_steps: int, start_scale: float = 1.0, end_scale: float = 7.5
) -> jax.Array:
    """Linear guidance scale schedule.

    Args:
        step: Current step
        total_steps: Total number of steps
        start_scale: Starting guidance scale
        end_scale: Ending guidance scale

    Returns:
        Guidance scale for current step
    """
    alpha = jnp.asarray(step, dtype=jnp.float32) / jnp.asarray(total_steps, dtype=jnp.float32)
    return jnp.asarray(start_scale, dtype=jnp.float32) + alpha * (
        jnp.asarray(end_scale, dtype=jnp.float32) - jnp.asarray(start_scale, dtype=jnp.float32)
    )


def cosine_guidance_schedule(
    step: int, total_steps: int, start_scale: float = 1.0, end_scale: float = 7.5
) -> jax.Array:
    """Cosine guidance scale schedule.

    Args:
        step: Current step
        total_steps: Total number of steps
        start_scale: Starting guidance scale
        end_scale: Ending guidance scale

    Returns:
        Guidance scale for current step
    """
    alpha = 0.5 * (
        1
        + jnp.cos(
            jnp.pi
            * jnp.asarray(step, dtype=jnp.float32)
            / jnp.asarray(total_steps, dtype=jnp.float32)
        )
    )
    return jnp.asarray(end_scale, dtype=jnp.float32) + alpha * (
        jnp.asarray(start_scale, dtype=jnp.float32) - jnp.asarray(end_scale, dtype=jnp.float32)
    )
