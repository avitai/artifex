"""DiT (Diffusion Transformer) Model implementation.

Integrates the Diffusion Transformer backbone with the shared :class:`NoiseSchedule`,
:class:`DiffusionSampler`, and :class:`ClassifierFreeGuidance`.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.base import GenerativeModel
from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration import DiTConfig
from artifex.generative_models.core.noise_schedule import create_noise_schedule, NoiseSchedule
from artifex.generative_models.core.sampling.diffusion import (
    DDPMStep,
    DiffusionSampler,
    DiscreteTimeSchedule,
    make_cfg_inference_fn,
    sample_batch_normal,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.models.backbones.dit import DiffusionTransformer


def _create_default_dit_backbone(cfg: DiTConfig, rngs: nnx.Rngs) -> nnx.Module:
    """Create the default DiffusionTransformer backbone from ``cfg``."""
    in_channels = cfg.input_shape[0] if len(cfg.input_shape) >= 1 else 3
    img_size = cfg.input_shape[1] if len(cfg.input_shape) >= 3 else 32
    return DiffusionTransformer(
        img_size=img_size,
        patch_size=cfg.patch_size,
        in_channels=in_channels,
        hidden_size=cfg.hidden_size,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio,
        num_classes=cfg.num_classes,
        dropout_rate=0.0,
        learn_sigma=cfg.learn_sigma,
        rngs=rngs,
    )


def _draw_dit_samples(  # noqa: PLR0913  # compiled loop inputs + DiT sampling options
    model: "DiTModel",
    initial_noise: jax.Array,
    key: jax.Array,
    labels: jax.Array | None,
    cfg_scale: jax.Array,
    *,
    num_steps: int,
    use_cfg: bool,
) -> jax.Array:
    """Run compiled reverse diffusion sampling for :class:`DiTModel`."""
    stepper = DDPMStep(
        noise_schedule=model.noise_schedule,
        prediction_type="epsilon",
        variance_type="learned" if model.learn_sigma else "fixed_large",
    )

    def base_inference(
        xt: jax.Array,
        timesteps: jax.Array,
        *,
        conditioning: Any | None = None,
    ) -> jax.Array:
        return model.backbone(xt, timesteps, conditioning, deterministic=True)

    inference_fn = base_inference
    if use_cfg and labels is not None and model.num_classes is not None:
        null_labels = jnp.full_like(labels, model.num_classes)
        guidance = ClassifierFreeGuidance(unconditional_conditioning=null_labels, scale=cfg_scale)
        if model.learn_sigma:
            # Single doubled 2B pass following DiT forward_with_cfg: apply CFG to the
            # epsilon channels and pass the conditional variance channels through unchanged.
            def guided_with_var(
                xt: jax.Array,
                timesteps: jax.Array,
                *,
                conditioning: Any | None = None,
            ) -> jax.Array:
                cond_out, uncond_out = guidance.double_call(
                    base_inference, xt, timesteps, conditioning=conditioning
                )
                cond_eps, cond_var = jnp.split(cond_out, 2, axis=-1)
                uncond_eps, _ = jnp.split(uncond_out, 2, axis=-1)
                weight = expand_dims_to_match(
                    jnp.asarray(guidance.scale, dtype=cond_eps.dtype), cond_eps.ndim
                )
                eps_guided = uncond_eps + weight * (cond_eps - uncond_eps)
                return jnp.concatenate([eps_guided, cond_var], axis=-1)

            inference_fn = guided_with_var
        else:
            inference_fn = make_cfg_inference_fn(base_inference, guidance)

    spacing = "leading" if num_steps == model.noise_schedule.num_timesteps else "linspace"
    sampler = DiffusionSampler(
        time_schedule=DiscreteTimeSchedule(
            num_train_timesteps=model.noise_schedule.num_timesteps,
            spacing=spacing,
        ),
        stepper=stepper,
        num_steps=num_steps,
    )
    final_step, _ = sampler(inference_fn, initial_noise, key=key, conditioning=labels)
    return final_step.xt


class DiTModel(GenerativeModel):
    """Diffusion model using Transformer backbone instead of U-Net.

    Delegates reverse sampling and noise scheduling to :class:`NoiseSchedule` and
    :class:`DiffusionSampler`.
    """

    def __init__(
        self,
        config: DiTConfig,
        backbone_fn: Callable[[DiTConfig, nnx.Rngs], nnx.Module] | None = None,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize DiT model.

        Args:
            config: DiTConfig with DiT-specific parameters and noise_schedule.
            backbone_fn: Optional custom backbone factory.
            rngs: Random number generators.
        """
        super().__init__(rngs=rngs)
        self.config = config
        self.num_classes = config.num_classes
        self.cfg_scale = config.cfg_scale
        self.learn_sigma = config.learn_sigma
        self.input_dim = config.input_shape

        if len(config.input_shape) >= 3:
            self.in_channels = config.input_shape[0]
            self.img_size = config.input_shape[1]
        elif len(config.input_shape) >= 1:
            self.in_channels = config.input_shape[0]
            self.img_size = 32
        else:
            self.in_channels = 3
            self.img_size = 32

        self.noise_schedule: NoiseSchedule = create_noise_schedule(config.noise_schedule)
        self.betas = self.noise_schedule.betas
        self.alphas = self.noise_schedule.alphas
        self.alphas_cumprod = self.noise_schedule.alphas_cumprod

        factory = _create_default_dit_backbone if backbone_fn is None else backbone_fn
        self.backbone = factory(config, rngs)

    def __call__(
        self,
        x: jax.Array,
        t: jax.Array,
        y: jax.Array | None = None,
        *,
        deterministic: bool = False,
    ) -> jax.Array:
        """Forward pass through DiT model."""
        return self.backbone(x, t, y, deterministic=deterministic)

    def sample(
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs,
        num_steps: int | None = None,
        y: jax.Array | None = None,
        cfg_scale: float | None = None,
        img_size: int | None = None,
    ) -> jax.Array:
        """Generate samples using :class:`DiffusionSampler` inside ``run_in_inference_mode``."""
        actual_img_size = self.img_size if img_size is None else img_size
        steps = self.noise_schedule.num_timesteps if num_steps is None else num_steps
        resolved_cfg = self.cfg_scale if cfg_scale is None else cfg_scale

        key, init_key = jax.random.split(stream_key(rngs, self.rng_collection))
        x_init = sample_batch_normal(
            init_key, (n_samples, actual_img_size, actual_img_size, self.in_channels)
        )
        scale_arr = jnp.asarray(resolved_cfg, dtype=x_init.dtype)
        use_cfg = resolved_cfg > 1.0 and y is not None and self.num_classes is not None

        return run_in_inference_mode(
            _draw_dit_samples,
            self,
            x_init,
            key,
            y,
            scale_arr,
            num_steps=steps,
            use_cfg=use_cfg,
        )
