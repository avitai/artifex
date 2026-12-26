"""Sampling methods for generative models.

This package provides implementations of various sampling methods used in generative models,
including MCMC samplers, SDE solvers, and other specialized sampling techniques.
"""

from artifex.generative_models.core.sampling.blackjax_samplers import (
    hmc_sampling,
    mala_sampling,
    nuts_sampling,
)
from artifex.generative_models.core.sampling.diagnostics import effective_sample_size
from artifex.generative_models.core.sampling.diffusion import (
    build_diffusion_sampler,
    ContinuousTimeSchedule,
    convert_discrete_prediction,
    convert_sigma_prediction,
    DDIMStep,
    DDPMStep,
    DiffusionSampler,
    DiffusionSamplerWithEarlyStopping,
    DiffusionStep,
    discrete_timesteps,
    DiscreteTimeSchedule,
    DPMSolver2MStep,
    EDMEulerStep,
    EDMHeunStep,
    EulerAncestralStep,
    FlowEulerStep,
    KarrasTimeSchedule,
    make_cfg_inference_fn,
    make_scaled_sigma_inference_fn,
    sample_batch_normal,
    SamplerStep,
    scale_sigma_model_input,
    StepInfo,
    TimeSchedule,
    VESDEStep,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import (
    inference_view,
    run_in_inference_mode,
)
from artifex.generative_models.core.sampling.mcmc import mcmc_sampling
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)
from artifex.generative_models.core.sampling.sde import (
    euler_maruyama_step,
    milstein_step,
    sde_sampling,
)
from artifex.generative_models.core.sampling.tokens import decode_tokens, sample_token


__all__ = [
    # BlackJAX samplers
    "effective_sample_size",
    "hmc_sampling",
    "mala_sampling",
    "nuts_sampling",
    # Diffusion sampling
    "ContinuousTimeSchedule",
    "DDIMStep",
    "DDPMStep",
    "DPMSolver2MStep",
    "DiffusionSampler",
    "DiffusionSamplerWithEarlyStopping",
    "DiffusionStep",
    "DiscreteTimeSchedule",
    "EDMEulerStep",
    "EDMHeunStep",
    "EulerAncestralStep",
    "FlowEulerStep",
    "KarrasTimeSchedule",
    "SamplerStep",
    "StepInfo",
    "TimeSchedule",
    "VESDEStep",
    "build_diffusion_sampler",
    "convert_discrete_prediction",
    "convert_sigma_prediction",
    "discrete_timesteps",
    "make_cfg_inference_fn",
    "make_scaled_sigma_inference_fn",
    "sample_batch_normal",
    "scale_sigma_model_input",
    # Guidance
    "ClassifierFreeGuidance",
    # Inference mode
    "inference_view",
    "run_in_inference_mode",
    # MCMC
    "mcmc_sampling",
    # Clean-signal projection
    "CleanEstimateProjector",
    "project_clean_estimate",
    # SDE solvers
    "euler_maruyama_step",
    "milstein_step",
    "sde_sampling",
    # Tokens
    "decode_tokens",
    "sample_token",
]
