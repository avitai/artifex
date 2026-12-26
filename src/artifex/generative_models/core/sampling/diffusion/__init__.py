"""Model-independent diffusion sampler, time schedules, and swappable steppers.

Follows the separation of concerns of ``google/hackable_diffusion`` (Apache-2.0,
commit ``d8b5ca4``):

1. A :class:`TimeSchedule` discretises time and derives every per-step key once from
   one parent key (``jax.random.split(key, num_steps)``), keeping the PRNG tree wide
   and carrying no key in the scan state.
2. A :class:`SamplerStep` implements the algorithm transition (``initialize``,
   ``update``, ``finalize``) independently of any model class.
3. :class:`DiffusionSampler` runs the reverse chain inside a single ``jax.lax.scan``
   followed by ``stepper.finalize``, and :class:`DiffusionSamplerWithEarlyStopping`
   runs a ``jax.lax.while_loop`` with per-element freezing.
"""

from artifex.generative_models.core.sampling.diffusion.sampler import (
    build_diffusion_sampler,
    DiffusionSampler,
    DiffusionSamplerWithEarlyStopping,
)
from artifex.generative_models.core.sampling.diffusion.schedules import (
    ContinuousTimeSchedule,
    convert_discrete_prediction,
    convert_sigma_prediction,
    DDPMVarianceType,
    DiffusionStep,
    discrete_timesteps,
    DiscretePredictionType,
    DiscreteTimeSchedule,
    DPMSolverType,
    EarlyStoppingFn,
    InferenceFn,
    KarrasTimeSchedule,
    make_cfg_inference_fn,
    make_scaled_sigma_inference_fn,
    sample_batch_normal,
    scale_sigma_model_input,
    SigmaPredictionType,
    StepInfo,
    TimeSchedule,
    TimestepSpacing,
    UpdateConditioningFn,
)
from artifex.generative_models.core.sampling.diffusion.steppers import (
    DDIMStep,
    DDPMStep,
    DPMSolver2MStep,
    EDMEulerStep,
    EDMHeunStep,
    EulerAncestralStep,
    FlowEulerStep,
    SamplerStep,
    VESDEStep,
)


__all__ = [
    "ContinuousTimeSchedule",
    "DDIMStep",
    "DDPMStep",
    "DDPMVarianceType",
    "DPMSolver2MStep",
    "DPMSolverType",
    "DiffusionSampler",
    "DiffusionSamplerWithEarlyStopping",
    "DiffusionStep",
    "DiscretePredictionType",
    "DiscreteTimeSchedule",
    "EDMEulerStep",
    "EDMHeunStep",
    "EarlyStoppingFn",
    "EulerAncestralStep",
    "FlowEulerStep",
    "InferenceFn",
    "KarrasTimeSchedule",
    "SamplerStep",
    "SigmaPredictionType",
    "StepInfo",
    "TimeSchedule",
    "TimestepSpacing",
    "UpdateConditioningFn",
    "VESDEStep",
    "build_diffusion_sampler",
    "convert_discrete_prediction",
    "convert_sigma_prediction",
    "discrete_timesteps",
    "make_cfg_inference_fn",
    "make_scaled_sigma_inference_fn",
    "sample_batch_normal",
    "scale_sigma_model_input",
]
