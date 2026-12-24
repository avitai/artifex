"""The gradient limit of the chains that train an energy model."""

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy.ebm import EBM


def test_the_configured_clip_bounds_the_chain() -> None:
    """``clip_value`` limits how far one step moves a sample."""

    def moved(clip_value: float) -> jax.Array:
        config = EBMConfig(
            name="model",
            input_dim=3,
            energy_network=EnergyNetworkConfig(name="network", hidden_dims=(4,), activation="gelu"),
            mcmc=MCMCConfig(
                name="chains", n_steps=1, step_size=1.0, noise_scale=0.0, clip_value=clip_value
            ),
            sample_buffer=SampleBufferConfig(name="buffer", capacity=8),
        )
        model = EBM(config, rngs=nnx.Rngs(0))
        model.train_step({"data": jnp.ones((2, 3))}, rngs=nnx.Rngs(1))
        return model.sample_buffer.samples[:2]

    step = jnp.abs(moved(1e-3) - moved(1e-6))

    assert 0.0 < step.max() <= 1e-3 + 1e-6 + jnp.finfo(jnp.float32).eps
