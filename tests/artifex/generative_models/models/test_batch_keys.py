"""Every model family names the batch keys it reads when none of them is present."""

from collections.abc import Callable

import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.base import GenerativeModel
from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    DDPMConfig,
    NoiseScheduleConfig,
    PixelCNNConfig,
    RealNVPConfig,
    UNetBackboneConfig,
    WaveNetConfig,
)
from artifex.generative_models.models.autoregressive import PixelCNN, WaveNet
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.flow.real_nvp import RealNVP


def _wavenet(rngs: nnx.Rngs) -> WaveNet:
    """Build a small sequence model."""
    config = WaveNetConfig(
        name="wavenet",
        vocab_size=8,
        sequence_length=4,
        residual_channels=4,
        skip_channels=4,
        num_blocks=1,
        layers_per_block=1,
    )
    return WaveNet(config, rngs=rngs)


def _pixel_cnn(rngs: nnx.Rngs) -> PixelCNN:
    """Build a small image model."""
    config = PixelCNNConfig(
        name="pixel_cnn",
        image_shape=(4, 4, 1),
        hidden_channels=4,
        num_layers=2,
        num_residual_blocks=1,
    )
    return PixelCNN(config, rngs=rngs)


def _real_nvp(rngs: nnx.Rngs) -> RealNVP:
    """Build a small flow."""
    config = RealNVPConfig(
        name="real_nvp",
        coupling_network=CouplingNetworkConfig(
            name="coupling", hidden_dims=(4,), activation="relu"
        ),
        input_dim=2,
        latent_dim=2,
        num_coupling_layers=1,
    )
    return RealNVP(config, rngs=rngs)


def _ddpm(rngs: nnx.Rngs) -> DDPMModel:
    """Build a small diffusion model."""
    config = DDPMConfig(
        name="ddpm",
        backbone=UNetBackboneConfig(
            name="unet",
            hidden_dims=(8,),
            activation="relu",
            in_channels=1,
            out_channels=1,
            channel_mult=(1,),
            num_res_blocks=1,
        ),
        noise_schedule=NoiseScheduleConfig(
            name="schedule",
            num_timesteps=4,
            schedule_type="linear",
            beta_start=1e-4,
            beta_end=0.02,
        ),
        input_shape=(8, 8, 1),
    )
    return DDPMModel(config, rngs=rngs)


@pytest.mark.parametrize("build", [_wavenet, _pixel_cnn, _real_nvp, _ddpm])
def test_a_batch_without_a_known_key_is_reported(
    build: Callable[[nnx.Rngs], GenerativeModel],
) -> None:
    """The error lists the keys the batch has and the keys the model reads."""
    model = build(nnx.Rngs(0, noise=1, timestep=2, sample=3))
    outputs = {"logits": jnp.zeros((1, 4, 8)), "logits_spatial": jnp.zeros((1, 4, 4, 1, 256))}

    with pytest.raises(ValueError, match=r"misspelled.*'x'"):
        if isinstance(model, DDPMModel):
            model.loss_fn(
                {"misspelled": jnp.zeros((1, 4))},
                outputs,
                rngs=nnx.Rngs(0, noise=1, timestep=2, sample=3),
            )
        else:
            model.loss_fn({"misspelled": jnp.zeros((1, 4))}, outputs)
