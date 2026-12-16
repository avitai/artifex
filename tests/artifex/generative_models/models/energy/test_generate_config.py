"""``generate`` runs the chain its model is configured with."""

import numpy as np
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EBMConfig,
    EnergyNetworkConfig,
    MCMCConfig,
    SampleBufferConfig,
)
from artifex.generative_models.models.energy.ebm import DeepEBM, EBM


_CHAIN = {
    "n_steps": 3,
    "step_size": 0.1,
    "noise_scale": 0.01,
    "clip_value": 0.02,
    "temperature": 1.0,
}
_OPTION = {"clip_value": "grad_clip"}
_CHANGES = {
    "n_steps": 5,
    "step_size": 0.2,
    "noise_scale": 0.05,
    "clip_value": 0.001,
    "temperature": 50.0,
}


def _samples(model_class: type[EBM], chain: dict[str, float], **options: float) -> np.ndarray:
    """Draw from a model configured with ``chain``, always from the same weights and keys."""
    is_deep = model_class is DeepEBM
    shape = (4, 4, 1) if is_deep else (3,)
    network = EnergyNetworkConfig(
        name="network",
        network_type="cnn" if is_deep else "mlp",
        hidden_dims=(8,),
        activation="silu",
    )
    parts = {
        "name": "model",
        "energy_network": network,
        "mcmc": MCMCConfig(name="chains", **chain),
        "sample_buffer": SampleBufferConfig(name="buffer", capacity=8),
    }
    config = (
        DeepEBMConfig(input_shape=shape, **parts) if is_deep else EBMConfig(input_dim=3, **parts)
    )
    model = model_class(config, rngs=nnx.Rngs(0))
    return np.asarray(model.generate(2, shape=shape, rngs=nnx.Rngs(1), **options))


@pytest.mark.parametrize("model_class", [EBM, DeepEBM])
@pytest.mark.parametrize("setting", sorted(_CHANGES))
def test_a_configured_setting_equals_the_same_option(model_class: type[EBM], setting: str) -> None:
    """A setting acts from the configuration, and an option of the call replaces it."""
    changed = _CHANGES[setting]

    configured = _samples(model_class, {**_CHAIN, setting: changed})
    passed = _samples(model_class, _CHAIN, **{_OPTION.get(setting, setting): changed})

    np.testing.assert_array_equal(configured, passed)
    assert not np.array_equal(configured, _samples(model_class, _CHAIN))
