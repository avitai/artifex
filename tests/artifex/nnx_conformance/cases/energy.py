"""Cases for the energy-based family, ``artifex.generative_models.models.energy``."""

from __future__ import annotations

import jax
from flax import nnx
from substrax.testing.nnx_conformance import Case

from tests.artifex.nnx_conformance.cases.expectations import stored_rngs_view
from tests.artifex.nnx_conformance.cases.inputs import normal


_ENERGY = "artifex.generative_models.models.energy"
_FEATURES, _CHANNELS = 5, 2
_IMAGE = (8, 8, _CHANNELS)


def _network(network_type: str, **fields: object) -> object:
    from artifex.generative_models.core.configuration.energy_config import (  # noqa: PLC0415
        EnergyNetworkConfig,
    )

    return EnergyNetworkConfig(
        name="energy", network_type=network_type, activation="silu", **fields
    )


def _sampling() -> dict[str, object]:
    from artifex.generative_models.core.configuration.energy_config import (  # noqa: PLC0415
        MCMCConfig,
        SampleBufferConfig,
    )

    return {
        "mcmc": MCMCConfig(name="mcmc"),
        "sample_buffer": SampleBufferConfig(name="buffer", capacity=16),
    }


def _stored_and_drawn(module: nnx.Module, samples: jax.Array) -> jax.Array:
    """Store a batch of samples and draw the starts of as many chains."""
    module.update_buffer(samples)
    return module.sample_initial(samples.shape[0], key=jax.random.key(0))


def cases() -> dict[str, Case]:
    """Return the energy-based cases, by the qualified name of the class each builds."""

    from artifex.generative_models.core.configuration.energy_config import (  # noqa: PLC0415
        DeepEBMConfig,
        EBMConfig,
    )
    from artifex.generative_models.models.energy import base, blocks, ebm, mcmc  # noqa: PLC0415

    def mlp_energy(r: nnx.Rngs) -> nnx.Module:
        return base.MLPEnergyFunction(
            [8, 6], input_dim=_FEATURES, activation=nnx.silu, dropout_rate=0.5, rngs=r
        )

    block_options = blocks.EnergyBlockOptions(norm="group", dropout_rate=0.5, use_residual=True)
    ebm_config = EBMConfig(
        name="ebm",
        input_dim=_FEATURES,
        energy_network=_network("mlp", hidden_dims=(8, 6), dropout_rate=0.5),
        **_sampling(),
    )
    deep_config = DeepEBMConfig(
        name="deep_ebm",
        input_shape=_IMAGE,
        energy_network=_network("cnn", hidden_dims=(8, 8)),
        **_sampling(),
    )
    return {
        f"{_ENERGY}.base.MLPEnergyFunction": Case(
            build=mlp_energy,
            inputs=normal(_FEATURES),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        f"{_ENERGY}.base.CNNEnergyFunction": Case(
            build=lambda r: base.CNNEnergyFunction([4, 6], input_channels=_CHANNELS, rngs=r),
            inputs=normal(*_IMAGE),
        ),
        f"{_ENERGY}.base.EnergyBasedModel": Case(
            build=lambda r: base.EnergyBasedModel(mlp_energy(r), rngs=r),
            inputs=normal(_FEATURES),
            has_dropout=True,
            rng_streams=("dropout",),
            expectations=stored_rngs_view(),
        ),
        f"{_ENERGY}.blocks.EnergyBlock": Case(
            build=lambda r: blocks.conv_block((_CHANNELS, 4), block_options, stride=2, rngs=r),
            inputs=normal(*_IMAGE),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        f"{_ENERGY}.ebm.DeepCNNEnergyFunction": Case(
            build=lambda r: ebm.DeepCNNEnergyFunction([8, 8], input_channels=_CHANNELS, rngs=r),
            inputs=normal(*_IMAGE),
        ),
        f"{_ENERGY}.ebm.EBM": Case(
            build=lambda r: ebm.EBM(ebm_config, rngs=r),
            inputs=normal(_FEATURES),
            has_dropout=True,
            rng_streams=("dropout",),
            expectations=stored_rngs_view(),
        ),
        f"{_ENERGY}.ebm.DeepEBM": Case(
            build=lambda r: ebm.DeepEBM(deep_config, rngs=r),
            inputs=normal(*_IMAGE),
            expectations=stored_rngs_view(),
        ),
        f"{_ENERGY}.mcmc.SampleBuffer": Case(
            build=lambda r: mcmc.SampleBuffer((_FEATURES,), capacity=16),
            inputs=normal(_FEATURES),
            call=_stored_and_drawn,
            is_rowwise=False,
            is_differentiable=False,
        ),
    }


EXEMPT: dict[str, str] = {
    f"{_ENERGY}.base.EnergyFunction": (
        "base class whose __call__ raises NotImplementedError; each subclass's case runs it"
    ),
}
