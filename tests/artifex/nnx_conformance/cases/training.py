"""Cases for the training objectives, ``artifex.generative_models.training``.

A family trainer and its objective are modules because their extensions may hold state. Each case
gives them an extension with a parameter, so the checks cover what they hold, and a small model
of the family. Their outputs are a loss and metrics, means over the batch.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.testing.nnx_conformance import Case
from substrax.typing import PyTree

from tests.artifex.nnx_conformance.cases.inputs import integers, normal


_TRAINING = "artifex.generative_models.training"
_FEATURES, _LENGTH, _VOCAB = 4, 6, 5


class _Autoencoder(nnx.Module):
    """A deterministic VAE that returns the family's output dictionary."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.encoder = nnx.Linear(_FEATURES, _FEATURES, rngs=rngs)
        self.decoder = nnx.Linear(_FEATURES // 2, _FEATURES, rngs=rngs)

    def __call__(self, x: jax.Array) -> dict[str, jax.Array]:
        mean, log_var = jnp.split(self.encoder(x), 2, axis=-1)
        return {"reconstructed": self.decoder(mean), "mean": mean, "log_var": log_var}


class _TokenModel(nnx.Module):
    """A per-token model that returns the family's output dictionary."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.output = nnx.Linear(_VOCAB, _VOCAB, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        *,
        mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        del mask, rngs
        return {"logits": self.output(jax.nn.one_hot(x, _VOCAB))}


def _vae_loss(trainer: nnx.Module, x: jax.Array) -> PyTree:
    return trainer.compute_loss(_Autoencoder(rngs=nnx.Rngs(0)), {"data": x}, 1)


def _vae_objective(objective: nnx.Module, x: jax.Array) -> PyTree:
    return objective(_Autoencoder(rngs=nnx.Rngs(0)), {"data": x}, None, 1)


def _token_loss(trainer: nnx.Module, tokens: jax.Array) -> PyTree:
    return trainer.compute_loss(_TokenModel(rngs=nnx.Rngs(0)), {"input_ids": tokens}, 1)


def _token_objective(objective: nnx.Module, tokens: jax.Array) -> PyTree:
    return objective(_TokenModel(rngs=nnx.Rngs(0)), {"input_ids": tokens}, None, 1)


def cases() -> dict[str, Case]:
    """Return the training cases, by the qualified name of the class each builds."""

    from artifex.generative_models.core.configuration import ExtensionConfig  # noqa: PLC0415
    from artifex.generative_models.extensions.base import LossExtension  # noqa: PLC0415
    from artifex.generative_models.training.trainers import (  # noqa: PLC0415
        AutoregressiveTrainer,
        VAETrainer,
    )

    class LearnedWeight(LossExtension):
        """Weigh the size of the outputs by a learned log-variance (Kendall et al., 2018)."""

        def __init__(self) -> None:
            super().__init__(ExtensionConfig(name="learned"))
            self.log_variance = nnx.Param(jnp.zeros(()))

        def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, jax.Array]) -> jax.Array:
            del batch
            values = model_outputs["logits" if "logits" in model_outputs else "reconstructed"]
            log_variance = self.log_variance[...]
            return jnp.exp(-log_variance) * jnp.mean(jnp.square(values)) + log_variance

    def vae() -> VAETrainer:
        return VAETrainer(extensions={"learned": LearnedWeight()})

    def autoregressive() -> AutoregressiveTrainer:
        return AutoregressiveTrainer(extensions={"learned": LearnedWeight()})

    features, tokens = normal(_FEATURES), integers(0, _VOCAB, _LENGTH)
    return {
        f"{_TRAINING}.trainers.vae_trainer.VAETrainer": Case(
            build=lambda r: vae(), inputs=features, call=_vae_loss, is_rowwise=False
        ),
        f"{_TRAINING}.trainers.vae_trainer.VAEObjective": Case(
            build=lambda r: vae().create_loss_fn(),
            inputs=features,
            call=_vae_objective,
            is_rowwise=False,
        ),
        f"{_TRAINING}.trainers.autoregressive_trainer.AutoregressiveTrainer": Case(
            build=lambda r: autoregressive(), inputs=tokens, call=_token_loss, is_rowwise=False
        ),
        f"{_TRAINING}.trainers.autoregressive_trainer.AutoregressiveObjective": Case(
            build=lambda r: autoregressive().create_loss_fn(),
            inputs=tokens,
            call=_token_objective,
            is_rowwise=False,
        ),
    }


EXEMPT: dict[str, str] = {
    f"{_TRAINING}.objective._ModelAndObjective": (
        "argument that carries a model and an objective into a transform, with no __call__; it"
        " keeps an extension both hold as one node, which tree mode refuses by design"
        " (tests/artifex/generative_models/training/test_objective.py runs it)"
    ),
}
