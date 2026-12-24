"""Cases for the training objectives, ``artifex.generative_models.training``.

A family trainer and its objective are modules with no ``nnx.Param`` of their own, so that a
compiled step takes them as arguments: the model holds the extensions whose losses they add.
Each case calls them on a small model of the family that holds an extension with a parameter, so
the checks run its loss. Their outputs are a loss and metrics, means over the batch.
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

    def extended[M: nnx.Module](model: M) -> M:
        model.extensions = nnx.Dict({"learned": LearnedWeight()})
        return model

    def vae_loss(trainer: VAETrainer, x: jax.Array) -> PyTree:
        return trainer.compute_loss(extended(_Autoencoder(rngs=nnx.Rngs(0))), {"data": x}, 1)

    def vae_objective(objective: nnx.Module, x: jax.Array) -> PyTree:
        return objective(
            extended(_Autoencoder(rngs=nnx.Rngs(0))), {"data": x}, jax.random.key(0), 1
        )

    def token_loss(trainer: AutoregressiveTrainer, tokens: jax.Array) -> PyTree:
        model = extended(_TokenModel(rngs=nnx.Rngs(0)))
        return trainer.compute_loss(model, {"input_ids": tokens}, 1)

    def token_objective(objective: nnx.Module, tokens: jax.Array) -> PyTree:
        model = extended(_TokenModel(rngs=nnx.Rngs(0)))
        return objective(model, {"input_ids": tokens}, None, 1)

    features, tokens = normal(_FEATURES), integers(0, _VOCAB, _LENGTH)
    stateless = {"is_rowwise": False, "is_differentiable": False}
    return {
        f"{_TRAINING}.trainers.vae_trainer.VAETrainer": Case(
            build=lambda r: VAETrainer(), inputs=features, call=vae_loss, **stateless
        ),
        f"{_TRAINING}.trainers.vae_trainer.VAEObjective": Case(
            build=lambda r: VAETrainer().create_loss_fn(),
            inputs=features,
            call=vae_objective,
            **stateless,
        ),
        f"{_TRAINING}.trainers.autoregressive_trainer.AutoregressiveTrainer": Case(
            build=lambda r: AutoregressiveTrainer(), inputs=tokens, call=token_loss, **stateless
        ),
        f"{_TRAINING}.trainers.autoregressive_trainer.AutoregressiveObjective": Case(
            build=lambda r: AutoregressiveTrainer().create_loss_fn(),
            inputs=tokens,
            call=token_objective,
            **stateless,
        ),
    }


EXEMPT: dict[str, str] = {
    f"{_TRAINING}.objective._ModelAndObjective": (
        "argument that carries a model and an objective into a transform, with no __call__"
        " (tests/artifex/generative_models/training/test_objective.py runs it in both graph"
        " modes)"
    ),
}
