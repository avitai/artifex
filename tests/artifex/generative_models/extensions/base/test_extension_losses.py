"""Extension losses are composed once, in the training objective.

``loss_fn`` returns the raw loss; ``extension_losses`` applies the weight, a number or a
schedule of the training step, exactly once.
"""

import jax
import jax.numpy as jnp
import optax
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    ExtensionConfig,
    OptimizerConfig,
    TrainingConfig,
)
from artifex.generative_models.extensions.base import (
    add_extension_losses,
    BoxConstraintExtension,
    Extension,
    extension_losses,
    LossExtension,
)
from artifex.generative_models.training.trainer import Trainer


class MeanLoss(LossExtension):
    """Return the mean of the outputs."""

    def loss_fn(self, batch: dict[str, jax.Array], model_outputs: jax.Array) -> jax.Array:
        """Return the raw loss."""
        del batch
        return jnp.mean(model_outputs)


class CountingLoss(MeanLoss):
    """Count the calls in a Variable, so each call mutates the extension."""

    def __init__(self, config: ExtensionConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Start the count at zero."""
        super().__init__(config, rngs=rngs)
        self.calls = nnx.Variable(jnp.asarray(0))

    def loss_fn(self, batch: dict[str, jax.Array], model_outputs: jax.Array) -> jax.Array:
        """Count the call and return the raw loss."""
        self.calls[...] = self.calls[...] + 1
        return super().loss_fn(batch, model_outputs)


class ExtendedModel(nnx.Module):
    """A linear model that owns its extensions and counts how often it is traced."""

    def __init__(self, extensions: dict[str, Extension], *, rngs: nnx.Rngs) -> None:
        """Build the layer and hold the extensions."""
        self.linear = nnx.Linear(3, 2, rngs=rngs)
        self.extensions = nnx.Dict(extensions)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply the layer."""
        return self.linear(x)


def _mean_loss(weight: float | optax.Schedule, *, enabled: bool = True) -> MeanLoss:
    return MeanLoss(ExtensionConfig(name="mean", weight=weight, enabled=enabled))


def _objective(model, batch, rng, step):
    del rng
    outputs = model(batch["input"])
    losses = extension_losses(model.extensions, batch, outputs, step=step)
    base = jnp.mean(jnp.square(outputs))
    return base + sum(losses.values()), {"base": base, **losses}


def _trainer(model: nnx.Module) -> Trainer:
    optimizer = OptimizerConfig(name="sgd", optimizer_type="sgd", learning_rate=0.1)
    config = TrainingConfig(name="run", batch_size=4, num_epochs=1, optimizer=optimizer)
    return Trainer(model=model, training_config=config, rng=jax.random.key(0), loss_fn=_objective)


OUTPUTS = jnp.asarray([1.0, 3.0])


def test_the_weight_is_applied_once() -> None:
    losses = extension_losses({"mean": _mean_loss(3.0)}, {}, OUTPUTS)
    assert float(losses["mean"]) == 6.0


def test_a_shipped_constraint_returns_its_raw_loss() -> None:
    def box(weight: float) -> BoxConstraintExtension:
        return BoxConstraintExtension(
            BoxConstraintConfig(name="box", lower=-1.0, upper=1.0, weight=weight)
        )

    raw = box(1.0).loss_fn({}, OUTPUTS)
    assert float(raw) > 0.0
    assert float(box(4.0).loss_fn({}, OUTPUTS)) == float(raw)
    assert float(extension_losses({"box": box(4.0)}, {}, OUTPUTS)["box"]) == 4.0 * float(raw)


def test_a_schedule_is_evaluated_at_the_traced_step() -> None:
    schedule = optax.linear_schedule(0.0, 2.0, transition_steps=4)
    extensions = {"mean": _mean_loss(schedule)}

    @jax.jit
    def loss(step: jax.Array) -> jax.Array:
        return extension_losses(extensions, {}, OUTPUTS, step=step)["mean"]

    assert [float(loss(jnp.asarray(step))) for step in (0, 2, 4, 9)] == [0.0, 2.0, 4.0, 4.0]


def test_a_schedule_without_a_step_is_refused() -> None:
    with pytest.raises(ValueError, match="step"):
        extension_losses({"mean": _mean_loss(optax.constant_schedule(1.0))}, {}, OUTPUTS)


def test_disabled_and_state_only_extensions_add_no_loss() -> None:
    extensions = {
        "off": _mean_loss(1.0, enabled=False),
        "state": Extension(ExtensionConfig(name="state")),
    }
    assert extension_losses(extensions, {}, OUTPUTS) == {}


def test_vmap_and_scan_and_grad_agree_with_the_eager_loss() -> None:
    extensions = {"mean": _mean_loss(2.0)}

    def loss(outputs: jax.Array) -> jax.Array:
        return extension_losses(extensions, {}, outputs)["mean"]

    rows = jnp.asarray([[1.0, 3.0], [0.0, 8.0]])
    eager = [4.0, 8.0]
    assert jax.vmap(loss)(rows).tolist() == eager
    assert jax.lax.scan(lambda carry, row: (carry, loss(row)), 0, rows)[1].tolist() == eager
    assert jax.grad(loss)(rows[0]).tolist() == [1.0, 1.0]


def test_a_train_step_runs_the_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    traces = []
    forward = ExtendedModel.__call__
    monkeypatch.setattr(
        ExtendedModel, "__call__", lambda self, x: traces.append(1) or forward(self, x)
    )
    model = ExtendedModel({"mean": _mean_loss(0.5)}, rngs=nnx.Rngs(0))
    metrics = _trainer(model).train_step({"input": jnp.ones((4, 3))})
    assert len(traces) == 1
    assert "mean" in metrics


def test_a_train_step_keeps_the_state_an_extension_changes() -> None:
    extension = CountingLoss(ExtensionConfig(name="count"))
    trainer = _trainer(ExtendedModel({"count": extension}, rngs=nnx.Rngs(0)))
    for _ in range(3):
        trainer.train_step({"input": jnp.ones((4, 3))})
    assert int(trainer.model.extensions["count"].calls[...]) == 3


def test_validation_reports_the_extension_loss() -> None:
    trainer = _trainer(ExtendedModel({"mean": _mean_loss(0.5)}, rngs=nnx.Rngs(0)))
    metrics = trainer.evaluate({"input": jnp.ones((4, 3))}, batch_size=4)
    assert float(metrics["loss"]) == float(metrics["base"] + metrics["mean"])


def test_the_total_holds_every_loss_under_its_name() -> None:
    total, metrics = add_extension_losses(
        jnp.asarray(1.0), {"base": 1.0}, {"a": jnp.asarray(2.0), "b": jnp.asarray(4.0)}
    )
    assert float(total) == 7.0
    assert {name: float(value) for name, value in metrics.items()} == {
        "base": 1.0,
        "a": 2.0,
        "b": 4.0,
        "loss": 7.0,
    }


def test_an_extension_cannot_hide_a_metric() -> None:
    with pytest.raises(ValueError, match="kl_loss"):
        add_extension_losses(
            jnp.asarray(1.0), {"kl_loss": jnp.asarray(1.0)}, {"kl_loss": jnp.asarray(2.0)}
        )
