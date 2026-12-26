"""An objective's state is an input and an output of the compiled step.

The model and the objective enter the step together. The step differentiates with respect to
the model's parameters, so a term with trained parameters is held by the model, in
``model.extensions``, and the objective reads it there.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from datarax.sources import MemorySource, MemorySourceConfig
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.configuration import (
    ExtensionConfig,
    OptimizerConfig,
    TrainingConfig,
)
from artifex.generative_models.extensions.base import Extension, LossExtension
from artifex.generative_models.training import train_epoch_staged, train_epoch_streaming, Trainer
from artifex.generative_models.training.loops.streaming import create_data_pipeline
from artifex.generative_models.training.objective import objective_value_and_grad
from artifex.generative_models.training.trainers import (
    AutoregressiveTrainer,
    AutoregressiveTrainingConfig,
    VAETrainer,
    VAETrainingConfig,
)


LEARNING_RATE = 0.1
IMAGES = jax.random.normal(jax.random.key(3), (12, 4))
TOKENS = jax.random.randint(jax.random.key(4), (12, 6), 0, 5)


class TinyVAE(nnx.Module):
    """A deterministic VAE that returns the family's output dictionary."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        """Build the encoder and the decoder."""
        self.encoder = nnx.Linear(4, 4, rngs=rngs)
        self.decoder = nnx.Linear(2, 4, rngs=rngs)

    def __call__(self, x: jax.Array) -> dict[str, jax.Array]:
        """Encode to a mean and a log-variance and decode the mean."""
        mean, log_var = jnp.split(self.encoder(x), 2, axis=-1)
        return {"reconstructed": self.decoder(mean), "mean": mean, "log_var": log_var}


class TinyLanguageModel(nnx.Module):
    """A per-token model that returns the family's output dictionary."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        """Build the embedding and the output layer."""
        self.embed = nnx.Embed(5, 8, rngs=rngs)
        self.output = nnx.Linear(8, 5, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        *,
        mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        """Return the logits."""
        del mask, rngs
        return {"logits": self.output(self.embed(x))}


def _scale_of(outputs: dict[str, jax.Array]) -> jax.Array:
    return jnp.mean(jnp.square(outputs["logits" if "logits" in outputs else "reconstructed"]))


class CountingTerm(LossExtension):
    """Add the size of the outputs and count the calls in a Variable."""

    def __init__(self, config: ExtensionConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Start the count at zero."""
        super().__init__(config, rngs=rngs)
        self.calls = nnx.Variable(jnp.asarray(0))

    def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, jax.Array]) -> jax.Array:
        """Count the call and return the raw loss."""
        del batch
        self.calls[...] = self.calls[...] + 1
        return _scale_of(model_outputs)


class FeatureTerm(LossExtension):
    """Compare the features a fixed network gives the input and its reconstruction."""

    def __init__(
        self, config: ExtensionConfig, network: nnx.Module, *, rngs: nnx.Rngs | None = None
    ) -> None:
        """Hold the network's structure and its state as arrays."""
        super().__init__(config, rngs=rngs)
        self.structure, state = nnx.split(network)
        self.values = nnx.data(nnx.as_pure(state))

    def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, jax.Array]) -> jax.Array:
        """Average the squared difference of the features."""
        network = nnx.merge(self.structure, self.values)
        return jnp.mean((network(model_outputs["reconstructed"]) - network(batch["data"])) ** 2)


class LearnedWeightTerm(LossExtension):
    """Weigh the size of the outputs by a learned log-variance (Kendall et al., 2018)."""

    def __init__(self, config: ExtensionConfig, *, rngs: nnx.Rngs | None = None) -> None:
        """Start the log-variance at zero."""
        super().__init__(config, rngs=rngs)
        self.log_variance = nnx.Param(jnp.zeros(()))

    def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, jax.Array]) -> jax.Array:
        """Return ``exp(-s) * loss + s``."""
        del batch
        return jnp.exp(-self.log_variance[...]) * _scale_of(model_outputs) + self.log_variance[...]


def _counting() -> CountingTerm:
    return CountingTerm(ExtensionConfig(name="count", weight=0.5))


def _learned() -> LearnedWeightTerm:
    return LearnedWeightTerm(ExtensionConfig(name="learned"))


def _vae() -> VAETrainer:
    return VAETrainer(VAETrainingConfig(kl_annealing="none"))


def _autoregressive() -> AutoregressiveTrainer:
    return AutoregressiveTrainer(AutoregressiveTrainingConfig())


def _extended[M: nnx.Module](model: M, extensions: dict[str, Extension]) -> M:
    """Give the model the extensions, where an objective reads them."""
    model.extensions = nnx.Dict(extensions)
    return model


class HeldTermObjective(nnx.Module):
    """An objective that holds a term itself instead of reading it through the model."""

    def __init__(self, term: LossExtension) -> None:
        """Hold the term."""
        self.term = term

    def __call__(self, model, batch, rng, step):
        """Add the term's loss to the reconstruction error."""
        del rng, step
        outputs = model(batch["image"])
        error = jnp.mean((outputs["reconstructed"] - batch["image"]) ** 2)
        return error + self.term.loss_fn(batch, outputs), {}


def _trainer(model: nnx.Module, loss_fn: Callable, **arguments: Any) -> Trainer:
    optimizer = arguments.pop("optimizer", None) or OptimizerConfig(
        name="sgd", optimizer_type="sgd", learning_rate=LEARNING_RATE
    )
    rng = arguments.pop("rng", jax.random.key(0))
    config = TrainingConfig(name="run", batch_size=4, num_epochs=1, optimizer=optimizer)
    return Trainer(model=model, training_config=config, rng=rng, loss_fn=loss_fn, **arguments)


def _optimizer(model: nnx.Module) -> nnx.Optimizer:
    return nnx.Optimizer(model, optax.sgd(LEARNING_RATE), wrt=nnx.Param)


def _leaves(node: nnx.Module) -> list[np.ndarray]:
    """Return the state as arrays; a typed key is read through its data."""
    return [
        np.asarray(
            jax.random.key_data(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) else leaf
        )
        for leaf in jax.tree.leaves(nnx.state(node))
    ]


def _assert_same(left: list[np.ndarray], right: list[np.ndarray]) -> None:
    assert len(left) == len(right) > 0
    for one, other in zip(left, right, strict=True):
        np.testing.assert_array_equal(one, other)


FAMILIES = {
    "vae": (TinyVAE, _vae, {"image": IMAGES[:4]}),
    "autoregressive": (TinyLanguageModel, _autoregressive, {"input_ids": TOKENS[:4]}),
}


@pytest.fixture(params=sorted(FAMILIES))
def family(request: pytest.FixtureRequest) -> tuple[nnx.Module, Callable, dict[str, jax.Array]]:
    """Return a model, its family trainer's constructor and a batch."""
    model_class, build, batch = FAMILIES[request.param]
    return model_class(rngs=nnx.Rngs(0)), build, batch


class TestGenericTrainer:
    """The generic Trainer passes the objective through its compiled step."""

    def test_the_state_of_a_term_survives_the_step(self, family) -> None:
        model, build, batch = family
        term = _counting()
        trainer = _trainer(_extended(model, {"count": term}), build().create_loss_fn())
        metrics = [trainer.train_step(batch) for _ in range(3)]
        assert int(term.calls[...]) == 3
        assert "count" in metrics[-1]

    def test_the_step_compiles_once_with_a_stateful_term(self, monkeypatch) -> None:
        traces = []
        forward = TinyVAE.__call__
        monkeypatch.setattr(
            TinyVAE, "__call__", lambda self, x: traces.append(1) or forward(self, x)
        )
        model = _extended(TinyVAE(rngs=nnx.Rngs(0)), {"c": _counting()})
        trainer = _trainer(model, _vae().create_loss_fn())
        for _ in range(3):
            trainer.train_step({"image": IMAGES[:4]})
        assert len(traces) == 1

    def test_the_step_compiles_once_with_a_weakly_typed_parameter(self, monkeypatch) -> None:
        """``jnp.array(0.5)`` is weakly typed, and the value an update returns is not."""
        traces = []
        forward = TinyVAE.__call__
        monkeypatch.setattr(
            TinyVAE, "__call__", lambda self, x: traces.append(1) or forward(self, x)
        )
        model, term = TinyVAE(rngs=nnx.Rngs(0)), _learned()
        term.log_variance = nnx.Param(jnp.array(0.5))
        assert term.log_variance[...].weak_type
        model.extensions = nnx.Dict({"learned": term})
        config = OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=LEARNING_RATE)
        trainer = _trainer(model, _vae().create_loss_fn(), optimizer=config)
        for _ in range(3):
            trainer.train_step({"image": IMAGES[:4]})
        assert len(traces) == 1

    def test_a_learned_parameter_the_model_holds_is_trained(self, family) -> None:
        model, build, batch = family
        term = _learned()
        scale = float(_scale_of(model(batch["image"] if "image" in batch else TOKENS[:4, :-1])))
        model.extensions = nnx.Dict({"learned": term})
        _trainer(model, build().create_loss_fn()).train_step(batch)
        # d/ds [exp(-s) * scale + s] at s = 0 is 1 - scale. The compiled and the eager mean
        # run over at most 100 outputs, so they differ by at most 100 roundings.
        expected = -LEARNING_RATE * (1.0 - scale)
        bound = LEARNING_RATE * 100 * float(np.finfo(np.float32).eps) * (1.0 + scale)
        assert abs(float(term.log_variance[...]) - expected) <= bound

    @pytest.mark.parametrize("graph", [True, False])
    def test_a_term_the_model_holds_gets_its_gradient_in_either_graph_mode(
        self, graph: bool
    ) -> None:
        model, term = TinyVAE(rngs=nnx.Rngs(0)), _learned()
        batch = {"image": IMAGES[:4]}
        scale = float(_scale_of(model(batch["image"])))
        model.extensions = nnx.Dict({"learned": term})
        with nnx.set_graph_mode(graph):
            _, gradients = objective_value_and_grad(
                model, _vae().create_loss_fn(), batch, jax.random.key(0), 0
            )
        # d/ds [exp(-s) * scale + s] at s = 0 is 1 - scale; the compiled and the eager mean run
        # over 16 outputs, so they differ by at most 16 roundings.
        derivative = gradients["extensions"]["learned"]["log_variance"][...]
        bound = 16 * float(np.finfo(np.float32).eps) * (1.0 + scale)
        assert abs(float(derivative) - (1.0 - scale)) <= bound

    def test_an_objective_that_holds_a_term_of_the_model_is_refused(self) -> None:
        model, term = TinyVAE(rngs=nnx.Rngs(0)), _learned()
        model.extensions = nnx.Dict({"learned": term})
        with pytest.raises(ValueError, match=r"term.*log_variance.*model\.extensions"):
            _trainer(model, HeldTermObjective(term))

    def test_a_learned_parameter_only_the_objective_holds_is_refused_by_name(self) -> None:
        with pytest.raises(ValueError, match=r"learned.*log_variance.*model\.extensions"):
            _trainer(TinyVAE(rngs=nnx.Rngs(0)), HeldTermObjective(_learned()))

    def test_a_reference_model_in_the_objective_stays_fixed(self) -> None:
        class Distill(nnx.Module):
            def __init__(self, reference: nnx.Module) -> None:
                self.reference = reference

            def __call__(self, model, batch, rng, step):
                del rng, step
                target = self.reference(batch["image"])["reconstructed"]
                loss = jnp.mean((model(batch["image"])["reconstructed"] - target) ** 2)
                return loss, {}

        model, reference = TinyVAE(rngs=nnx.Rngs(0)), TinyVAE(rngs=nnx.Rngs(1))
        trained, fixed = _leaves(model), _leaves(reference)
        _trainer(model, Distill(reference)).train_step({"image": IMAGES[:4]})
        _assert_same(_leaves(reference), fixed)
        assert any((old != new).any() for old, new in zip(trained, _leaves(model), strict=True))

    def test_a_fixed_network_in_an_extension_is_used_and_not_trained(self) -> None:
        """A term may compare features of a pretrained network, held as a split and its arrays."""
        network = nnx.Sequential(
            nnx.Linear(4, 3, rngs=nnx.Rngs(5)),
            nnx.BatchNorm(3, use_running_average=True, rngs=nnx.Rngs(5)),
        )
        term = FeatureTerm(ExtensionConfig(name="features"), network)
        vae = VAETrainer()
        model = _extended(TinyVAE(rngs=nnx.Rngs(0)), {"features": term})
        optimizer = nnx.Optimizer(model, optax.sgd(LEARNING_RATE), wrt=nnx.Param)
        before = jax.tree.map(np.asarray, term.values)

        _, metrics = nnx.jit(VAETrainer.train_step)(
            vae, model, optimizer, {"data": IMAGES}, rng=jax.random.key(0)
        )

        assert float(metrics["features"]) > 0.0
        assert jax.tree.leaves(before)
        assert jax.tree.all(jax.tree.map(np.array_equal, before, term.values))

    def test_a_dataclass_objective_that_holds_an_array_is_accepted(self) -> None:
        @dataclasses.dataclass(frozen=True, slots=True)
        class Regression:
            target: jax.Array

            def __call__(self, model, batch, rng, step):
                del rng, step
                return jnp.mean((model(batch["image"])["reconstructed"] - self.target) ** 2), {}

        trainer = _trainer(TinyVAE(rngs=nnx.Rngs(0)), Regression(jnp.ones((4, 4))))
        losses = [trainer.train_step({"image": IMAGES[:4]})["loss"] for _ in range(5)]
        assert losses[-1] < losses[0]
        assert np.isfinite(trainer.evaluate({"image": IMAGES}, 4)["loss"])

    def test_validation_and_evaluation_change_no_training_state(self) -> None:
        class DropoutVAE(TinyVAE):
            def __init__(self, *, rngs: nnx.Rngs) -> None:
                super().__init__(rngs=rngs)
                self.norm = nnx.BatchNorm(4, rngs=rngs)
                self.dropout = nnx.Dropout(0.5, rngs=rngs)

            def __call__(self, x: jax.Array) -> dict[str, jax.Array]:
                return super().__call__(self.dropout(self.norm(x)))

        term = _counting()
        model = _extended(DropoutVAE(rngs=nnx.Rngs(0)), {"count": term})
        trainer = _trainer(model, _vae().create_loss_fn())
        before = _leaves(model)
        trainer.validate_step({"image": IMAGES[:4]})
        trainer.evaluate({"image": IMAGES}, batch_size=4)
        _assert_same(_leaves(model), before)
        assert int(term.calls[...]) == 0

    def test_a_restored_run_continues_the_objective(self, tmp_path) -> None:
        def build() -> tuple[Trainer, CountingTerm, LearnedWeightTerm]:
            count, learned = _counting(), _learned()
            model = _extended(TinyVAE(rngs=nnx.Rngs(0)), {"count": count, "learned": learned})
            loss_fn = _vae().create_loss_fn()
            return _trainer(model, loss_fn, workdir=str(tmp_path)), count, learned

        batch = {"image": IMAGES[:4]}
        trainer, count, learned = build()
        for _ in range(2):
            trainer.train_step(batch)
        trainer.save_checkpoint()
        expected = trainer.train_step(batch)["loss"]

        resumed, resumed_count, resumed_learned = build()
        resumed.load_checkpoint()
        assert int(resumed_count.calls[...]) == 2
        assert resumed.train_step(batch)["loss"] == expected
        assert int(resumed_count.calls[...]) == int(count.calls[...]) == 3
        assert float(resumed_learned.log_variance[...]) == float(learned.log_variance[...])
        assert resumed.model.extensions["learned"] is resumed_learned

    def test_the_checkpoint_stores_a_term_with_the_model(self) -> None:
        model = _extended(TinyVAE(rngs=nnx.Rngs(0)), {"learned": _learned()})
        state = _trainer(model, _vae().create_loss_fn()).checkpoint_state()
        assert len(jax.tree.leaves(state["model"])) == len(_leaves(model))
        assert set(state["extensions"]) == {"objective"}
        assert set(state["extensions"]["objective"]["trainer"]) == {
            "_beta",
            "_cyclical_period",
            "_kl_warmup_steps",
        }

    def test_an_extension_cannot_take_the_objective_entry(self) -> None:
        model, objective = TinyVAE(rngs=nnx.Rngs(0)), _vae().create_loss_fn()
        with pytest.raises(ValueError, match="objective"):
            _trainer(model, objective, extensions={"objective": _counting()})

    def test_plain_array_objective_state_survives_checkpoint_save_and_restore(
        self, tmp_path
    ) -> None:
        """An objective holding a plain-array running average keeps its value across restore."""

        class RunningAverageObjective(nnx.Module):
            def __init__(self) -> None:
                self.avg = jnp.zeros((), dtype=jnp.float32)

            def __call__(self, model, batch, rng, step):
                del rng, step
                outputs = model(batch["image"])
                loss = jnp.mean((outputs["reconstructed"] - batch["image"]) ** 2)
                self.avg = 0.5 * self.avg + 0.5 * loss
                return loss, {"avg": self.avg}

        batch = {"image": IMAGES[:4]}
        model, objective = TinyVAE(rngs=nnx.Rngs(0)), RunningAverageObjective()
        trainer = _trainer(model, objective, workdir=str(tmp_path))
        for _ in range(3):
            trainer.train_step(batch)
        saved_avg = float(objective.avg)
        assert saved_avg > 0.0
        trainer.save_checkpoint()

        resumed_model, resumed_objective = TinyVAE(rngs=nnx.Rngs(0)), RunningAverageObjective()
        resumed = _trainer(resumed_model, resumed_objective, workdir=str(tmp_path))
        resumed.load_checkpoint()
        assert float(resumed_objective.avg) == saved_avg


def _separate_steps(model: nnx.Module, loss_fn: Callable) -> None:
    del loss_fn
    optimizer, trainer = _optimizer(model), _vae()
    for index in range(3):
        batch = {"image": IMAGES[4 * index : 4 * (index + 1)]}
        trainer.train_step(model, optimizer, batch, step=index, rng=jax.random.key(index))


def _staged(model: nnx.Module, loss_fn: Callable) -> None:
    train_epoch_staged(model, _optimizer(model), IMAGES, 4, jax.random.key(0), loss_fn)


def _streaming(model: nnx.Module, loss_fn: Callable) -> None:
    batches = iter([{"image": IMAGES[start : start + 4]} for start in (0, 4, 8)])
    train_epoch_streaming(model, _optimizer(model), batches, jax.random.key(0), loss_fn)


@pytest.mark.parametrize("loop", [_staged, _streaming])
class TestLoops:
    """The epoch loops pass the objective through their compiled code."""

    def test_the_state_of_a_term_counts_every_batch_once(self, loop: Callable) -> None:
        term = _counting()
        loop(_extended(TinyVAE(rngs=nnx.Rngs(0)), {"term": term}), _vae().create_loss_fn())
        assert int(term.calls[...]) == 3

    def test_a_learned_parameter_follows_the_separate_steps(self, loop: Callable) -> None:
        values = []
        for run in (_separate_steps, loop):
            term = _learned()
            run(_extended(TinyVAE(rngs=nnx.Rngs(0)), {"term": term}), _vae().create_loss_fn())
            values.append(float(term.log_variance[...]))
        assert values[0] != 0.0
        # Three updates, each from a mean over 16 outputs.
        assert abs(values[0] - values[1]) <= 3 * 16 * float(np.finfo(np.float32).eps)

    def test_a_learned_parameter_only_the_objective_holds_is_refused(self, loop: Callable) -> None:
        with pytest.raises(ValueError, match="log_variance"):
            loop(TinyVAE(rngs=nnx.Rngs(0)), HeldTermObjective(_learned()))


class TestFamilyTrainers:
    """The family trainers add the losses of the model's extensions and are modules."""

    def test_the_loss_is_the_base_loss_plus_the_weighted_terms(self, family) -> None:
        model, build, batch = family
        base, _ = build().compute_loss(model, batch, 0)
        model = _extended(model, {"count": _counting()})
        total, metrics = build().compute_loss(model, batch, 0)
        assert float(total) == float(base + metrics["count"])
        assert float(metrics["loss"]) == float(total)

    def test_the_step_compiles_with_the_trainer_as_an_argument(self, family) -> None:
        model, build, batch = family
        term = _counting()
        model = _extended(model, {"count": term})
        trainer, optimizer = build(), _optimizer(model)
        step = nnx.jit(type(trainer).train_step)
        if isinstance(trainer, VAETrainer):
            losses = [
                float(step(trainer, model, optimizer, batch, rng=jax.random.key(i))[0])
                for i in range(5)
            ]
        else:
            losses = [float(step(trainer, model, optimizer, batch)[0]) for _ in range(5)]
        assert int(term.calls[...]) == 5
        assert losses[-1] < losses[0]

    def test_a_schedule_weighs_the_term_at_the_step(self, family) -> None:
        model, build, batch = family
        schedule = optax.linear_schedule(0.0, 1.0, transition_steps=4)
        term = CountingTerm(ExtensionConfig(name="count", weight=schedule))
        model, trainer = _extended(model, {"count": term}), build()
        start, half, full = (
            float(trainer.compute_loss(model, batch, step)[1]["count"]) for step in (0, 2, 4)
        )
        assert start == 0.0
        assert half == 0.5 * full > 0.0

    def test_vmap_over_models_matches_one_model_at_a_time(self) -> None:
        def loss(model: nnx.Module, images: jax.Array) -> jax.Array:
            return _vae().compute_loss(model, {"image": images}, 0)[0]

        keys = jax.random.split(jax.random.key(0), 3)
        models = nnx.vmap(
            lambda key: _extended(TinyVAE(rngs=nnx.Rngs(key)), {"count": _counting()})
        )(keys)
        batches = IMAGES.reshape(3, 4, 4)
        together = nnx.vmap(loss)(models, batches)
        graphdef, state = nnx.split(models)
        for index in range(3):
            one = nnx.merge(graphdef, jax.tree.map(lambda leaf, i=index: leaf[i], state))
            alone = float(loss(one, batches[index]))
            # Four reductions over at most 16 values each, in either order.
            bound = 4 * 16 * float(np.finfo(np.float32).eps) * alone
            assert abs(float(together[index]) - alone) <= bound


class _LinearBatchNormDropout(nnx.Module):
    """Linear -> BatchNorm -> Dropout(0.5) module for inference-mode evaluation tests."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(4, 4, rngs=rngs)
        self.norm = nnx.BatchNorm(4, rngs=rngs)
        self.dropout = nnx.Dropout(0.5)

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        return self.dropout(self.norm(self.linear(x)), rngs=rngs)


def _mse_dropout_loss(
    model: nnx.Module,
    batch: dict[str, jax.Array],
    rng: jax.Array,
    step: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    del step
    pred = model(batch["x"], rngs=nnx.Rngs(dropout=rng))
    loss = jnp.mean((pred - batch["y"]) ** 2)
    return loss, {"mse": loss}


def _trained_norm_dropout_trainer() -> tuple[_LinearBatchNormDropout, Trainer]:
    """Return a Linear -> BatchNorm -> Dropout model and trainer after two training steps."""
    model = _LinearBatchNormDropout(rngs=nnx.Rngs(7))
    trainer = _trainer(model, _mse_dropout_loss, rng=jax.random.key(11))
    # Shift train batch away from (0, 1) so running mean/var differ from both init and eval batch.
    train_x = 3.0 + 2.0 * jax.random.normal(jax.random.key(12), (4, 4))
    train_y = jax.random.normal(jax.random.key(13), (4, 4))
    for _ in range(2):
        trainer.train_step({"x": train_x, "y": train_y})
    return model, trainer


def _numpy_inference_mse_and_condition(
    model: _LinearBatchNormDropout,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float]:
    """Compute float64 NumPy inference MSE and its mixed condition number outside Flax."""
    w64 = np.asarray(model.linear.kernel[...], dtype=np.float64)
    b64 = np.asarray(model.linear.bias[...], dtype=np.float64)
    mean64 = np.asarray(model.norm.mean[...], dtype=np.float64)
    var64 = np.asarray(model.norm.var[...], dtype=np.float64)
    scale64 = np.asarray(model.norm.scale[...], dtype=np.float64)
    bn_bias64 = np.asarray(model.norm.bias[...], dtype=np.float64)
    eps64 = float(model.norm.epsilon)
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)

    # Independent float64 NumPy inference formula: dropout is the identity.
    pred64 = scale64 * (x64 @ w64 + b64 - mean64) / np.sqrt(var64 + eps64) + bn_bias64
    ref_loss = float(np.mean((pred64 - y64) ** 2))

    # Derive mixed condition number over all floating-point inputs of the loss.
    shapes = [
        x64.shape,
        y64.shape,
        w64.shape,
        b64.shape,
        mean64.shape,
        var64.shape,
        scale64.shape,
        bn_bias64.shape,
    ]
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0, *sizes])
    theta = np.concatenate(
        [arr.ravel() for arr in (x64, y64, w64, b64, mean64, var64, scale64, bn_bias64)]
    )

    with jax.enable_x64(True):

        def _loss_from_flat(flat: jax.Array) -> jax.Array:
            parts = [
                flat[int(offsets[i]) : int(offsets[i + 1])].reshape(shapes[i])
                for i in range(len(shapes))
            ]
            xf, yf, wf, bf, mf, vf, sf, bbf = parts
            pred = sf * (xf @ wf + bf - mf) / jnp.sqrt(vf + eps64) + bbf
            return jnp.mean((pred - yf) ** 2)

        kappa = float(
            mixed_condition_number(_loss_from_flat, jnp.asarray(theta, dtype=jnp.float64))
        )

    return ref_loss, kappa


def _numpy_training_mse(
    model: _LinearBatchNormDropout,
    x: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int,
) -> float:
    """Compute float64 NumPy training-mode MSE (batch statistics and dropout active)."""
    w64 = np.asarray(model.linear.kernel[...], dtype=np.float64)
    b64 = np.asarray(model.linear.bias[...], dtype=np.float64)
    scale64 = np.asarray(model.norm.scale[...], dtype=np.float64)
    bn_bias64 = np.asarray(model.norm.bias[...], dtype=np.float64)
    eps64 = float(model.norm.epsilon)
    rate = float(model.dropout.rate)
    keep_prob = 1.0 - rate
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(0)

    weighted_sum = 0.0
    total = 0
    for start in range(0, x64.shape[0], batch_size):
        xb = x64[start : start + batch_size]
        yb = y64[start : start + batch_size]
        h = xb @ w64 + b64
        batch_mean = np.mean(h, axis=0)
        batch_var = np.var(h, axis=0)
        normed = scale64 * (h - batch_mean) / np.sqrt(batch_var + eps64) + bn_bias64
        keep = (rng.random(normed.shape) >= rate).astype(np.float64)
        pred = normed * keep / keep_prob
        n = xb.shape[0]
        weighted_sum += float(np.mean((pred - yb) ** 2)) * n
        total += n
    return weighted_sum / total


def test_evaluate_uses_inference_mode_for_dropout_and_batchnorm() -> None:
    """Trainer.evaluate runs in inference mode without mutating running statistics."""
    model, trainer = _trained_norm_dropout_trainer()
    eval_x = jax.random.normal(jax.random.key(21), (8, 4)) - 1.5
    eval_y = jax.random.normal(jax.random.key(22), (8, 4))
    eval_data = {"x": eval_x, "y": eval_y}

    mean_before = np.asarray(model.norm.mean[...]).copy()
    var_before = np.asarray(model.norm.var[...]).copy()

    metrics = trainer.evaluate(eval_data, batch_size=4)

    # Outside-the-library float64 NumPy reference with derived mixed condition number.
    ref_loss, kappa = _numpy_inference_mse_and_condition(
        model, np.asarray(eval_x), np.asarray(eval_y)
    )
    assert_forward_error(
        jnp.asarray(metrics["loss"], dtype=jnp.float32),
        jnp.asarray(ref_loss, dtype=jnp.float64),
        condition=kappa,
        what="Trainer.evaluate inference MSE",
    )

    # Positive control: training mode (batch stats + active dropout) falls outside the same bound.
    train_ref_loss = _numpy_training_mse(
        model, np.asarray(eval_x), np.asarray(eval_y), batch_size=4
    )
    with pytest.raises(AssertionError):
        assert_forward_error(
            jnp.asarray(train_ref_loss, dtype=jnp.float32),
            jnp.asarray(ref_loss, dtype=jnp.float64),
            condition=kappa,
            what="training-mode reference vs inference MSE",
        )

    # Training model keeps training mode and bitwise unchanged running statistics.
    np.testing.assert_array_equal(np.asarray(model.norm.mean[...]), mean_before)
    np.testing.assert_array_equal(np.asarray(model.norm.var[...]), var_before)
    assert not model.dropout.deterministic
    assert not model.norm.use_running_average


def test_evaluate_is_deterministic_across_repeated_calls() -> None:
    """Repeated Trainer.evaluate calls return bitwise identical metrics and preserve state."""
    model, trainer = _trained_norm_dropout_trainer()
    eval_data = {
        "x": jax.random.normal(jax.random.key(31), (8, 4)),
        "y": jax.random.normal(jax.random.key(32), (8, 4)),
    }

    mean_before = np.asarray(model.norm.mean[...]).copy()
    var_before = np.asarray(model.norm.var[...]).copy()
    rng_before = np.asarray(jax.random.key_data(trainer.rng)).copy()

    first = trainer.evaluate(eval_data, batch_size=4)
    second = trainer.evaluate(eval_data, batch_size=4)

    assert set(first) == set(second)
    for key in first:
        assert jnp.array_equal(jnp.asarray(first[key]), jnp.asarray(second[key]))
    np.testing.assert_array_equal(np.asarray(model.norm.mean[...]), mean_before)
    np.testing.assert_array_equal(np.asarray(model.norm.var[...]), var_before)
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(trainer.rng)), rng_before)

    # Inference mode disables dropout, so changing trainer.rng yields bitwise identical metrics.
    trainer.rng = jax.random.key(999)
    third = trainer.evaluate(eval_data, batch_size=4)
    for key in first:
        assert jnp.array_equal(jnp.asarray(first[key]), jnp.asarray(third[key]))


def _warm_eval_pipeline(data: dict[str, jax.Array], batch_size: int) -> None:
    """Warm datarax's process-wide pipeline RNG helper so compile counts isolate Trainer.evaluate."""
    list(
        create_data_pipeline(
            MemorySource(MemorySourceConfig(), data),
            batch_size=batch_size,
            rngs=nnx.Rngs(0),
        )
    )


def test_evaluate_compiles_once_per_batch_shape() -> None:
    """Trainer.evaluate compiles once per batch shape across batches and repeated calls."""
    _, trainer = _trained_norm_dropout_trainer()
    eval_data = {
        "x": jax.random.normal(jax.random.key(41), (12, 4)),
        "y": jax.random.normal(jax.random.key(42), (12, 4)),
    }
    _warm_eval_pipeline(eval_data, batch_size=4)

    # Two full evaluation passes (6 batches of shape (4, 4)) trigger exactly one compile.
    with expect_compiles(1):
        first = trainer.evaluate(eval_data, batch_size=4)
        second = trainer.evaluate(eval_data, batch_size=4)
    assert jnp.array_equal(jnp.asarray(first["loss"]), jnp.asarray(second["loss"]))

    # A ragged final batch (10 records -> batches 4, 4, 2) compiles only once for size 2.
    ragged_data = {"x": eval_data["x"][:10], "y": eval_data["y"][:10]}
    _warm_eval_pipeline(ragged_data, batch_size=4)
    with expect_compiles(1):
        trainer.evaluate(ragged_data, batch_size=4)
    with expect_compiles(0):
        trainer.evaluate(ragged_data, batch_size=4)


def test_evaluate_transfers_metrics_once_after_batch_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trainer.evaluate dispatches all batches before a single jax.device_get transfer."""
    _, trainer = _trained_norm_dropout_trainer()
    rng = np.random.default_rng(43)
    eval_data = {
        "x": rng.standard_normal((12, 4)).astype(np.float32),
        "y": rng.standard_normal((12, 4)).astype(np.float32),
    }
    compiled_step = trainer._build_compiled_eval_step()
    events: list[str] = []

    def _recording_eval_step(
        *args: object, **kwargs: object
    ) -> tuple[jax.Array, dict[str, object]]:
        events.append("step")
        return compiled_step(*args, **kwargs)

    trainer._compiled_eval_step = _recording_eval_step
    real_device_get = jax.device_get

    def _counting_device_get(tree: object) -> object:
        if isinstance(tree, list):
            events.append(f"device_get:{len(tree)}")
        return real_device_get(tree)

    monkeypatch.setattr(jax, "device_get", _counting_device_get)
    metrics = trainer.evaluate(eval_data, batch_size=4)
    assert events == ["step", "step", "step", "device_get:3"]
    assert isinstance(metrics["loss"], float)


def test_evaluate_supports_vmap_inside_objective() -> None:
    """Trainer.evaluate runs an objective using jax.vmap in inference mode under nnx.jit."""
    model, _ = _trained_norm_dropout_trainer()
    eval_x = jax.random.normal(jax.random.key(51), (8, 4))
    eval_y = jax.random.normal(jax.random.key(52), (8, 4))

    def _vmap_loss(
        net: nnx.Module,
        batch: dict[str, jax.Array],
        rng: jax.Array,
        step: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del rng, step

        def _per_sample(sample_x: jax.Array) -> jax.Array:
            return net(sample_x[None, :])[0]

        preds = jax.vmap(_per_sample)(batch["x"])
        loss = jnp.mean((preds - batch["y"]) ** 2)
        return loss, {"mse": loss}

    trainer = _trainer(model, _vmap_loss, rng=jax.random.key(53))
    mean_before = np.asarray(model.norm.mean[...]).copy()
    var_before = np.asarray(model.norm.var[...]).copy()
    eval_data = {"x": eval_x, "y": eval_y}
    _warm_eval_pipeline(eval_data, batch_size=4)

    with expect_compiles(1):
        metrics = trainer.evaluate(eval_data, batch_size=4)

    ref_loss, kappa = _numpy_inference_mse_and_condition(
        model, np.asarray(eval_x), np.asarray(eval_y)
    )
    assert_forward_error(
        jnp.asarray(metrics["loss"], dtype=jnp.float32),
        jnp.asarray(ref_loss, dtype=jnp.float64),
        condition=kappa,
        what="Trainer.evaluate vmap inference MSE",
    )
    np.testing.assert_array_equal(np.asarray(model.norm.mean[...]), mean_before)
    np.testing.assert_array_equal(np.asarray(model.norm.var[...]), var_before)


@pytest.mark.parametrize("graph", [True, False])
def test_evaluate_leaves_stateful_objective_intact_in_either_graph_mode(graph: bool) -> None:
    """Trainer.evaluate does not mutate a stateful nnx.Module objective in graph or tree mode."""

    class _StatefulEvalObjective(nnx.Module):
        def __init__(self) -> None:
            self.avg = jnp.zeros((), dtype=jnp.float32)

        def __call__(
            self,
            net: nnx.Module,
            batch: dict[str, jax.Array],
            rng: jax.Array,
            step: jax.Array,
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            del rng, step
            pred = net(batch["x"])
            loss = jnp.mean((pred - batch["y"]) ** 2)
            self.avg = 0.5 * self.avg + 0.5 * loss
            return loss, {"avg": self.avg}

    with nnx.set_graph_mode(graph):
        model = _LinearBatchNormDropout(rngs=nnx.Rngs(61))
        objective = _StatefulEvalObjective()
        trainer = _trainer(model, objective, rng=jax.random.key(62))
        metrics = trainer.evaluate(
            {
                "x": jax.random.normal(jax.random.key(63), (8, 4)),
                "y": jax.random.normal(jax.random.key(64), (8, 4)),
            },
            batch_size=4,
        )
        assert np.isfinite(metrics["loss"])
        assert float(objective.avg) == 0.0
        assert not model.dropout.deterministic
        assert not model.norm.use_running_average
