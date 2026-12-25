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
from flax import nnx

from artifex.generative_models.core.configuration import (
    ExtensionConfig,
    OptimizerConfig,
    TrainingConfig,
)
from artifex.generative_models.extensions.base import Extension, LossExtension
from artifex.generative_models.training import train_epoch_staged, train_epoch_streaming, Trainer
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
