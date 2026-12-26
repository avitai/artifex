"""Contracts for the shared training surface."""

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    OptimizerConfig,
    TrainingConfig,
)
from artifex.generative_models.training.trainer import Trainer


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class _SimpleTrainableModule(nnx.Module):
    """Minimal module for generic Trainer contract tests."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        super().__init__()
        self.linear = nnx.Linear(4, 4, rngs=rngs)

    def __call__(self, x):
        return self.linear(x)


def _training_config() -> TrainingConfig:
    return TrainingConfig(
        name="contract-training",
        batch_size=4,
        num_epochs=1,
        optimizer=OptimizerConfig(
            name="adam",
            optimizer_type="adam",
            learning_rate=1e-3,
        ),
    )


def _explicit_loss_fn(model, batch, rng, step):
    del model, batch, rng, step
    loss = jnp.array(0.0)
    return loss, {"loss": loss}


def test_generic_trainer_requires_explicit_loss_fn() -> None:
    """The generic Trainer should execute an explicit objective only."""
    model = _SimpleTrainableModule(rngs=nnx.Rngs(0))

    with pytest.raises(TypeError, match="loss_fn"):
        Trainer(
            model=model,
            training_config=_training_config(),
            rng=jax.random.key(0),
        )

    trainer = Trainer(
        model=model,
        training_config=_training_config(),
        rng=jax.random.key(0),
        loss_fn=_explicit_loss_fn,
    )
    assert trainer.loss_fn is _explicit_loss_fn


def test_generic_trainer_passes_dynamic_step_to_loss_fn() -> None:
    """The generic Trainer should provide the current training step to the objective.

    The objective runs inside the compiled step, so the step arrives as a traced
    int32 scalar: it is read back through the metrics the step returns, not by
    converting it to a Python int at trace time.
    """
    model = _SimpleTrainableModule(rngs=nnx.Rngs(0))

    def loss_fn(model, batch, rng, step):
        del model, batch, rng
        loss = jnp.array(0.0)
        return loss, {"loss": loss, "step_seen": step}

    trainer = Trainer(
        model=model,
        training_config=_training_config(),
        rng=jax.random.key(0),
        loss_fn=loss_fn,
    )

    batch = {"x": jnp.zeros((4, 4), dtype=jnp.float32)}
    observed_steps = [int(trainer.train_step(batch)["step_seen"]) for _ in range(2)]

    assert observed_steps == [0, 1]


def test_generic_trainer_docs_require_explicit_loss_fn_in_examples() -> None:
    """Generic Trainer docs should show explicit objectives in construction examples."""
    docs_to_check = [
        PROJECT_ROOT / "docs" / "api" / "training" / "trainer.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "overview.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "training-guide.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "logging.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "profiling.md",
        PROJECT_ROOT / "docs" / "tutorials" / "framework" / "framework-features-demo.md",
        PROJECT_ROOT / "docs" / "community" / "faq.md",
        PROJECT_ROOT / "docs" / "models" / "index.md",
        PROJECT_ROOT / "docs" / "user-guide" / "advanced" / "architectures.md",
        PROJECT_ROOT / "docs" / "user-guide" / "advanced" / "distributed.md",
        PROJECT_ROOT / "docs" / "user-guide" / "integrations" / "tensorboard.md",
        PROJECT_ROOT / "docs" / "user-guide" / "integrations" / "wandb.md",
    ]

    constructor_tokens = (
        "trainer = Trainer(",
        "trainer = CustomTrainer(",
        "distributed_trainer = DistributedTrainer(",
        "trainer = TensorBoardTrainer(",
        "trainer = ArtifexWandBTrainer(",
    )

    for path in docs_to_check:
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if any(token in line for token in constructor_tokens):
                window = "\n".join(lines[index : index + 12])
                assert "loss_fn=" in window, (
                    f"{path} should pass an explicit loss_fn when constructing a generic trainer"
                )


def test_training_api_reference_pages_render_live_symbols_via_mkdocstrings() -> None:
    """Training API reference pages should render classes and signatures from source."""
    required_directives = {
        PROJECT_ROOT / "docs" / "api" / "training" / "trainer.md": (
            "::: artifex.generative_models.training.trainer.Trainer",
            "loss_fn(model, batch, rng, step)",
        ),
        PROJECT_ROOT / "docs" / "training" / "checkpoint.md": (
            "::: artifex.generative_models.training.callbacks.checkpoint.CheckpointConfig",
            "::: artifex.generative_models.training.callbacks.checkpoint.ModelCheckpoint",
        ),
        PROJECT_ROOT / "docs" / "training" / "logging.md": (
            "::: artifex.generative_models.training.callbacks.logging.LoggerCallbackConfig",
            "::: artifex.generative_models.training.callbacks.logging.LoggerCallback",
            "::: artifex.generative_models.training.callbacks.logging.WandbLoggerConfig",
            "::: artifex.generative_models.training.callbacks.logging.WandbLoggerCallback",
            "::: artifex.generative_models.training.callbacks.tensorboard.TensorBoardLoggerConfig",
            "::: artifex.generative_models.training.callbacks.tensorboard.TensorBoardLoggerCallback",
            "::: artifex.generative_models.training.callbacks.progress.ProgressBarConfig",
            "::: artifex.generative_models.training.callbacks.progress.ProgressBarCallback",
        ),
        PROJECT_ROOT / "docs" / "training" / "profiling.md": (
            "::: artifex.generative_models.training.callbacks.profiling.ProfilingConfig",
            "::: artifex.generative_models.training.callbacks.profiling.JAXProfiler",
            "::: artifex.generative_models.training.callbacks.profiling.MemoryProfileConfig",
            "::: artifex.generative_models.training.callbacks.profiling.MemoryProfiler",
        ),
        PROJECT_ROOT / "docs" / "training" / "vae_trainer.md": (
            "::: artifex.generative_models.training.trainers.vae_trainer.VAETrainingConfig",
            "::: artifex.generative_models.training.trainers.vae_trainer.VAETrainer",
        ),
        PROJECT_ROOT / "docs" / "training" / "diffusion_trainer.md": (
            "::: artifex.generative_models.training.trainers.diffusion_trainer.DiffusionTrainingConfig",
            "::: artifex.generative_models.training.trainers.diffusion_trainer.DiffusionTrainer",
        ),
        PROJECT_ROOT / "docs" / "training" / "flow_trainer.md": (
            "::: artifex.generative_models.training.trainers.flow_trainer.FlowTrainingConfig",
            "::: artifex.generative_models.training.trainers.flow_trainer.FlowTrainer",
        ),
        PROJECT_ROOT / "docs" / "training" / "gan_trainer.md": (
            "::: artifex.generative_models.training.trainers.gan_trainer.GANTrainingConfig",
            "::: artifex.generative_models.training.trainers.gan_trainer.GANTrainer",
        ),
        PROJECT_ROOT / "docs" / "training" / "energy_trainer.md": (
            "::: artifex.generative_models.training.trainers.energy_trainer.EnergyTrainingConfig",
            "::: artifex.generative_models.training.trainers.energy_trainer.EnergyTrainer",
        ),
    }

    for path, directives in required_directives.items():
        text = path.read_text(encoding="utf-8")
        for directive in directives:
            assert directive in text, f"{path} should render live API via mkdocstrings: {directive}"


def test_loop_docs_describe_step_aware_objectives() -> None:
    """Loop docs should teach the explicit step-aware objective contract."""
    docs_to_check = [
        PROJECT_ROOT
        / "src"
        / "artifex"
        / "generative_models"
        / "training"
        / "loops"
        / "__init__.py",
        PROJECT_ROOT / "src" / "artifex" / "generative_models" / "training" / "loops" / "staged.py",
        PROJECT_ROOT
        / "src"
        / "artifex"
        / "generative_models"
        / "training"
        / "loops"
        / "streaming.py",
        PROJECT_ROOT / "docs" / "getting-started" / "quickstart.md",
    ]
    required_tokens = (
        "(model, batch, rng, step)",
        "step-aware",
    )

    for path in docs_to_check:
        text = path.read_text(encoding="utf-8")
        assert any(token in text for token in required_tokens), (
            f"{path} should describe the explicit step-aware loop objective contract"
        )


def test_training_docs_do_not_keep_stale_duplicate_trainer_reference_page() -> None:
    """The stale duplicate training/trainer.md page should stay deleted."""
    assert not (PROJECT_ROOT / "docs" / "training" / "trainer.md").exists()


def test_callback_docs_use_trainer_train_with_callbacklist() -> None:
    """Callback-facing docs should show CallbackList with Trainer.train(...)."""
    docs_to_check = [
        PROJECT_ROOT / "docs" / "training" / "checkpoint.md",
        PROJECT_ROOT / "docs" / "training" / "logging.md",
        PROJECT_ROOT / "docs" / "training" / "profiling.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "logging.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "profiling.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "training-guide.md",
    ]

    for path in docs_to_check:
        text = path.read_text(encoding="utf-8")
        assert "CallbackList" in text, (
            f"{path} should show callback registration through CallbackList"
        )
        assert "trainer.train(" in text, (
            f"{path} should show the callback-aware Trainer.train(...) path"
        )


def test_training_guides_document_supported_runtime_surfaces() -> None:
    """Training guides and package docstrings should document live runtime APIs."""
    per_file_required = {
        PROJECT_ROOT / "docs" / "training" / "checkpoint.md": (
            "best_checkpoint_step",
            "Orbax",
        ),
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "overview.md": (
            "FileLogger(",
            "MetricsLogger(",
            "logger=logger",
            "metrics={",
        ),
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "logging.md": (
            "TensorBoardLoggerConfig",
            "ProgressBarConfig",
            "show_metrics",
        ),
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "profiling.md": (
            "ProfilingConfig",
            "start_step",
            "end_step",
        ),
        PROJECT_ROOT / "docs" / "training" / "flow_trainer.md": (
            "FlowTrainingConfig",
            "time_sampling",
            "logit_normal_loc",
        ),
        PROJECT_ROOT / "docs" / "training" / "gan_trainer.md": (
            "GANTrainingConfig",
            "GANTrainer(config)",
            "discriminator_step",
        ),
        PROJECT_ROOT / "docs" / "training" / "energy_trainer.md": (
            "EnergyTrainingConfig",
            "training_method",
            "Langevin",
        ),
        PROJECT_ROOT / "docs" / "training" / "index.md": ("FlowTrainingConfig(time_sampling=",),
        PROJECT_ROOT
        / "src"
        / "artifex"
        / "generative_models"
        / "training"
        / "trainers"
        / "__init__.py": ("Flow: Flow matching models with configurable time sampling",),
    }

    for path, required_tokens in per_file_required.items():
        text = path.read_text(encoding="utf-8")
        for token in required_tokens:
            assert token in text, f"{path} should document the retained training surface: {token}"
