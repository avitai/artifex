"""Tests for Trainer NNX module support.

Following TDD principles - these tests define the expected behavior
for training NNX-based models like DDPMModel.
"""

import contextlib
import gc
import logging
import re
import weakref
from collections.abc import Generator
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.experimental.compilation_cache import compilation_cache

from artifex.generative_models.core.configuration import (
    DDPMConfig,
    DecoderConfig,
    EncoderConfig,
    NoiseScheduleConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    UNetBackboneConfig,
    VAEConfig,
)
from artifex.generative_models.models.diffusion import DDPMModel
from artifex.generative_models.models.vae import VAE
from artifex.generative_models.training.trainer import Trainer
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig


@pytest.fixture
def ddpm_config():
    """Create a minimal DDPM config for testing."""
    backbone = UNetBackboneConfig(
        name="test_unet",
        in_channels=1,
        out_channels=1,
        hidden_dims=(8, 16),
        channel_mult=(1, 2),
        activation="relu",
        num_res_blocks=1,
    )
    noise_schedule = NoiseScheduleConfig(
        name="test_schedule",
        schedule_type="linear",
        num_timesteps=10,
        beta_start=1e-4,
        beta_end=2e-2,
    )
    return DDPMConfig(
        name="test_ddpm",
        input_shape=(8, 8, 1),
        backbone=backbone,
        noise_schedule=noise_schedule,
    )


@pytest.fixture
def training_config():
    """Create training configuration."""
    optimizer_config = OptimizerConfig(
        name="test_optimizer",
        optimizer_type="adam",
        learning_rate=1e-3,
    )
    return TrainingConfig(
        name="test_training",
        optimizer=optimizer_config,
        batch_size=4,
        num_epochs=2,
    )


@pytest.fixture
def ddpm_model(ddpm_config):
    """Create a DDPM model for testing."""
    rngs = nnx.Rngs(42)
    return DDPMModel(ddpm_config, rngs=rngs)


@pytest.fixture
def sample_batch():
    """Create a sample training batch."""
    key = jax.random.PRNGKey(0)
    images = jax.random.normal(key, (4, 8, 8, 1))
    return {"images": images}


class TestTrainerNNXSupport:
    """Test that Trainer properly supports NNX modules."""

    def test_trainer_accepts_nnx_model(self, ddpm_model, training_config):
        """Trainer should accept NNX modules without error."""

        def loss_fn(model, batch, rng, step):
            del step
            x = batch["images"]
            t_key, noise_key = jax.random.split(rng)
            t = jax.random.randint(t_key, (x.shape[0],), 0, model.noise_steps)
            noisy_x, noise = model.forward_diffusion(x, t, rngs=nnx.Rngs(noise=noise_key))
            pred = model(noisy_x, t)
            loss = jnp.mean((noise - pred["predicted_noise"]) ** 2)
            return loss, {"loss": loss}

        trainer = Trainer(
            model=ddpm_model,
            training_config=training_config,
            loss_fn=loss_fn,
            rng=jax.random.PRNGKey(0),
        )

        assert trainer is not None
        assert trainer.model is ddpm_model

    def test_trainer_train_step_works_with_nnx_model(
        self, ddpm_model, training_config, sample_batch
    ):
        """Trainer.train_step should work with NNX models without TraceContextError."""

        def loss_fn(model, batch, rng, step):
            del step
            x = batch["images"]
            t_key, noise_key = jax.random.split(rng)
            t = jax.random.randint(t_key, (x.shape[0],), 0, model.noise_steps)
            noisy_x, noise = model.forward_diffusion(x, t, rngs=nnx.Rngs(noise=noise_key))
            pred = model(noisy_x, t)
            loss = jnp.mean((noise - pred["predicted_noise"]) ** 2)
            return loss, {"loss": loss}

        trainer = Trainer(
            model=ddpm_model,
            training_config=training_config,
            loss_fn=loss_fn,
            rng=jax.random.PRNGKey(0),
        )

        # This should NOT raise TraceContextError
        metrics = trainer.train_step(sample_batch)

        assert "loss" in metrics
        assert jnp.isfinite(metrics["loss"])

    def test_trainer_multiple_steps_reduce_loss(self, ddpm_model, training_config, sample_batch):
        """Multiple training steps should reduce loss (model is learning)."""

        def loss_fn(model, batch, rng, step):
            del step
            x = batch["images"]
            t_key, noise_key = jax.random.split(rng)
            t = jax.random.randint(t_key, (x.shape[0],), 0, model.noise_steps)
            noisy_x, noise = model.forward_diffusion(x, t, rngs=nnx.Rngs(noise=noise_key))
            pred = model(noisy_x, t)
            loss = jnp.mean((noise - pred["predicted_noise"]) ** 2)
            return loss, {"loss": loss}

        trainer = Trainer(
            model=ddpm_model,
            training_config=training_config,
            loss_fn=loss_fn,
            rng=jax.random.PRNGKey(0),
        )

        # Run multiple steps
        losses = []
        for _ in range(10):
            metrics = trainer.train_step(sample_batch)
            losses.append(float(metrics["loss"]))

        # Loss should generally decrease (or at least not explode)
        assert losses[-1] < losses[0] * 2  # Allow some variance but no explosion
        assert all(jnp.isfinite(l) for l in losses)

    def test_trainer_preserves_model_state(self, ddpm_model, training_config, sample_batch):
        """Training should update model parameters in-place (NNX style)."""

        def loss_fn(model, batch, rng, step):
            del step
            x = batch["images"]
            t_key, noise_key = jax.random.split(rng)
            t = jax.random.randint(t_key, (x.shape[0],), 0, model.noise_steps)
            noisy_x, noise = model.forward_diffusion(x, t, rngs=nnx.Rngs(noise=noise_key))
            pred = model(noisy_x, t)
            loss = jnp.mean((noise - pred["predicted_noise"]) ** 2)
            return loss, {"loss": loss}

        # Get initial param values
        initial_params = jax.tree.map(
            lambda x: x.copy() if hasattr(x, "copy") else x, nnx.state(ddpm_model, nnx.Param)
        )

        trainer = Trainer(
            model=ddpm_model,
            training_config=training_config,
            loss_fn=loss_fn,
            rng=jax.random.PRNGKey(0),
        )

        # Train for a few steps
        for _ in range(5):
            trainer.train_step(sample_batch)

        # Get updated params
        updated_params = nnx.state(ddpm_model, nnx.Param)

        # At least some params should have changed
        params_changed = False
        for init_leaf, updated_leaf in zip(
            jax.tree.leaves(initial_params), jax.tree.leaves(updated_params)
        ):
            if not jnp.allclose(init_leaf, updated_leaf):
                params_changed = True
                break

        assert params_changed, "Model parameters should be updated after training"


_STEP_CACHE_KEY_RE = re.compile(r"(jit_compiled_step-[0-9a-f]+)")


def _mse_loss(
    model: nnx.Module, batch: dict[str, jax.Array], rng: jax.Array, step: jax.Array
) -> tuple[jax.Array, dict[str, jax.Array]]:
    del rng, step
    pred = model(batch["x"])
    loss = jnp.mean((pred - batch["y"]) ** 2)
    return loss, {"mse": loss}


class _TinyMLP(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.fc1 = nnx.Linear(8, 16, rngs=rngs)
        self.fc2 = nnx.Linear(16, 4, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(nnx.relu(self.fc1(x)))


@contextlib.contextmanager
def _temporary_persistent_cache(
    cache_dir: Path,
) -> Generator[tuple[list[str], list[str]], None, None]:
    """Enable JAX's persistent compilation cache in ``cache_dir`` and capture hits and logs."""
    prev_dir = jax.config.jax_compilation_cache_dir
    prev_min_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    prev_min_bytes = jax.config.jax_persistent_cache_min_entry_size_bytes

    hit_events: list[str] = []
    compiler_messages: list[str] = []

    def _on_event(event: str) -> None:
        if event == "/jax/compilation_cache/cache_hits":
            hit_events.append(event)

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            compiler_messages.append(record.getMessage())

    compiler_logger = logging.getLogger("jax._src.compiler")
    prev_level = compiler_logger.level
    handler = _CaptureHandler()
    compiler_logger.addHandler(handler)
    compiler_logger.setLevel(logging.DEBUG)
    jax.monitoring.register_event_listener(_on_event)

    compilation_cache.reset_cache()
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    try:
        yield hit_events, compiler_messages
    finally:
        jax.monitoring.unregister_event_listener(_on_event)
        compiler_logger.removeHandler(handler)
        compiler_logger.setLevel(prev_level)
        jax.config.update("jax_compilation_cache_dir", prev_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", prev_min_secs)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", prev_min_bytes)
        compilation_cache.reset_cache()


def _extract_step_keys(messages: list[str], *, only_hits: bool = False) -> list[str]:
    keys: list[str] = []
    for msg in messages:
        if only_hits and "Persistent compilation cache hit" not in msg:
            continue
        match = _STEP_CACHE_KEY_RE.search(msg)
        if match is not None:
            keys.append(match.group(1))
    return keys


def test_two_identical_trainers_reuse_persistent_compilation_cache(tmp_path: Path) -> None:
    """Two Trainers with equal configs share a persistent cache entry for their compiled step."""
    opt_cfg = OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3)
    sched_cfg = SchedulerConfig(
        name="cos", scheduler_type="cosine", cycle_length=20, min_lr_ratio=0.1
    )
    train_cfg_a = TrainingConfig(
        name="run_a", optimizer=opt_cfg, scheduler=sched_cfg, batch_size=4, num_epochs=1
    )
    train_cfg_b = TrainingConfig(
        name="run_b", optimizer=opt_cfg, scheduler=sched_cfg, batch_size=4, num_epochs=1
    )
    batch = {
        "x": jax.random.normal(jax.random.key(10), (4, 8)),
        "y": jax.random.normal(jax.random.key(11), (4, 4)),
    }

    m1 = _TinyMLP(rngs=nnx.Rngs(0))
    m2 = _TinyMLP(rngs=nnx.Rngs(0))
    t1 = Trainer(m1, train_cfg_a, loss_fn=_mse_loss, rng=jax.random.key(7))
    t2 = Trainer(m2, train_cfg_b, loss_fn=_mse_loss, rng=jax.random.key(7))

    with _temporary_persistent_cache(tmp_path) as (hit_events, compiler_messages):
        out1 = t1.train_step(batch)
        first_keys = _extract_step_keys(compiler_messages)
        assert first_keys, f"expected jit_compiled_step cache key in logs, got {compiler_messages}"
        first_key = first_keys[-1]

        hits_before_second = len(hit_events)
        msg_start = len(compiler_messages)
        out2 = t2.train_step(batch)

        second_hit_keys = _extract_step_keys(compiler_messages[msg_start:], only_hits=True)
        assert len(hit_events) > hits_before_second
        assert first_key in second_hit_keys, (
            f"expected persistent cache hit for {first_key!r}, got {second_hit_keys!r}"
        )

    assert out1["loss"] == out2["loss"]
    for leaf1, leaf2 in zip(
        jax.tree.leaves(nnx.state(m1, nnx.Param)),
        jax.tree.leaves(nnx.state(m2, nnx.Param)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(leaf1), np.asarray(leaf2))


def test_vae_trainer_beta_sweep_reuses_persistent_compilation_cache(tmp_path: Path) -> None:
    """VAETrainer sweeps across beta values lower to one HLO module and hit the persistent cache."""
    enc = EncoderConfig(
        name="enc", input_shape=(8, 8, 1), latent_dim=4, hidden_dims=(16,), activation="relu"
    )
    dec = DecoderConfig(
        name="dec", latent_dim=4, output_shape=(8, 8, 1), hidden_dims=(16,), activation="relu"
    )
    vae_cfg = VAEConfig(name="vae", encoder=enc, decoder=dec, encoder_type="dense")
    vae_train_cfg = TrainingConfig(
        name="vae_train",
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
        batch_size=4,
        num_epochs=1,
    )
    vae_batch = {"image": jax.random.uniform(jax.random.key(20), (4, 8, 8, 1))}

    v1 = VAE(vae_cfg, rngs=nnx.Rngs(0))
    v2 = VAE(vae_cfg, rngs=nnx.Rngs(0))
    obj1 = VAETrainer(VAETrainingConfig(beta=0.1, kl_annealing="none")).create_loss_fn()
    obj2 = VAETrainer(VAETrainingConfig(beta=4.0, kl_annealing="none")).create_loss_fn()
    vt1 = Trainer(v1, vae_train_cfg, loss_fn=obj1, rng=jax.random.key(0))
    vt2 = Trainer(v2, vae_train_cfg, loss_fn=obj2, rng=jax.random.key(0))

    with _temporary_persistent_cache(tmp_path) as (hit_events, compiler_messages):
        out1 = vt1.train_step(vae_batch)
        first_keys = _extract_step_keys(compiler_messages)
        assert first_keys, f"expected jit_compiled_step cache key in logs, got {compiler_messages}"
        first_key = first_keys[-1]

        hits_before_second = len(hit_events)
        msg_start = len(compiler_messages)
        out2 = vt2.train_step(vae_batch)

        second_hit_keys = _extract_step_keys(compiler_messages[msg_start:], only_hits=True)
        assert len(hit_events) > hits_before_second
        assert first_key in second_hit_keys, (
            f"expected persistent cache hit for {first_key!r} across beta sweep, "
            f"got {second_hit_keys!r}"
        )

    assert float(out1["kl_weight"]) == pytest.approx(0.1)
    assert float(out2["kl_weight"]) == pytest.approx(4.0)
    assert out1["loss"] != out2["loss"]


def test_deleted_trainer_releases_loss_closure() -> None:
    """Deleting a Trainer releases its compiled step and captured loss closure (#171)."""
    train_cfg = TrainingConfig(
        name="gc_check",
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
        batch_size=4,
        num_epochs=1,
    )
    batch = {
        "x": jax.random.normal(jax.random.key(10), (4, 8)),
        "y": jax.random.normal(jax.random.key(11), (4, 4)),
    }
    closure_refs: list[weakref.ref] = []

    def _run_and_drop(seed: int) -> None:
        captured = np.full((1024, 1024), float(seed), dtype=np.float32)

        def _closure_loss(
            model: nnx.Module, b: dict[str, jax.Array], rng: jax.Array, step: jax.Array
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            del rng, step
            pred = model(b["x"])
            loss = jnp.mean((pred - b["y"]) ** 2) + float(captured[0, 0]) * 0.0
            return loss, {"mse": loss}

        closure_refs.append(weakref.ref(_closure_loss))
        model = _TinyMLP(rngs=nnx.Rngs(seed))
        trainer = Trainer(model, train_cfg, loss_fn=_closure_loss, rng=jax.random.key(seed))
        trainer.train_step(batch)
        trainer.evaluate(batch, batch_size=4)

    for seed in range(3):
        _run_and_drop(seed)

    gc.collect()
    alive = sum(ref() is not None for ref in closure_refs)
    assert alive == 0, f"expected 0 live loss closures after Trainer deletion, found {alive}/3"
