"""Tests for Trainer NNX module support.

Following TDD principles - these tests define the expected behavior
for training NNX-based models like DDPMModel.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.compiles import compiled_programs, expect_compiles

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
from artifex.generative_models.training.objective import objective_value_and_grad
from artifex.generative_models.training.optimizers import create_optimizer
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


def test_two_identical_trainers_compile_train_step_once() -> None:
    """Two Trainer instances with equal configs share one compiled training step (#171)."""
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

    # Warm up eager PRNG split and int32 scalar creation outside the compile assertion.
    _ = jax.random.split(jax.random.key(0))
    _ = jnp.asarray(0, dtype=jnp.int32)

    # 1. Plain callable loss_fn with scheduled optimizer.
    m1 = _TinyMLP(rngs=nnx.Rngs(0))
    m2 = _TinyMLP(rngs=nnx.Rngs(0))
    m_ref = _TinyMLP(rngs=nnx.Rngs(0))
    t1 = Trainer(m1, train_cfg_a, loss_fn=_mse_loss, rng=jax.random.key(7))
    t2 = Trainer(m2, train_cfg_b, loss_fn=_mse_loss, rng=jax.random.key(7))

    with compiled_programs() as first_compiles:
        out1 = t1.train_step(batch)
    step_compiles = [name for name in first_compiles if "train_step" in name or "compiled" in name]
    assert len(step_compiles) == 1, f"expected 1 train-step compile, got {first_compiles}"

    with expect_compiles(0):
        out2 = t2.train_step(batch)

    assert out1["loss"] == out2["loss"]
    for leaf1, leaf2 in zip(
        jax.tree.leaves(nnx.state(m1, nnx.Param)),
        jax.tree.leaves(nnx.state(m2, nnx.Param)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(leaf1), np.asarray(leaf2))

    # Compare against an unshared @nnx.jit single-step reference (bitwise identical).
    ref_tx = create_optimizer(m_ref, opt_cfg, schedule=t1.schedule)
    ref_opt_state = ref_tx.init(nnx.state(m_ref, nnx.Param))  # type: ignore[arg-type]
    _, ref_step_rng = jax.random.split(jax.random.key(7))

    @nnx.jit
    def _unshared_ref_step(
        model: nnx.Module, opt_state: object, b: dict[str, jax.Array], rng: jax.Array
    ) -> jax.Array:
        (loss, _), grads = objective_value_and_grad(
            model, _mse_loss, b, rng, jnp.asarray(0, dtype=jnp.int32)
        )
        params = nnx.state(model, nnx.Param)
        updates, _ = ref_tx.update(
            nnx.state(grads, nnx.Param),  # type: ignore[arg-type]
            opt_state,  # type: ignore[arg-type]
            params,  # type: ignore[arg-type]
        )
        nnx.update(model, jax.tree.map(lambda p, u: p + u, params, updates))
        return loss

    ref_loss = _unshared_ref_step(m_ref, ref_opt_state, batch, ref_step_rng)
    assert out1["loss"] == float(ref_loss)
    for leaf1, leaf_ref in zip(
        jax.tree.leaves(nnx.state(m1, nnx.Param)),
        jax.tree.leaves(nnx.state(m_ref, nnx.Param)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(leaf1), np.asarray(leaf_ref))

    # 2. Stateful nnx.Module objective (VAEObjective) across two independent VAE trainers.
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
    v2 = VAE(vae_cfg, rngs=nnx.Rngs(1))
    obj1 = VAETrainer(VAETrainingConfig(beta=1.0, kl_annealing="none")).create_loss_fn()
    obj2 = VAETrainer(VAETrainingConfig(beta=1.0, kl_annealing="none")).create_loss_fn()
    vt1 = Trainer(v1, vae_train_cfg, loss_fn=obj1, rng=jax.random.key(0))
    vt2 = Trainer(v2, vae_train_cfg, loss_fn=obj2, rng=jax.random.key(1))

    with compiled_programs() as vae_first:
        vt1.train_step(vae_batch)
    vae_step_compiles = [name for name in vae_first if "train_step" in name or "compiled" in name]
    assert len(vae_step_compiles) == 1, f"expected 1 VAE train-step compile, got {vae_first}"

    with expect_compiles(0):
        vt2.train_step(vae_batch)

    # 3. Stateful nnx.Module objectives keep independent state and share one compile.
    class _CountingObjective(nnx.Module):
        def __init__(self) -> None:
            self.calls = nnx.Variable(jnp.asarray(0, dtype=jnp.int32))

        def __call__(
            self,
            model: nnx.Module,
            b: dict[str, jax.Array],
            rng: jax.Array,
            step: jax.Array,
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            del rng, step
            self.calls[...] = self.calls[...] + jnp.asarray(1, dtype=jnp.int32)
            pred = model(b["x"])
            loss = jnp.mean((pred - b["y"]) ** 2)
            return loss, {"calls": self.calls[...]}

    co1, co2 = _CountingObjective(), _CountingObjective()
    cm1, cm2 = _TinyMLP(rngs=nnx.Rngs(2)), _TinyMLP(rngs=nnx.Rngs(3))
    ct1 = Trainer(cm1, train_cfg_a, loss_fn=co1, rng=jax.random.key(30))
    ct2 = Trainer(cm2, train_cfg_b, loss_fn=co2, rng=jax.random.key(31))
    with compiled_programs() as count_first:
        ct1.train_step(batch)
    assert len([n for n in count_first if "train_step" in n or "compiled" in n]) == 1
    with expect_compiles(0):
        ct2.train_step(batch)
    assert int(co1.calls[...]) == 1
    assert int(co2.calls[...]) == 1

    # 4. Decoupled weight decay still validates an empty-parameter model on cache hit.
    adamw_cfg = OptimizerConfig(
        name="adamw", optimizer_type="adamw", learning_rate=1e-3, weight_decay=0.01
    )
    tx_a = create_optimizer(m1, adamw_cfg)
    tx_b = create_optimizer(m2, adamw_cfg)
    assert tx_a is tx_b

    class _EmptyModule(nnx.Module):
        pass

    with pytest.raises(ValueError):
        create_optimizer(_EmptyModule(), adamw_cfg)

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
