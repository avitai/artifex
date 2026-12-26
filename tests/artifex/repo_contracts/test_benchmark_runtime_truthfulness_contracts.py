import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.sampling.inference import inference_view


REPO_ROOT = Path(__file__).resolve().parents[3]


BENCHMARK_DOCS = [
    REPO_ROOT / "docs" / "tutorials" / "geometric" / "geometric-benchmark-demo.md",
    REPO_ROOT / "docs" / "tutorials" / "vae" / "multi-beta-vae-benchmark-demo.md",
]


def test_benchmark_docs_are_explicitly_demo_only() -> None:
    for path in BENCHMARK_DOCS:
        contents = path.read_text(encoding="utf-8")
        assert "**Status:** `Demo-only benchmark walkthrough`" in contents
        assert "demo_mode=True" in contents or 'data_source="synthetic"' in contents
        assert "complete benchmark suite" not in contents.lower()
        assert "automatic fallbacks" not in contents.lower()


def test_benchmark_index_describes_narrow_public_surface() -> None:
    contents = (REPO_ROOT / "docs" / "benchmarks" / "index.md").read_text(encoding="utf-8")

    assert "There is no supported public benchmark CLI runner" in contents
    assert "demo_mode=True" in contents
    assert "complete benchmarking framework" not in contents
    assert "Run benchmarks on your models with just a few lines of code" not in contents


def test_benchmark_cli_modules_are_status_helpers_only() -> None:
    benchmark_cli = (
        REPO_ROOT / "src" / "artifex" / "benchmarks" / "cli" / "benchmark_runner.py"
    ).read_text(encoding="utf-8")
    optimization_cli = (
        REPO_ROOT / "src" / "artifex" / "benchmarks" / "cli" / "optimization_benchmark.py"
    ).read_text(encoding="utf-8")

    assert "Retained benchmark CLI status helper" in benchmark_cli
    assert "There is no supported public benchmark CLI runner" in benchmark_cli
    assert "DummyModel" not in benchmark_cli
    assert "simulated" not in benchmark_cli.lower()

    assert "deprecated optimization benchmark CLI" in optimization_cli
    assert "There is no supported public optimization benchmark CLI" in optimization_cli


def test_benchmark_examples_opt_into_demo_mode_in_code() -> None:
    geometric = (
        REPO_ROOT / "examples" / "generative_models" / "geometric" / "geometric_benchmark_demo.py"
    ).read_text(encoding="utf-8")
    vae = (
        REPO_ROOT / "examples" / "generative_models" / "vae" / "multi_beta_vae_benchmark_demo.py"
    ).read_text(encoding="utf-8")

    assert '"data_source": "synthetic"' in geometric
    assert '"demo_mode": True' in geometric
    assert "demo_mode=True" in vae


def _numpy_chamfer_and_loss_with_condition(
    pred_points: np.ndarray,
    target_points: np.ndarray,
    embeddings: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute float64 NumPy Chamfer and total loss plus derived mixed condition numbers."""
    p64 = np.asarray(pred_points, dtype=np.float64)
    t64 = np.asarray(target_points, dtype=np.float64)
    e64 = np.asarray(embeddings, dtype=np.float64)

    diff = p64[:, :, None, :] - t64[:, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    chamfer_per_sample = np.mean(np.min(dist2, axis=2), axis=1) + np.mean(
        np.min(dist2, axis=1), axis=1
    )
    ref_chamfer = float(np.mean(chamfer_per_sample))
    ref_total = float(ref_chamfer + np.mean(e64 * e64) * 0.001)

    shapes = [p64.shape, t64.shape, e64.shape]
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0, *sizes])
    theta_chamfer = np.concatenate([p64.ravel(), t64.ravel()])
    theta_total = np.concatenate([p64.ravel(), t64.ravel(), e64.ravel()])

    with jax.enable_x64(True):

        def _chamfer_from_flat(flat: jax.Array) -> jax.Array:
            pf = flat[: int(offsets[1])].reshape(shapes[0])
            tf = flat[int(offsets[1]) : int(offsets[2])].reshape(shapes[1])
            d2 = jnp.sum((pf[:, :, None, :] - tf[:, None, :, :]) ** 2, axis=-1)
            return jnp.mean(
                jnp.mean(jnp.min(d2, axis=2), axis=1) + jnp.mean(jnp.min(d2, axis=1), axis=1)
            )

        def _total_from_flat(flat: jax.Array) -> jax.Array:
            ef = flat[int(offsets[2]) :].reshape(shapes[2])
            return _chamfer_from_flat(flat[: int(offsets[2])]) + jnp.mean(ef * ef) * 0.001

        kappa_chamfer = float(
            mixed_condition_number(
                _chamfer_from_flat, jnp.asarray(theta_chamfer, dtype=jnp.float64)
            )
        )
        kappa_total = float(
            mixed_condition_number(_total_from_flat, jnp.asarray(theta_total, dtype=jnp.float64))
        )

    return ref_chamfer, kappa_chamfer, ref_total, kappa_total


def test_geometric_benchmark_demo_runs_with_current_trainer_api(tmp_path: Path) -> None:
    """Ported geometric benchmark demo executes Trainer.train_step, evaluate, and checkpointing."""
    script = (
        REPO_ROOT / "examples" / "generative_models" / "geometric" / "geometric_benchmark_demo.py"
    )
    spec = importlib.util.spec_from_file_location("geometric_benchmark_demo", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    demo_config = {
        "workdir": str(tmp_path / "demo"),
        "dataset": {
            "data_path": str(tmp_path / "shapenet"),
            "num_points": 32,
            "synsets": ["02691156"],
            "normalize": True,
            "data_source": "synthetic",
            "demo_mode": True,
            "models_per_synset": 10,
            "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
        },
        "model": {
            "embed_dim": 32,
            "num_points": 32,
            "num_layers": 1,
            "num_heads": 4,
            "dropout": 0.0,
        },
        "training": {
            "batch_size": 4,
            "num_epochs": 1,
            "log_freq": 1,
            "eval_freq": 1,
            "save_freq": 1,
            "optimizer": {
                "optimizer_type": "adam",
                "learning_rate": 1e-4,
                "weight_decay": 0.0,
                "beta1": 0.9,
                "beta2": 0.999,
                "eps": 1e-8,
            },
            "scheduler": {
                "scheduler_type": "cosine",
                "warmup_steps": 0,
                "min_lr_ratio": 0.01,
            },
        },
    }

    demo_trainer = module.GeometricDemoTrainer(demo_config, nnx.Rngs(0))
    trainer, final_metrics = demo_trainer.train()

    expected_steps = demo_config["training"]["num_epochs"] * max(
        1, demo_trainer.dataset_info["train_size"] // demo_config["training"]["batch_size"]
    )
    assert trainer.step == expected_steps
    assert all(np.isfinite(float(v)) for v in final_metrics.values())

    # Independent float64 NumPy Chamfer and total loss reference over the full validation split.
    val_clouds = demo_trainer.dataset.data["val"]["point_clouds"]
    eval_model = inference_view(trainer.model)
    val_preds = eval_model(val_clouds, rngs=nnx.Rngs(dropout=0))
    ref_chamfer, kappa_chamfer, ref_total, kappa_total = _numpy_chamfer_and_loss_with_condition(
        np.asarray(val_preds["positions"]),
        np.asarray(val_clouds),
        np.asarray(val_preds["embeddings"]),
    )
    assert_forward_error(
        jnp.asarray(demo_trainer.training_history["val_losses"][-1], dtype=jnp.float32),
        jnp.asarray(ref_total, dtype=jnp.float64),
        condition=kappa_total,
        what="geometric demo validation total loss",
    )
    assert_forward_error(
        jnp.asarray(
            demo_trainer.training_history["val_metrics"][-1]["val_chamfer_loss"], dtype=jnp.float32
        ),
        jnp.asarray(ref_chamfer, dtype=jnp.float64),
        condition=kappa_chamfer,
        what="geometric demo validation Chamfer distance",
    )

    # Saved Orbax checkpoint restores every parameter leaf equal to nnx.state(trainer.model, Param).
    saved_params = jax.tree.map(lambda x: np.asarray(x).copy(), nnx.state(trainer.model, nnx.Param))
    fresh_demo = module.GeometricDemoTrainer(demo_config, nnx.Rngs(99))
    restored_trainer = fresh_demo._create_trainer()
    restored_trainer.load_checkpoint()
    assert restored_trainer.step == trainer.step
    restored_params = nnx.state(restored_trainer.model, nnx.Param)
    for expected_leaf, actual_leaf in zip(
        jax.tree.leaves(saved_params), jax.tree.leaves(restored_params), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(actual_leaf), expected_leaf)

    # Empty validation split returns no synthetic 0.0 val_loss.
    demo_trainer.dataset.data["val"]["point_clouds"] = val_clouds[:0]
    assert demo_trainer._validate_epoch(trainer) == {}
