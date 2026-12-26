import importlib.util
from pathlib import Path

import jax
import numpy as np
from flax import nnx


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


def test_geometric_benchmark_demo_runs_with_current_trainer_api(tmp_path: Path) -> None:
    """Ported geometric benchmark demo executes Trainer.train_step and Trainer.evaluate."""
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
            "dropout": 0.1,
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

    assert trainer.step >= 1
    assert np.isfinite(demo_trainer.training_history["train_losses"][-1])
    assert np.isfinite(demo_trainer.training_history["val_losses"][-1])
    assert all(np.isfinite(float(v)) for v in final_metrics.values())
    assert sum(x.size for x in jax.tree.leaves(nnx.state(trainer.model, nnx.Param))) > 0
    assert (tmp_path / "demo" / "training_report.json").exists()
