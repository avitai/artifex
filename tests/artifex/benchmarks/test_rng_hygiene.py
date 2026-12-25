"""RNG hygiene tests for normalizing flows, benchmarks, metrics, datasets, and models (#168)."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.benchmarks.core.nnx import BenchmarkBase
from artifex.benchmarks.datasets.ffhq import FFHQDataset
from artifex.benchmarks.datasets.geometric import ShapeNetDataset
from artifex.benchmarks.datasets.protein_dataset import SyntheticProteinDataset
from artifex.benchmarks.metrics.image import FIDMetric, ISMetric
from artifex.benchmarks.metrics.style_metrics import StyleMixingMetric
from artifex.benchmarks.suites.geometric_suite import GeometricBenchmarkSuite
from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    DataConfig,
    EvaluationConfig,
    RealNVPConfig,
)
from artifex.generative_models.core.protocols.metrics import MetricBase
from artifex.generative_models.models.flow.made import create_made
from artifex.generative_models.models.flow.real_nvp import RealNVP


_SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "artifex"


def _make_real_nvp() -> RealNVP:
    config = RealNVPConfig(
        name="rng_hygiene_realnvp",
        coupling_network=CouplingNetworkConfig(
            name="coupling",
            hidden_dims=(16, 16),
            activation="relu",
            network_type="mlp",
        ),
        input_dim=4,
        num_coupling_layers=2,
    )
    return RealNVP(config, rngs=nnx.Rngs(0))


def test_flow_methods_reject_unused_rngs_and_transform_cleanly() -> None:
    """Deterministic flow methods reject unused rngs and preserve accuracy across transforms."""
    flow = _make_real_nvp()
    x = jax.random.normal(jax.random.key(7), (4, 4), dtype=jnp.float32)
    z, log_det = flow.forward(x)

    with pytest.raises(TypeError):
        flow.forward(x, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        flow.inverse(z, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        flow.log_prob(x, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        flow.loss_fn(x, {}, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        create_made(input_dim=4, hidden_dims=(8,))  # type: ignore[call-arg]

    @nnx.jit
    def jit_log_prob(mod: RealNVP, arr: jax.Array) -> jax.Array:
        return mod.log_prob(arr)

    lp_eager = flow.log_prob(x)
    lp_jit = jit_log_prob(flow, x)
    lp_view = nnx.view(flow, deterministic=True, raise_if_not_found=False).log_prob(x)
    assert jnp.all(jnp.isfinite(lp_eager))
    assert jnp.all(jnp.isfinite(log_det))
    assert jnp.array_equal(lp_eager, lp_view)

    # Derive forward-error condition numbers at x for float32 transform parity.
    graphdef, state = nnx.split(flow)
    state_f64 = jax.tree.map(
        lambda leaf: (
            jnp.asarray(np.asarray(leaf, dtype=np.float64))
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
            else leaf
        ),
        state,
    )
    x_f64 = jnp.asarray(np.asarray(x, dtype=np.float64))
    with jax.enable_x64(True):
        flow_f64 = nnx.merge(graphdef, state_f64)
        ref_lp = flow_f64.log_prob(x_f64)
        lp_kappa = float(mixed_condition_number(flow_f64.log_prob, x_f64))
        ref_grad = jax.grad(lambda arr: jnp.mean(flow_f64.log_prob(arr)))(x_f64)
        grad_kappa = float(
            mixed_condition_number(
                lambda arr: jax.grad(lambda v: jnp.mean(flow_f64.log_prob(v)))(arr),
                x_f64,
            )
        )

    assert_forward_error(lp_eager, ref_lp, condition=lp_kappa, what="RealNVP eager log_prob")
    assert_forward_error(lp_jit, ref_lp, condition=lp_kappa, what="RealNVP nnx.jit log_prob")

    grads = nnx.grad(lambda m, arr: jnp.mean(m.log_prob(arr)), argnums=1)(flow, x)
    assert grads.shape == x.shape
    assert_forward_error(grads, ref_grad, condition=grad_kappa, what="RealNVP nnx.grad log_prob")

    def single_lp(arr: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, state).log_prob(arr[None, :])[0]

    vmapped_lp = jax.jit(jax.vmap(single_lp))(x)
    assert_forward_error(vmapped_lp, ref_lp, condition=lp_kappa, what="RealNVP vmap log_prob")


def test_no_stored_self_rngs_in_src_tree() -> None:
    """No production module in src/artifex/ stores mutable self.rngs state."""
    offenders: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr == "rngs"
                ):
                    rel = path.relative_to(_SRC_ROOT)
                    offenders.append(f"{rel}:{node.lineno}")
    assert offenders == [], f"Found stored self.rngs assignments: {offenders}"


def test_metric_and_benchmark_classes_reject_stored_rngs_and_require_call_time_rngs(
    tmp_path: Path,
) -> None:
    """Metrics, datasets, and benchmarks hold no .rngs and use explicit call-time rngs."""

    class _SimpleMetric(MetricBase):
        def compute(self, real_data: jax.Array, generated_data: jax.Array) -> dict[str, float]:
            return {"diff": float(jnp.mean(jnp.abs(real_data - generated_data)))}

        def validate_inputs(self, real_data: jax.Array, generated_data: jax.Array) -> None:
            del real_data, generated_data

    with pytest.raises(TypeError):
        _SimpleMetric(name="m", rngs=nnx.Rngs(0))  # type: ignore[call-arg]
    simple_metric = _SimpleMetric(name="m")
    assert not hasattr(simple_metric, "rngs")

    class _SimpleBenchmark(BenchmarkBase):
        def _setup_benchmark_components(self, *, rngs: nnx.Rngs) -> None:
            self.layer = nnx.Linear(4, 4, rngs=rngs)

        def run_training(self) -> dict[str, float]:
            return {"loss": 0.0}

        def run_evaluation(self) -> dict[str, float]:
            return {"score": 1.0}

        def get_performance_targets(self) -> dict[str, float]:
            return {"score": 0.5}

    bench = _SimpleBenchmark(EvaluationConfig(name="b", metrics=("score",)), rngs=nnx.Rngs(3))
    assert not hasattr(bench, "rngs")
    x = jax.random.normal(jax.random.key(9), (2, 4), dtype=jnp.float32)

    @nnx.jit
    def jit_layer(mod: _SimpleBenchmark, arr: jax.Array) -> jax.Array:
        return mod.layer(arr)

    assert jnp.array_equal(bench.layer(x), jit_layer(bench, x))

    # Datasets require explicit call-time rngs for stochastic batches and hold no .rngs.
    ffhq = FFHQDataset(image_size=16, num_samples=16, demo_mode=True, rngs=nnx.Rngs(1))
    assert not hasattr(ffhq, "rngs")
    with pytest.raises(TypeError):
        ffhq.get_few_shot_batch(num_samples=4)  # type: ignore[call-arg]
    batch_a = ffhq.get_few_shot_batch(num_samples=4, rngs=nnx.Rngs(11))
    batch_b = ffhq.get_few_shot_batch(num_samples=4, rngs=nnx.Rngs(11))
    batch_c = ffhq.get_few_shot_batch(num_samples=4, rngs=nnx.Rngs(12))
    assert jnp.array_equal(batch_a["indices"], batch_b["indices"])
    assert not jnp.array_equal(batch_a["indices"], batch_c["indices"])

    shapenet_cfg = DataConfig(
        name="sn",
        dataset_name="shapenet",
        metadata={"num_points": 16, "models_per_synset": 4, "demo_mode": True},
    )
    shapenet = ShapeNetDataset(str(tmp_path / "sn"), config=shapenet_cfg, rngs=nnx.Rngs(2))
    assert not hasattr(shapenet, "rngs")
    with pytest.raises(TypeError):
        shapenet.get_batch(2)  # type: ignore[call-arg]
    sn_a = shapenet.get_batch(2, rngs=nnx.Rngs(21))
    sn_b = shapenet.get_batch(2, rngs=nnx.Rngs(21))
    assert jnp.array_equal(sn_a["point_clouds"], sn_b["point_clouds"])

    protein_cfg = DataConfig(
        name="prot",
        dataset_name="synthetic_protein",
        metadata={"num_samples": 12, "num_residues": 6, "num_atoms": 4, "demo_mode": True},
    )
    protein = SyntheticProteinDataset(str(tmp_path / "prot"), config=protein_cfg, rngs=nnx.Rngs(3))
    assert not hasattr(protein, "rngs")
    with pytest.raises(TypeError):
        protein.get_batch(2)  # type: ignore[call-arg]
    pr_a = protein.get_batch(2, rngs=nnx.Rngs(31))
    pr_b = protein.get_batch(2, rngs=nnx.Rngs(31))
    assert jnp.array_equal(pr_a["coordinates"], pr_b["coordinates"])

    # Metrics hold no .rngs and require call-time rngs when sampling.
    fid_cfg = EvaluationConfig(
        name="fid",
        metrics=("fid",),
        metric_params={"fid": {"mock_inception": True, "demo_mode": True}},
    )
    fid = FIDMetric(rngs=nnx.Rngs(4), config=fid_cfg)
    assert not hasattr(fid, "rngs")
    is_cfg = EvaluationConfig(
        name="is",
        metrics=("inception_score",),
        metric_params={"inception_score": {"mock_inception": True, "demo_mode": True}},
    )
    is_metric = ISMetric(rngs=nnx.Rngs(5), config=is_cfg)
    assert not hasattr(is_metric, "rngs")
    sm_cfg = EvaluationConfig(
        name="sm",
        metrics=("style_mixing",),
        metric_params={"style_mixing": {"demo_mode": True}},
        metadata={"demo_mode": True},
    )
    sm_metric = StyleMixingMetric(rngs=nnx.Rngs(6), config=sm_cfg)
    assert not hasattr(sm_metric, "rngs")

    with pytest.raises(TypeError):
        GeometricBenchmarkSuite(config={}, rngs=nnx.Rngs(7))  # type: ignore[call-arg]
    suite = GeometricBenchmarkSuite(config={})
    assert not hasattr(suite, "rngs")
