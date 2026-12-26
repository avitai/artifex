"""RNG hygiene tests for normalizing flows, benchmarks, metrics, datasets, and models (#168)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.rng import fold_in_name
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.benchmarks.core.nnx import BenchmarkBase
from artifex.benchmarks.datasets.ffhq import FFHQDataset
from artifex.benchmarks.datasets.geometric import ShapeNetDataset
from artifex.benchmarks.datasets.protein_dataset import SyntheticProteinDataset
from artifex.benchmarks.datasets.synthetic_datasets import (
    create_gaussian_mixture,
    create_image_dataset,
)
from artifex.benchmarks.metrics.precision_recall import PrecisionRecallBenchmark
from artifex.benchmarks.suites.protein_benchmarks import (
    ProteinBenchmarkSuite,
    ProteinStructureBenchmark,
)
from artifex.data.protein.dataset import create_synthetic_protein_dataset
from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    DataConfig,
    EvaluationConfig,
    GraphConfig,
    GraphNetworkConfig,
    MeshConfig,
    MeshNetworkConfig,
    OptimizerConfig,
    PixelCNNConfig,
    PointCloudConfig,
    PointCloudNetworkConfig,
    ProteinMixinConfig,
    RealNVPConfig,
    TrainingConfig,
    VoxelConfig,
    VoxelNetworkConfig,
)
from artifex.generative_models.extensions.protein.mixin import ProteinMixinExtension
from artifex.generative_models.modalities.tabular.base import TabularModalityConfig
from artifex.generative_models.modalities.tabular.datasets import (
    generate_synthetic_tabular_data,
)
from artifex.generative_models.modalities.timeseries.datasets import (
    generate_synthetic_timeseries,
)
from artifex.generative_models.models.autoregressive.pixel_cnn import PixelCNN
from artifex.generative_models.models.flow.made import create_made
from artifex.generative_models.models.flow.real_nvp import RealNVP
from artifex.generative_models.models.geometric.graph import GraphModel
from artifex.generative_models.models.geometric.mesh import MeshModel
from artifex.generative_models.models.geometric.point_cloud import PointCloudModel
from artifex.generative_models.models.geometric.voxel import VoxelModel
from artifex.generative_models.training.trainer import Trainer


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


def _is_int_constant(node: ast.expr | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    )


def _is_none_check(test: ast.expr, *, negated: bool) -> str | None:
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.left, ast.Name)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    ):
        expected_op = ast.IsNot if negated else ast.Is
        if isinstance(test.ops[0], expected_op):
            return test.left.id
    return None


def _find_fixed_seed_violations(tree: ast.AST, label: str) -> list[str]:
    """Scan an AST for fixed-seed RNG calls, integer seed/key defaults, and None fallbacks."""
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.attr
                if isinstance(fn, ast.Attribute) and fn.attr in ("key", "PRNGKey", "Rngs")
                else (
                    fn.id
                    if isinstance(fn, ast.Name) and fn.id in ("key", "PRNGKey", "Rngs")
                    else None
                )
            )
            if name is not None:
                is_const = (
                    (len(node.args) == 0 and len(node.keywords) == 0)
                    or (bool(node.args) and _is_int_constant(node.args[0]))
                    or any(_is_int_constant(kw.value) for kw in node.keywords)
                )
                if is_const:
                    offenders.append(f"{label}:{node.lineno} (call {name})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pos_args = node.args.posonlyargs + node.args.args
            pos_defaults = node.args.defaults
            for arg, default in zip(
                pos_args[len(pos_args) - len(pos_defaults) :], pos_defaults, strict=True
            ):
                if ("seed" in arg.arg or "key" in arg.arg) and _is_int_constant(default):
                    offenders.append(f"{label}:{node.lineno} (default {arg.arg})")
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                if ("seed" in arg.arg or "key" in arg.arg) and _is_int_constant(default):
                    offenders.append(f"{label}:{node.lineno} (kwdefault {arg.arg})")
        elif isinstance(node, ast.IfExp):
            # Catch `<int> if <name> is None else <name>` and `<name> if <name> is not None else <int>`
            name_is_none = _is_none_check(node.test, negated=False)
            if (
                name_is_none is not None
                and _is_int_constant(node.body)
                and isinstance(node.orelse, ast.Name)
                and node.orelse.id == name_is_none
                and ("seed" in name_is_none or "key" in name_is_none)
            ):
                offenders.append(f"{label}:{node.lineno} (fallback {name_is_none})")
            name_not_none = _is_none_check(node.test, negated=True)
            if (
                name_not_none is not None
                and _is_int_constant(node.orelse)
                and isinstance(node.body, ast.Name)
                and node.body.id == name_not_none
                and ("seed" in name_not_none or "key" in name_not_none)
            ):
                offenders.append(f"{label}:{node.lineno} (fallback {name_not_none})")
    return offenders


def test_flow_methods_transform_cleanly_without_rngs() -> None:
    """Deterministic flow methods preserve accuracy across eager, jit, vmap, grad, and view."""
    flow = _make_real_nvp()
    x = jax.random.normal(jax.random.key(7), (4, 4), dtype=jnp.float32)
    z, log_det = flow.forward(x)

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
    assert z.shape == x.shape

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


def test_benchmark_and_dataset_rngs_advance_on_repeated_calls(tmp_path: Path) -> None:
    """Datasets require call-time rngs and advance the caller's stream across calls."""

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
    x = jax.random.normal(jax.random.key(9), (2, 4), dtype=jnp.float32)

    @nnx.jit
    def jit_layer(mod: _SimpleBenchmark, arr: jax.Array) -> jax.Array:
        return mod.layer(arr)

    assert jnp.array_equal(bench.layer(x), jit_layer(bench, x))
    viewed = nnx.view(bench, deterministic=True, raise_if_not_found=False)
    assert jnp.array_equal(bench.layer(x), viewed.layer(x))
    bench_grad = nnx.grad(lambda mod, arr: jnp.sum(mod.layer(arr) ** 2), argnums=1)(bench, x)
    assert bench_grad.shape == x.shape
    assert bool(jnp.all(jnp.isfinite(bench_grad)))
    vmapped = nnx.vmap(lambda mod, arr: mod.layer(arr), in_axes=(None, 0))(bench, x)
    assert jnp.array_equal(bench.layer(x), vmapped)

    # FFHQDataset: omitted rngs raises TypeError; same fresh key matches; two calls on one Rngs differ.
    ffhq = FFHQDataset(image_size=16, num_samples=16, demo_mode=True, rngs=nnx.Rngs(1))
    with pytest.raises(TypeError):
        ffhq.get_few_shot_batch(num_samples=4)  # type: ignore[call-arg]
    batch_a = ffhq.get_few_shot_batch(num_samples=4, rngs=nnx.Rngs(11))
    batch_b = ffhq.get_few_shot_batch(num_samples=4, rngs=nnx.Rngs(11))
    assert jnp.array_equal(batch_a["indices"], batch_b["indices"])
    shared_ffhq_rngs = nnx.Rngs(sample=11)
    ffhq_1 = ffhq.get_few_shot_batch(num_samples=4, rngs=shared_ffhq_rngs)
    ffhq_2 = ffhq.get_few_shot_batch(num_samples=4, rngs=shared_ffhq_rngs)
    assert not jnp.array_equal(ffhq_1["indices"], ffhq_2["indices"])

    shapenet_cfg = DataConfig(
        name="sn",
        dataset_name="shapenet",
        metadata={"num_points": 16, "models_per_synset": 4, "demo_mode": True},
    )
    shapenet = ShapeNetDataset(str(tmp_path / "sn"), config=shapenet_cfg, rngs=nnx.Rngs(2))
    with pytest.raises(TypeError):
        shapenet.get_batch(2)  # type: ignore[call-arg]
    sn_a = shapenet.get_batch(2, rngs=nnx.Rngs(21))
    sn_b = shapenet.get_batch(2, rngs=nnx.Rngs(21))
    assert jnp.array_equal(sn_a["point_clouds"], sn_b["point_clouds"])
    shared_sn_rngs = nnx.Rngs(batch=21)
    sn_1 = shapenet.get_batch(2, rngs=shared_sn_rngs)
    sn_2 = shapenet.get_batch(2, rngs=shared_sn_rngs)
    assert not jnp.array_equal(sn_1["point_clouds"], sn_2["point_clouds"])

    protein_cfg = DataConfig(
        name="prot",
        dataset_name="synthetic_protein",
        metadata={"num_samples": 12, "num_residues": 6, "num_atoms": 4, "demo_mode": True},
    )
    protein = SyntheticProteinDataset(str(tmp_path / "prot"), config=protein_cfg, rngs=nnx.Rngs(3))
    with pytest.raises(TypeError):
        protein.get_batch(2)  # type: ignore[call-arg]
    pr_a = protein.get_batch(2, rngs=nnx.Rngs(31))
    pr_b = protein.get_batch(2, rngs=nnx.Rngs(31))
    assert jnp.array_equal(pr_a["coordinates"], pr_b["coordinates"])
    shared_pr_rngs = nnx.Rngs(batch=31)
    pr_1 = protein.get_batch(2, rngs=shared_pr_rngs)
    pr_2 = protein.get_batch(2, rngs=shared_pr_rngs)
    assert not jnp.array_equal(pr_1["coordinates"], pr_2["coordinates"])


def test_geometric_models_sample_from_sample_stream_without_advancing_params() -> None:
    """Geometric models draw generation noise from SAMPLE_STREAM, leaving params untouched."""
    pc_cfg = PointCloudConfig(
        name="pc",
        network=PointCloudNetworkConfig(
            name="pc_net",
            hidden_dims=(16,),
            activation="relu",
            embed_dim=16,
            num_heads=2,
            num_layers=1,
        ),
        num_points=8,
    )
    voxel_cfg = VoxelConfig(
        name="vox",
        network=VoxelNetworkConfig(
            name="vox_net",
            hidden_dims=(16,),
            activation="relu",
            base_channels=16,
            num_layers=1,
        ),
        voxel_size=8,
    )
    mesh_cfg = MeshConfig(
        name="mesh",
        network=MeshNetworkConfig(
            name="mesh_net",
            hidden_dims=(16,),
            activation="relu",
            embed_dim=16,
            num_heads=2,
            num_layers=1,
        ),
        subdivision_level=1,
    )
    graph_cfg = GraphConfig(
        name="graph",
        network=GraphNetworkConfig(
            name="graph_net",
            hidden_dims=(16,),
            activation="relu",
            node_features_dim=4,
            edge_features_dim=16,
            num_layers=1,
        ),
        max_nodes=4,
        max_edges=6,
    )

    models = [
        PointCloudModel(pc_cfg, rngs=nnx.Rngs(0)),
        VoxelModel(voxel_cfg, rngs=nnx.Rngs(0)),
        MeshModel(mesh_cfg, rngs=nnx.Rngs(0)),
        GraphModel(graph_cfg, rngs=nnx.Rngs(0)),
    ]

    for model in models:
        # Must succeed when only the sample stream is supplied (no params stream).
        sample_only = model.sample(2, rngs=nnx.Rngs(sample=5))
        assert sample_only is not None

        # Must leave params stream count unchanged and advance sample stream across two calls.
        split_rngs = nnx.Rngs(params=0, sample=7)
        first = model.sample(2, rngs=split_rngs)
        assert int(split_rngs.params.count.get_value()) == 0
        assert int(split_rngs.sample.count.get_value()) > 0
        second = model.sample(2, rngs=split_rngs)
        assert int(split_rngs.params.count.get_value()) == 0
        first_leaves = jax.tree.leaves(first)
        second_leaves = jax.tree.leaves(second)
        assert any(
            not jnp.array_equal(a, b) for a, b in zip(first_leaves, second_leaves, strict=True)
        )

    # The x=None generation branches on VoxelModel, MeshModel, and GraphModel also draw SAMPLE_STREAM.
    for none_model in models[1:]:
        none_rngs = nnx.Rngs(params=0, sample=9)
        none_out = none_model(None, rngs=none_rngs)
        assert none_out is not None
        assert int(none_rngs.params.count.get_value()) == 0
        assert int(none_rngs.sample.count.get_value()) > 0


def test_trainer_evaluate_does_not_advance_training_rng() -> None:
    """Calling Trainer.evaluate between epochs leaves self.rng and later training bitwise equal."""

    def stochastic_loss(
        model: nnx.Module,
        batch: dict[str, jax.Array],
        rng: jax.Array,
        step: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del step
        x = batch["x"]
        noise = 0.05 * jax.random.normal(rng, x.shape, dtype=x.dtype)
        pred = model(x + noise)  # type: ignore[operator]
        loss = jnp.mean((pred - x) ** 2)
        return loss, {"loss": loss}

    train_data = {"x": jax.random.normal(jax.random.key(10), (8, 4), dtype=jnp.float32)}
    val_data = {"x": jax.random.normal(jax.random.key(11), (4, 4), dtype=jnp.float32)}
    cfg = TrainingConfig(
        name="eval_rng_isolation",
        batch_size=4,
        num_epochs=1,
        optimizer=OptimizerConfig(name="opt", optimizer_type="adam", learning_rate=1e-2),
    )

    model_a = nnx.Linear(4, 4, rngs=nnx.Rngs(0))
    model_b = nnx.Linear(4, 4, rngs=nnx.Rngs(0))
    trainer_a = Trainer(model_a, cfg, rng=jax.random.key(42), loss_fn=stochastic_loss)
    trainer_b = Trainer(model_b, cfg, rng=jax.random.key(42), loss_fn=stochastic_loss)

    trainer_a.train(train_data, num_epochs=1, batch_size=4)
    trainer_a.evaluate(val_data, batch_size=2)
    trainer_a.train(train_data, num_epochs=1, batch_size=4)

    trainer_b.train(train_data, num_epochs=1, batch_size=4)
    trainer_b.train(train_data, num_epochs=1, batch_size=4)

    assert jnp.array_equal(trainer_a.rng, trainer_b.rng)
    for leaf_a, leaf_b in zip(
        jax.tree.leaves(nnx.state(model_a, nnx.Param)),
        jax.tree.leaves(nnx.state(model_b, nnx.Param)),
        strict=True,
    ):
        assert jnp.array_equal(leaf_a, leaf_b)


def test_trainer_evaluate_uses_distinct_keys_per_batch() -> None:
    """Trainer.evaluate folds each batch index so identical batches draw distinct RNG keys."""

    def stochastic_draw_loss(
        model: nnx.Module,
        batch: dict[str, jax.Array],
        rng: jax.Array,
        step: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del model, step
        x = batch["x"]
        draw = jnp.mean(jax.random.normal(rng, x.shape, dtype=x.dtype))
        return draw, {"draw": draw}

    cfg = TrainingConfig(
        name="eval_distinct_batch_keys",
        batch_size=2,
        num_epochs=1,
        optimizer=OptimizerConfig(name="opt", optimizer_type="adam", learning_rate=1e-2),
    )
    init_key = jax.random.key(99)
    trainer = Trainer(
        nnx.Linear(4, 4, rngs=nnx.Rngs(0)),
        cfg,
        rng=init_key,
        loss_fn=stochastic_draw_loss,
    )
    metrics = trainer.evaluate({"x": jnp.ones((6, 4), dtype=jnp.float32)}, batch_size=2)
    assert bool(jnp.array_equal(trainer.rng, init_key))

    eval_base = fold_in_name(init_key, "evaluate")
    per_batch_draws = jnp.stack(
        [
            jax.random.normal(jax.random.fold_in(eval_base, idx), (2, 4), dtype=jnp.float32)
            for idx in range(3)
        ]
    )
    with jax.enable_x64(True):

        def ref_mean(draws_64: jax.Array) -> jax.Array:
            return jnp.mean(draws_64)

        draws_64 = per_batch_draws.astype(jnp.float64)
        expected = ref_mean(draws_64)
        kappa = mixed_condition_number(ref_mean, draws_64)

    assert_forward_error(
        jnp.asarray(metrics["draw"], dtype=jnp.float32),
        expected,
        condition=kappa,
        what="Trainer.evaluate distinct per-batch folded keys mean",
    )
    repeated_single_batch = float(jnp.mean(per_batch_draws[0]))
    assert metrics["draw"] != repeated_single_batch


def test_no_fixed_seed_runtime_fallbacks_in_src_tree() -> None:
    """No production module in src/artifex/ hardcodes a runtime RNG seed or default."""
    # Positive controls for every shape the AST census claims to catch.
    positive_controls = [
        ("call_key", "import jax\nx = jax.random.key(0)\n"),
        ("call_empty_rngs", "from flax import nnx\nr = nnx.Rngs()\n"),
        ("default_seed", "def f(n: int, *, random_seed: int = 42) -> int:\n    return n\n"),
        (
            "none_fallback",
            "def f(random_seed: int | None = None) -> int:\n"
            "    return 42 if random_seed is None else random_seed\n",
        ),
    ]
    for label, snippet in positive_controls:
        hits = _find_fixed_seed_violations(ast.parse(snippet), label)
        assert hits, f"Positive control {label!r} was not caught by the fixed-seed census"

    offenders: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = str(path.relative_to(_SRC_ROOT))
        offenders.extend(_find_fixed_seed_violations(tree, rel))
    assert offenders == [], f"Found fixed-seed RNG or default fallbacks: {offenders}"


def test_runtime_apis_require_explicit_rng_and_respect_keys() -> None:
    """Runtime benchmark, modality, and training APIs require explicit RNGs and respect keys."""
    with pytest.raises(TypeError):
        create_gaussian_mixture(num_samples=8)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        create_image_dataset(num_samples=2, image_size=8)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PrecisionRecallBenchmark(k=3)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ProteinStructureBenchmark(num_samples=4, demo_mode=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ProteinBenchmarkSuite(num_samples=4, demo_mode=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        create_synthetic_protein_dataset(num_proteins=2)  # type: ignore[call-arg]
    if importlib.util.find_spec("datasets") is not None:
        celeba_hub = importlib.import_module("artifex.benchmarks.datasets.celeba_hub")

        with pytest.raises(TypeError):
            celeba_hub.load_celeba(num_samples=2)

    gm_a = create_gaussian_mixture(num_samples=8, random_seed=10)
    gm_b = create_gaussian_mixture(num_samples=8, random_seed=10)
    gm_c = create_gaussian_mixture(num_samples=8, random_seed=11)
    assert jnp.array_equal(gm_a.data, gm_b.data)
    assert not jnp.array_equal(gm_a.data, gm_c.data)

    mixin_cfg = ProteinMixinConfig(
        name="mixin",
        embedding_dim=8,
        use_one_hot=False,
        num_aa_types=20,
    )
    m_a = ProteinMixinExtension(mixin_cfg, rngs=nnx.Rngs(1))
    m_b = ProteinMixinExtension(mixin_cfg, rngs=nnx.Rngs(1))
    m_c = ProteinMixinExtension(mixin_cfg, rngs=nnx.Rngs(2))
    assert jnp.array_equal(m_a.aa_embedding[...], m_b.aa_embedding[...])
    assert not jnp.array_equal(m_a.aa_embedding[...], m_c.aa_embedding[...])

    tab_cfg = TabularModalityConfig(
        num_features=2,
        numerical_features=("a", "b"),
        categorical_features=(),
        ordinal_features=(),
        binary_features=(),
    )
    with pytest.raises(TypeError):
        generate_synthetic_tabular_data(tab_cfg, 8)  # type: ignore[call-arg]
    tab_a = generate_synthetic_tabular_data(tab_cfg, 8, key=jax.random.key(5))
    tab_b = generate_synthetic_tabular_data(tab_cfg, 8, key=jax.random.key(5))
    tab_c = generate_synthetic_tabular_data(tab_cfg, 8, key=jax.random.key(6))
    assert jnp.array_equal(tab_a["a"], tab_b["a"])
    assert not jnp.array_equal(tab_a["a"], tab_c["a"])

    with pytest.raises(TypeError):
        generate_synthetic_timeseries(4, sequence_length=8)  # type: ignore[call-arg]
    ts_a = generate_synthetic_timeseries(4, sequence_length=8, key=jax.random.key(5))
    ts_b = generate_synthetic_timeseries(4, sequence_length=8, key=jax.random.key(5))
    ts_c = generate_synthetic_timeseries(4, sequence_length=8, key=jax.random.key(6))
    assert jnp.array_equal(ts_a["timeseries"], ts_b["timeseries"])
    assert not jnp.array_equal(ts_a["timeseries"], ts_c["timeseries"])

    pcnn_cfg = PixelCNNConfig(
        name="pcnn",
        image_shape=(4, 4, 1),
        hidden_channels=8,
        num_layers=2,
        num_residual_blocks=1,
    )
    with pytest.raises(TypeError):
        PixelCNN(pcnn_cfg)  # type: ignore[call-arg]

    model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    train_cfg = TrainingConfig(
        name="t",
        batch_size=2,
        num_epochs=1,
        optimizer=OptimizerConfig(name="opt", optimizer_type="adam", learning_rate=1e-3),
    )
    with pytest.raises(TypeError):
        Trainer(model, train_cfg, loss_fn=lambda m, b, r, s: (jnp.array(0.0), {}))  # type: ignore[call-arg]


# Verified behavioural/structural `assert not hasattr(...)` contracts retained across `tests/`.
_ALLOWED_BEHAVIOURAL_HASATTR_ABSENCE: frozenset[tuple[str, str]] = frozenset(
    {
        # CliffordLinear(use_bias=False) allocates no bias parameter.
        ("tests/artifex/generative_models/core/layers/test_clifford.py", "bias"),
        # ResNet blocks omit skip_projection when channels match and stride == 1.
        ("tests/artifex/generative_models/core/layers/test_resnet.py", "skip_projection"),
        # TransformerEncoder(pos_encoding_type="none") omits pos_encoding (paired with else branch).
        ("tests/artifex/generative_models/core/layers/test_transformers.py", "pos_encoding"),
        # ModelFactory without modality does not apply MockModality.adapt (paired with adapted=True).
        ("tests/artifex/generative_models/factory/test_core.py", "adapted"),
        # BaseCallback and CallbackList declare __slots__ and must not allocate __dict__.
        ("tests/artifex/generative_models/training/test_callbacks_base.py", "__dict__"),
        # Frozen dataclass tuple fields expose no list.append mutator.
        ("tests/unit/core/configuration/test_base_dataclass.py", "append"),
        ("tests/unit/core/configuration/test_base_network.py", "append"),
    }
)


def _find_disallowed_hasattr_absence(source: str, rel_path: str) -> list[tuple[int, str]]:
    """Return ``(lineno, attr_name)`` for every ``assert not hasattr(...)`` outside the allowlist."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        for sub in ast.walk(node.test):
            if (
                isinstance(sub, ast.UnaryOp)
                and isinstance(sub.op, ast.Not)
                and isinstance(sub.operand, ast.Call)
                and isinstance(sub.operand.func, ast.Name)
                and sub.operand.func.id == "hasattr"
                and len(sub.operand.args) >= 2
            ):
                attr_arg = sub.operand.args[1]
                attr_name = (
                    attr_arg.value
                    if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)
                    else "<dynamic>"
                )
                if (rel_path, attr_name) not in _ALLOWED_BEHAVIOURAL_HASATTR_ABSENCE:
                    hits.append((node.lineno, attr_name))
    return hits


def test_no_removed_attribute_absence_assertions() -> None:
    """No test asserts ``not hasattr(...)`` for removed symbols outside verified behavioural checks."""
    # Positive controls: both literal and dynamic removed-symbol absence checks are caught.
    literal_hits = _find_disallowed_hasattr_absence(
        'def f(obj):\n    assert not hasattr(obj, "rngs")\n', "synthetic.py"
    )
    assert literal_hits == [(2, "rngs")]
    dynamic_hits = _find_disallowed_hasattr_absence(
        "def f(mod, name):\n    assert not hasattr(mod, name)\n", "synthetic.py"
    )
    assert dynamic_hits == [(2, "<dynamic>")]

    repo_root = Path(__file__).resolve().parents[3]
    offenders: list[str] = []
    for path in sorted((repo_root / "tests").rglob("*.py")):
        rel_path = path.relative_to(repo_root).as_posix()
        for lineno, attr_name in _find_disallowed_hasattr_absence(
            path.read_text(encoding="utf-8"), rel_path
        ):
            offenders.append(f"{rel_path}:{lineno}: assert not hasattr(..., {attr_name!r})")
    assert offenders == []
