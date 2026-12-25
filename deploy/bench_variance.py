"""Benchmark normalization variance modes and one-pass alternatives on GPU (#149).

Compares four variance estimators inside Flax NNX normalization layers across the
three workloads tracked in issue #149, plus accuracy checks (including sequential
Welford) against float64 two-pass variance with derived ``mixed_condition_number``:

1. ``two_pass`` (Flax ``use_fast_variance=False``): ``E[(x - E[x])^2]``
2. ``one_pass_naive`` (Flax ``use_fast_variance=True``): ``max(0, E[x^2] - E[x]^2)``
3. ``one_pass_shifted`` (Chan, Golub and LeVeque 1983, eq. 1.7): anchor ``K = stop_gradient(x_0)``
4. ``one_pass_chan_reduce`` (Chan, Golub and LeVeque 1979/1983): single ``jax.lax.reduce`` over
   the associative ``(count, mean, M2)`` monoid with exact analytical VJP.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
from collections.abc import Callable, Iterator
from typing import Any

import flax.nnx.nn.normalization as flax_norm
import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
import optax
from calibrax.profiling import compare_calls
from flax import nnx
from substrax.testing.accuracy import mixed_condition_number, unit_roundoff

from artifex.generative_models.core.configuration.backbone_config import UNetBackboneConfig
from artifex.generative_models.core.layers.resnet import BottleneckBlock
from artifex.generative_models.models.backbones.dit import DiffusionTransformer
from artifex.generative_models.models.backbones.unet import UNet


def _canonicalize_axes(ndim: int, axes: int | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(axes, int):
        axes = (axes,)
    return tuple(a % ndim for a in axes)


def _stats_shifted_one_pass(x: jax.Array, axes: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """Chan, Golub and LeVeque (1983, eq. 1.7) shifted-data single-pass variance."""
    idx = tuple(0 if i in axes else slice(None) for i in range(x.ndim))
    anchor = lax.stop_gradient(x[idx])
    shifted = x - jnp.expand_dims(anchor, axes)
    mu_s = jnp.mean(shifted, axis=axes)
    mu2_s = jnp.mean(shifted * shifted, axis=axes)
    mu = anchor + mu_s
    var = jnp.maximum(jnp.asarray(0.0, dtype=x.dtype), mu2_s - mu_s * mu_s)
    return mu, var


def _chan_combine(
    stat_a: tuple[jax.Array, jax.Array, jax.Array],
    stat_b: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Associative Chan (1979/1983) parallel pairwise variance combiner."""
    count_a, mean_a, m2_a = stat_a
    count_b, mean_b, m2_b = stat_b
    new_count = count_a + count_b
    safe_count = jnp.where(new_count > 0.0, new_count, 1.0)
    delta = mean_b - mean_a
    new_mean = mean_a + delta * (count_b / safe_count)
    new_m2 = m2_a + m2_b + (delta * delta) * (count_a * count_b / safe_count)
    is_a_empty = count_a == 0.0
    is_b_empty = count_b == 0.0
    out_mean = jnp.where(is_a_empty, mean_b, jnp.where(is_b_empty, mean_a, new_mean))
    out_m2 = jnp.where(is_a_empty, m2_b, jnp.where(is_b_empty, m2_a, new_m2))
    return (new_count, out_mean, out_m2)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _stats_chan_reduce(x: jax.Array, axes: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """Single-pass Chan parallel variance via ``jax.lax.reduce`` with exact analytical VJP."""
    init = (
        jnp.asarray(0.0, dtype=x.dtype),
        jnp.asarray(0.0, dtype=x.dtype),
        jnp.asarray(0.0, dtype=x.dtype),
    )
    count, mean, m2 = lax.reduce(
        (jnp.ones_like(x), x, jnp.zeros_like(x)), init, _chan_combine, axes
    )
    var = jnp.maximum(jnp.asarray(0.0, dtype=x.dtype), m2 / jnp.maximum(count, 1.0))
    return mean, var


def _stats_chan_reduce_fwd(
    x: jax.Array,
    axes: tuple[int, ...],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    mean, var = _stats_chan_reduce(x, axes)
    return (mean, var), (x, mean)


def _stats_chan_reduce_bwd(
    axes: tuple[int, ...],
    res: tuple[jax.Array, jax.Array],
    g: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array]:
    x, mean = res
    g_mean, g_var = g
    n = 1
    for axis in axes:
        n *= x.shape[axis]
    inv_n = jnp.asarray(1.0 / n, dtype=x.dtype)
    gx = inv_n * jnp.expand_dims(g_mean, axes) + (2.0 * inv_n) * jnp.expand_dims(g_var, axes) * (
        x - jnp.expand_dims(mean, axes)
    )
    return (gx,)


_stats_chan_reduce.defvjp(_stats_chan_reduce_fwd, _stats_chan_reduce_bwd)


def _stats_welford_scan(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Sequential Welford (1962) update along a 1D vector via ``jax.lax.scan``."""

    def step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        val: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        count, mean, m2 = carry
        new_count = count + 1.0
        delta = val - mean
        new_mean = mean + delta / new_count
        delta2 = val - new_mean
        return (new_count, new_mean, m2 + delta * delta2), None

    init = (
        jnp.asarray(0.0, dtype=x.dtype),
        jnp.asarray(0.0, dtype=x.dtype),
        jnp.asarray(0.0, dtype=x.dtype),
    )
    (count, mean, m2), _ = lax.scan(step, init, x)
    return mean, jnp.maximum(jnp.asarray(0.0, dtype=x.dtype), m2 / count)


@contextlib.contextmanager
def _patch_flax_stats(mode: str) -> Iterator[None]:
    """Temporarily replace Flax's ``_compute_stats`` with the requested benchmark arm."""
    orig = flax_norm._compute_stats

    def _compute_stats_custom(
        x: jax.Array,
        axes: Any,
        dtype: Any,
        axis_name: Any = None,
        axis_index_groups: Any = None,
        use_mean: bool = True,
        use_fast_variance: bool = True,
        mask: Any = None,
    ) -> tuple[jax.Array, jax.Array]:
        del use_fast_variance
        if mode == "two_pass":
            return orig(x, axes, dtype, axis_name, axis_index_groups, use_mean, False, mask)
        if mode == "one_pass_naive":
            return orig(x, axes, dtype, axis_name, axis_index_groups, use_mean, True, mask)
        if not use_mean or mask is not None or axis_name is not None:
            return orig(x, axes, dtype, axis_name, axis_index_groups, use_mean, False, mask)
        work_dtype = jnp.promote_types(jnp.result_type(x) if dtype is None else dtype, jnp.float32)
        x_cast = jnp.asarray(x, work_dtype)
        canon_axes = _canonicalize_axes(x_cast.ndim, axes)
        if mode == "one_pass_shifted":
            return _stats_shifted_one_pass(x_cast, canon_axes)
        if mode == "one_pass_chan_reduce":
            return _stats_chan_reduce(x_cast, canon_axes)
        raise ValueError(f"Unknown variance mode: {mode}")

    flax_norm._compute_stats = _compute_stats_custom
    try:
        yield
    finally:
        flax_norm._compute_stats = orig


class ResNet50Backbone(nnx.Module):
    """Standard ResNet-50 (3, 4, 6, 3 ``BottleneckBlock`` with BatchNorm; 53 BatchNorm layers)."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        """Initialize the ResNet-50 stem, 16 bottleneck blocks, and classifier head."""
        self.stem_conv = nnx.Conv(
            3, 64, kernel_size=(7, 7), strides=(2, 2), padding="SAME", use_bias=False, rngs=rngs
        )
        self.stem_bn = nnx.BatchNorm(64, rngs=rngs, use_fast_variance=False)
        stage_specs = [(64, 256, 3, 1), (256, 512, 4, 2), (512, 1024, 6, 2), (1024, 2048, 3, 2)]
        blocks: list[BottleneckBlock] = []
        for in_ch, out_ch, n_blocks, first_stride in stage_specs:
            for idx in range(n_blocks):
                blocks.append(
                    BottleneckBlock(
                        in_features=in_ch if idx == 0 else out_ch,
                        out_features=out_ch,
                        stride=first_stride if idx == 0 else 1,
                        norm_type="batch",
                        use_bias=False,
                        rngs=rngs,
                    )
                )
        self.blocks = nnx.List(blocks)
        self.head = nnx.Linear(2048, 1000, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass returning 1000-class logits."""
        h = nnx.relu(self.stem_bn(self.stem_conv(x)))
        h = nnx.max_pool(h, window_shape=(3, 3), strides=(2, 2), padding="SAME")
        for block in self.blocks:
            h = block(h)
        return self.head(jnp.mean(h, axis=(1, 2)))


def _count_norms(module: nnx.Module) -> dict[str, int]:
    counts = {"LayerNorm": 0, "GroupNorm": 0, "BatchNorm": 0}
    for _, node in nnx.iter_modules(module):
        name = type(node).__name__
        if name in counts:
            counts[name] += 1
    return counts


def run_accuracy_survey() -> None:
    """Compare forward and gradient accuracy of all five variance estimators against float64."""
    print("=== ACCURACY SURVEY ===")
    cases: dict[str, jax.Array] = {
        "shifted_1e4_f32": jnp.float32(1e4) + jnp.linspace(-1.0, 1.0, 1024, dtype=jnp.float32),
        "outlier_x0_1e4_f32": jnp.concatenate(
            [jnp.array([1e4], dtype=jnp.float32), jnp.linspace(-1.0, 1.0, 1023, dtype=jnp.float32)]
        ),
        "standard_normal_f32": jax.random.normal(jax.random.key(0), (1024,), dtype=jnp.float32),
    }
    u32 = unit_roundoff(jnp.float32)

    for case_name, x in cases.items():
        x64 = np.asarray(x, dtype=np.float64)
        ref_var = float(np.var(x64))
        with jax.enable_x64(True):
            kappa = float(
                mixed_condition_number(
                    lambda v: jnp.mean((v - jnp.mean(v)) ** 2),
                    jnp.asarray(x64, dtype=jnp.float64),
                )
            )
            g_ref = np.asarray(
                jax.grad(lambda v: jnp.mean((v - jnp.mean(v)) ** 2))(
                    jnp.asarray(x64, dtype=jnp.float64)
                )
            )
        print(f"\nCase: {case_name} | ref_var={ref_var:.9g} | mixed_kappa={kappa:.3e}")
        estimators: tuple[tuple[str, Callable[[jax.Array], tuple[jax.Array, jax.Array]]], ...] = (
            (
                "two_pass",
                lambda arr: flax_norm._compute_stats(
                    arr, (0,), jnp.float32, use_fast_variance=False
                ),
            ),
            (
                "one_pass_naive",
                lambda arr: flax_norm._compute_stats(
                    arr, (0,), jnp.float32, use_fast_variance=True
                ),
            ),
            ("one_pass_shifted", lambda arr: _stats_shifted_one_pass(arr, (0,))),
            ("one_pass_chan_reduce", lambda arr: _stats_chan_reduce(arr, (0,))),
            ("welford_scan", _stats_welford_scan),
        )
        for name, fn in estimators:
            _, var = jax.jit(fn)(x)
            var_f = float(var)
            rel_err = abs(var_f - ref_var) / abs(ref_var)
            ratio = rel_err / (kappa * u32)
            g_cand = np.asarray(jax.jit(jax.grad(lambda v, f=fn: f(v)[1]))(x), dtype=np.float64)
            g_rel = float(np.max(np.abs(g_cand - g_ref)) / max(float(np.max(np.abs(g_ref))), 1e-30))
            print(
                f"  {name:22s}: var={var_f:14.7g} | rel_err={rel_err:.3e} | "
                f"ratio={ratio:8.2f} | grad_rel_err={g_rel:.3e}"
            )


def _build_workload(
    name: str, batch_size: int
) -> tuple[Callable[[], nnx.Module], Callable[[nnx.Module, Any], jax.Array], Any]:
    if name == "DiT-B/2":

        def build() -> nnx.Module:
            return DiffusionTransformer(
                img_size=32,
                patch_size=2,
                in_channels=4,
                hidden_size=768,
                depth=12,
                num_heads=12,
                mlp_ratio=4.0,
                num_classes=1000,
                dropout_rate=0.0,
                rngs=nnx.Rngs(0),
            )

        batch = (
            jax.random.normal(jax.random.key(1), (batch_size, 32, 32, 4), dtype=jnp.float32),
            jax.random.randint(jax.random.key(2), (batch_size,), 0, 1000),
            jax.random.randint(jax.random.key(3), (batch_size,), 0, 1000),
        )

        def loss_fn(model: nnx.Module, b: Any) -> jax.Array:
            out = model(b[0], b[1], b[2])
            return jnp.mean(out * out)

        return build, loss_fn, batch

    if name == "UNet":
        cfg = UNetBackboneConfig(
            name="unet_survey",
            in_channels=3,
            out_channels=3,
            hidden_dims=(128, 256, 256, 512),
            activation="silu",
            num_res_blocks=2,
            attention_resolutions=(16,),
            time_embedding_dim=128,
            channel_mult=(1, 2, 2, 4),
        )

        def build() -> nnx.Module:
            return UNet(cfg, rngs=nnx.Rngs(0))

        batch = (
            jax.random.normal(jax.random.key(1), (batch_size, 64, 64, 3), dtype=jnp.float32),
            jax.random.randint(jax.random.key(2), (batch_size,), 0, 1000),
        )

        def loss_fn(model: nnx.Module, b: Any) -> jax.Array:
            out = model(b[0], b[1])
            return jnp.mean(out * out)

        return build, loss_fn, batch

    if name == "ResNet-50":

        def build() -> nnx.Module:
            return ResNet50Backbone(rngs=nnx.Rngs(0))

        batch = (
            jax.random.normal(jax.random.key(1), (batch_size, 224, 224, 3), dtype=jnp.float32),
        )

        def loss_fn(model: nnx.Module, b: Any) -> jax.Array:
            out = model(b[0])
            return jnp.mean(out * out)

        return build, loss_fn, batch

    raise ValueError(f"Unknown workload: {name}")


def _make_step_closure(compiled: Any, state_box: list[Any], batch: Any) -> Callable[[], jax.Array]:
    """Wrap a state-donating compiled step into a zero-argument callable returning scalar loss."""

    def run() -> jax.Array:
        state_box[0], loss = compiled(state_box[0], batch)
        return loss

    return run


def benchmark_workload(
    name: str,
    batch_size: int,
    modes: tuple[str, ...],
    *,
    warmup_steps: int = 2,
    n_rounds: int = 8,
    steps_per_round: int = 5,
) -> None:
    """Compare variance arms with counterbalanced ABBA pairing via ``compare_calls``."""
    print(f"\n=== WORKLOAD: {name} (batch={batch_size}, float32, {jax.devices()[0]}) ===")
    build_fn, loss_fn, batch = _build_workload(name, batch_size)
    sample_model = build_fn()
    print(f"Norm layers: {_count_norms(sample_model)}")
    del sample_model
    gc.collect()

    compiled_arms: dict[str, Any] = {}
    temp_gibs: dict[str, float] = {}
    hlo_texts: dict[str, str] = {}

    for mode in modes:
        with _patch_flax_stats(mode):
            model = build_fn()
            optimizer = nnx.Optimizer(model, optax.adamw(1e-4), wrt=nnx.Param)
            graphdef, state = nnx.split((model, optimizer))

            def pure_step(st: Any, b: Any, gd: Any = graphdef) -> tuple[Any, jax.Array]:
                m, opt = nnx.merge(gd, st)
                loss, grads = nnx.value_and_grad(loss_fn)(m, b)
                opt.update(m, grads)
                return nnx.state((m, opt)), loss

            compiled = jax.jit(pure_step, donate_argnums=(0,)).lower(state, batch).compile()
            compiled_arms[mode] = compiled
            temp_gibs[mode] = compiled.memory_analysis().temp_size_in_bytes / (1024**3)
            hlo_texts[mode] = compiled.as_text()
            del state, graphdef, optimizer, model
    gc.collect()

    base_mode = "two_pass"
    base_hlo = hlo_texts[base_mode]
    print(f"  {base_mode:22s}: compiled_temp={temp_gibs[base_mode]:.2f} GiB (paired baseline)")

    for mode in modes:
        if mode == base_mode:
            continue
        pair_model = build_fn()
        pair_opt = nnx.Optimizer(pair_model, optax.adamw(1e-4), wrt=nnx.Param)
        _, pair_state = nnx.split((pair_model, pair_opt))
        del pair_opt, pair_model
        gc.collect()

        state_box = [pair_state]
        del pair_state
        base_fn = _make_step_closure(compiled_arms[base_mode], state_box, batch)
        cand_fn = _make_step_closure(compiled_arms[mode], state_box, batch)
        comparison = compare_calls(
            base_fn,
            cand_fn,
            rounds=n_rounds,
            calls_per_arm=steps_per_round,
            warmup=warmup_steps,
        )
        base_ms = comparison.baseline_median_sec * 1000.0
        cand_ms = comparison.candidate_median_sec * 1000.0
        diff_ms = comparison.median_difference_sec * 1000.0
        print(
            f"  {mode:22s} vs {base_mode}: "
            f"base={base_ms:7.2f} ms | cand={cand_ms:7.2f} ms | "
            f"diff={diff_ms:+7.2f} ms | speedup={comparison.speedup_ratio:.4f}x | "
            f"p={comparison.p_value:.4f} | compiled_temp={temp_gibs[mode]:.2f} GiB | "
            f"hlo_differs={hlo_texts[mode] != base_hlo}"
        )
        del base_fn, cand_fn, state_box
        gc.collect()
    del compiled_arms, batch
    gc.collect()


def main() -> None:
    """Run accuracy and GPU workload benchmarks for normalization variance modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads",
        nargs="+",
        default=["DiT-B/2", "UNet", "ResNet-50"],
        choices=["DiT-B/2", "UNet", "ResNet-50"],
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--steps-per-round", type=int, default=5)
    parser.add_argument("--accuracy-only", action="store_true")
    args = parser.parse_args()

    print(f"JAX {jax.__version__}, devices={jax.devices()}")
    run_accuracy_survey()
    if args.accuracy_only:
        return

    default_batches = {"DiT-B/2": 64, "UNet": 64, "ResNet-50": 128}
    modes = ("two_pass", "one_pass_naive", "one_pass_shifted", "one_pass_chan_reduce")
    for workload_name in args.workloads:
        benchmark_workload(
            workload_name,
            default_batches[workload_name],
            modes,
            n_rounds=args.rounds,
            steps_per_round=args.steps_per_round,
        )


if __name__ == "__main__":
    main()
