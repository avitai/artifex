"""Tests for the flash attention layer.

These tests assert that ``FlashMultiHeadAttention`` is *numerically correct*, not
merely that it runs. The previous suite exercised every public argument without
ever comparing against a reference, which is why a dead Triton kernel, an
unimplemented ``broadcast_dropout``, an ignored ``sow_weights``, dropout applied
to the wrong tensor, and a decode cache that could not be traced all passed.

The reference is ``nnx.MultiHeadAttention``: the module advertises itself as a
drop-in replacement for it, so parity with it is the contract.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.layers.attention_backend import (
    AttentionBackend,
    is_cudnn_eligible,
    select_attention_backend,
    xla_score_matrix_bytes,
)
from artifex.generative_models.core.layers.flash_attention import (
    _dispatch_cudnn_attention,
    chunked_dot_product_attention,
    ChunkedAttentionConfig,
    flash_dot_product_attention,
    FlashMultiHeadAttention,
)


NUM_HEADS = 4
IN_FEATURES = 32
HEAD_DIM = IN_FEATURES // NUM_HEADS
BATCH = 2
SEQ_LEN = 8


def make_inputs(
    batch: int = BATCH,
    seq_len: int = SEQ_LEN,
    features: int = IN_FEATURES,
    dtype: jnp.dtype = jnp.float32,
    seed: int = 0,
) -> jax.Array:
    """Build a deterministic input batch."""
    return jax.random.normal(jax.random.key(seed), (batch, seq_len, features), dtype=dtype)


def make_pair(**kwargs) -> tuple[FlashMultiHeadAttention, nnx.MultiHeadAttention]:
    """Build a flash module and an nnx module with identical parameters.

    Both are seeded identically and create their sublayers in the same order, so
    their parameters are equal element-wise.
    """
    common = {
        "num_heads": NUM_HEADS,
        "in_features": IN_FEATURES,
        "decode": False,
        **kwargs,
    }
    flash = FlashMultiHeadAttention(**common, rngs=nnx.Rngs(0))
    reference = nnx.MultiHeadAttention(**common, rngs=nnx.Rngs(0))
    return flash, reference


def _attention_reference(
    query: np.ndarray, key: np.ndarray, value: np.ndarray, *, is_causal: bool
) -> np.ndarray:
    """Scaled dot-product attention in NumPy float64, the ground truth."""
    logits = np.einsum("bqhd,bkhd->bhqk", query, key) / np.sqrt(query.shape[-1])
    if is_causal:
        allowed = np.tril(np.ones(logits.shape[-2:], dtype=bool))
        logits = np.where(allowed, logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("bhqk,bkhd->bqhd", weights, value)


def _float64_attention_bound(query: np.ndarray, key: np.ndarray, value: np.ndarray) -> float:
    """Largest difference two float64 evaluations of attention can show, from error analysis.

    Each logit is a dot product of length ``d``, so its rounding error is at most
    ``gamma_d * S`` with ``S = max_qk sum_t |q_t k_t| / sqrt(d)`` (Higham, *Accuracy and
    Stability of Numerical Algorithms*, 2nd ed., eq. 3.5; ``gamma_n ~ n * eps``). A logit
    error ``delta`` perturbs each softmax weight by at most ``2 * delta`` relative, and the
    exponentials, the sum over ``k`` keys and the division add ``gamma_(k+3)``. The output
    contracts the weights with values bounded by ``V = max |v|``, adding ``gamma_k``. Both
    implementations make these errors, so the bound is doubled.
    """
    depth, keys = query.shape[-1], key.shape[-3]
    eps = np.finfo(np.float64).eps
    logit_magnitude = np.einsum("bqhd,bkhd->bhqk", np.abs(query), np.abs(key)).max()
    logit_error = depth * eps * logit_magnitude / np.sqrt(depth)
    per_side = np.abs(value).max() * (2 * logit_error + (2 * keys + 3) * eps)
    return float(2 * per_side)


class TestFloat64:
    """Float64 attention keeps float64 precision.

    ``jax.nn.dot_product_attention`` computes its softmax in float32 whatever the input dtype
    (``jax/_src/nn/functions.py`` at jax 0.11.1), and flax's ``dot_product_attention`` delegates
    to it whenever dropout is off and no weights are sown. The rule every float64-preserving
    implementation follows is a softmax in ``promote_types(dtype, float32)``: AlphaFold 3's
    ``jax/attention/xla_attention.py:52-56`` and equinox's ``nn/_attention.py:38-40``.
    """

    @pytest.mark.parametrize("is_causal", [False, True])
    def test_float64_matches_a_float64_reference(self, is_causal: bool) -> None:
        """Float64 output agrees with NumPy float64 within the derived rounding bound."""
        shape = (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM)
        keys = jax.random.split(jax.random.key(0), 3)
        with jax.enable_x64(True):
            query, key, value = (jax.random.normal(k, shape, dtype=jnp.float64) for k in keys)
            output = flash_dot_product_attention(query, key, value, is_causal=is_causal)
            assert output.dtype == jnp.float64
            arrays = [np.asarray(a) for a in (query, key, value)]
            expected = _attention_reference(*arrays, is_causal=is_causal)
            error = float(np.max(np.abs(np.asarray(output) - expected)))
        assert error <= _float64_attention_bound(*arrays), error

    def test_float64_grouped_query_attention_matches_repeated_heads(self) -> None:
        """Grouped-query float64 attention equals plain attention over repeated heads."""
        keys = jax.random.split(jax.random.key(2), 3)
        with jax.enable_x64(True):
            query = jax.random.normal(keys[0], (BATCH, SEQ_LEN, 4, HEAD_DIM), dtype=jnp.float64)
            key, value = (
                jax.random.normal(k, (BATCH, SEQ_LEN, 2, HEAD_DIM), dtype=jnp.float64)
                for k in keys[1:]
            )
            output = flash_dot_product_attention(query, key, value)
            arrays = [
                np.asarray(query),
                *(np.repeat(np.asarray(a), 2, axis=2) for a in (key, value)),
            ]
            expected = _attention_reference(*arrays, is_causal=False)
            error = float(np.max(np.abs(np.asarray(output) - expected)))
        assert error <= _float64_attention_bound(*arrays), error

    def test_float64_path_under_jit_vmap_and_grad(self) -> None:
        """The float64 path traces: jit and vmap agree with eager, and grad is finite."""
        shape = (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM)
        keys = jax.random.split(jax.random.key(3), 3)
        with jax.enable_x64(True):
            query, key, value = (jax.random.normal(k, shape, dtype=jnp.float64) for k in keys)
            eager = flash_dot_product_attention(query, key, value, is_causal=True)
            jitted = jax.jit(flash_dot_product_attention, static_argnames="is_causal")(
                query, key, value, is_causal=True
            )
            mapped = jax.vmap(lambda q, k, v: flash_dot_product_attention(q, k, v, is_causal=True))(
                query, key, value
            )
            gradient = jax.grad(
                lambda q: jnp.sum(jnp.sin(flash_dot_product_attention(q, key, value)))
            )(query)
            arrays = [np.asarray(a) for a in (query, key, value)]
            bound = _float64_attention_bound(*arrays)
            assert float(jnp.max(jnp.abs(jitted - eager))) <= bound
            assert float(jnp.max(jnp.abs(mapped - eager))) <= bound
            assert gradient.dtype == jnp.float64
            assert bool(jnp.all(jnp.isfinite(gradient)))

    def test_routing_leaves_the_float32_program_unchanged(self) -> None:
        """An nnx attention module given this function traces to flax's default program.

        This is the speed guarantee for the modules that pass it as ``attention_fn``: in
        float32 the jaxpr is identical, so the compiled work is too.
        """
        inputs = jnp.ones((BATCH, SEQ_LEN, IN_FEATURES))

        def program(**kwargs: object) -> str:
            module = nnx.MultiHeadAttention(
                num_heads=NUM_HEADS,
                in_features=IN_FEATURES,
                decode=False,
                rngs=nnx.Rngs(0),
                **kwargs,
            )
            graphdef, state = nnx.split(module)
            return str(jax.make_jaxpr(lambda s, x: nnx.merge(graphdef, s)(x))(state, inputs))

        assert program(attention_fn=flash_dot_product_attention) == program()

    def test_float32_still_takes_flax_default_path(self) -> None:
        """Below float64 the output is bit-identical to flax's own attention function."""
        shape = (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM)
        query, key, value = (
            jax.random.normal(k, shape) for k in jax.random.split(jax.random.key(1), 3)
        )
        expected = nnx.dot_product_attention(query, key, value)
        output = flash_dot_product_attention(query, key, value)
        assert bool(jnp.array_equal(output, expected))


HIGHEST_PRECISION = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)


def _dot_general_equations(
    fn: Callable[..., jax.Array], *args: jax.Array
) -> list[jax.extend.core.JaxprEqn]:
    """Collect every ``dot_general`` equation in ``fn``'s jaxpr, nested ones too."""
    found: list[jax.extend.core.JaxprEqn] = []

    def walk(jaxpr: jax.extend.core.Jaxpr) -> None:
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "dot_general":
                found.append(eqn)
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    walk(param.jaxpr)
                elif hasattr(param, "eqns"):
                    walk(param)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return found


def _dot_general_precisions(fn: Callable[..., jax.Array], *args: jax.Array) -> list[object]:
    """The ``precision`` of every ``dot_general`` in ``fn``'s jaxpr."""
    return [eqn.params["precision"] for eqn in _dot_general_equations(fn, *args)]


class TestExplicitPrecision:
    """An explicit ``precision`` reaches every matmul, whichever path the call takes.

    ``jax.nn.dot_product_attention`` has no ``precision`` argument, and flax's
    ``dot_product_attention`` calls it whenever dropout is off and no weights are sown
    (``flax/nnx/nn/attention.py`` at flax 0.12.12), so there the requested precision is lost
    and float32 matmuls run at the default, which is TF32 on GPUs from Ampere on. The jaxpr
    records each ``dot_general``'s precision, so the contract is checked on any device.
    """

    @pytest.mark.parametrize(
        ("query_shape", "kv_shape", "dtype", "options"),
        [
            pytest.param((2, 7, 4, 8), (2, 7, 4, 8), jnp.float32, {}, id="float32"),
            pytest.param((2, 7, 4, 8), (2, 7, 4, 8), jnp.float32, {"is_causal": True}, id="causal"),
            pytest.param(
                (2, 7, 4, 8), (2, 7, 2, 8), jnp.float32, {"is_causal": True}, id="grouped-query"
            ),
            pytest.param((2, 3, 7, 4, 8), (2, 3, 7, 4, 8), jnp.float32, {}, id="two-batch-axes"),
            pytest.param((2, 7, 4, 8), (2, 7, 4, 8), jnp.bfloat16, {}, id="bfloat16"),
            pytest.param(
                (2, 7, 4, 8),
                (2, 7, 4, 8),
                jnp.float32,
                {"query_chunk_size": 3, "key_chunk_size": 3},
                id="chunked",
            ),
        ],
    )
    def test_every_matmul_carries_the_requested_precision(
        self,
        query_shape: tuple[int, ...],
        kv_shape: tuple[int, ...],
        dtype: jnp.dtype,
        options: dict[str, object],
    ) -> None:
        """Each ``dot_general`` of the forward program carries ``Precision.HIGHEST``."""
        query = jnp.ones(query_shape, dtype=dtype)
        key_value = jnp.ones(kv_shape, dtype=dtype)
        precisions = _dot_general_precisions(
            lambda q, k, v: flash_dot_product_attention(
                q, k, v, deterministic=True, precision=jax.lax.Precision.HIGHEST, **options
            ),
            query,
            key_value,
            key_value,
        )
        assert precisions, "the jaxpr walk found no dot_general"
        assert all(p == HIGHEST_PRECISION for p in precisions), precisions

    def test_precision_survives_jit_vmap_and_grad(self) -> None:
        """The transposed matmuls of reverse mode carry the precision too, under jit and vmap."""
        stacked = jax.random.normal(jax.random.key(0), (3, 2, 7, 4, 8))

        def loss(query: jax.Array) -> jax.Array:
            output = flash_dot_product_attention(
                query, query, query, deterministic=True, precision=jax.lax.Precision.HIGHEST
            )
            return jnp.sum(jnp.sin(output))

        precisions = _dot_general_precisions(jax.jit(jax.vmap(jax.grad(loss))), stacked)
        # Two forward matmuls, and at least one transposed matmul for each of them.
        assert len(precisions) >= 4, precisions
        assert all(p == HIGHEST_PRECISION for p in precisions), precisions

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "flax's dot_product_attention drops precision on its jax.nn.dot_product_attention "
            "fast path (flax/nnx/nn/attention.py, flax 0.12.12)"
        ),
    )
    def test_flax_fast_path_honours_precision(self) -> None:
        """Canary: once this passes, flax keeps ``precision`` and the routing for it can go.

        ``_uses_flax_weights_path`` sends every explicit precision to flax's weights path only
        because flax's own fast path drops it.
        """
        query = jnp.ones((2, 7, 4, 8))
        precisions = _dot_general_precisions(
            lambda q: nnx.dot_product_attention(q, q, q, precision=jax.lax.Precision.HIGHEST),
            query,
        )
        assert precisions, "the jaxpr walk found no dot_general"
        assert all(p == HIGHEST_PRECISION for p in precisions), precisions


class TestDropoutArgumentChecks:
    """Invalid dropout arguments are refused before a backend is chosen.

    flax checks them at the top of ``dot_product_attention_weights``, ahead of any kernel
    (flax 0.12.9 and later, google/flax#5503); the fused, chunked and plain paths here must
    refuse the same arguments, so the check cannot live inside one of them.
    """

    INVALID_RATES = (-0.5, 1.0, 1.5, float("nan"), float("inf"))
    PATHS = (
        pytest.param({}, id="plain"),
        pytest.param({"query_chunk_size": 3, "key_chunk_size": 3}, id="chunked"),
    )

    @pytest.mark.parametrize("options", PATHS)
    @pytest.mark.parametrize("deterministic", [True, False])
    @pytest.mark.parametrize("rate", INVALID_RATES)
    def test_rate_outside_the_unit_interval_is_refused(
        self, rate: float, deterministic: bool, options: dict[str, object]
    ) -> None:
        """A rate outside ``[0, 1)`` raises whether or not dropout would run."""
        query = jnp.ones((2, 6, 4, 8))
        with pytest.raises(ValueError, match=r"dropout_rate must be in the range \[0, 1\)"):
            flash_dot_product_attention(
                query,
                query,
                query,
                dropout_rate=rate,
                deterministic=deterministic,
                dropout_rng=jax.random.key(1),
                **options,
            )

    @pytest.mark.parametrize("options", PATHS)
    def test_live_dropout_without_a_key_is_refused(self, options: dict[str, object]) -> None:
        """Training-mode dropout with a nonzero rate needs ``dropout_rng``."""
        query = jnp.ones((2, 6, 4, 8))
        with pytest.raises(ValueError, match="dropout_rng is required"):
            flash_dot_product_attention(
                query, query, query, dropout_rate=0.5, deterministic=False, **options
            )

    def test_a_call_bound_for_the_fused_kernel_is_checked_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A deterministic bfloat16 call that would take cuDNN is refused before dispatch.

        The device profile reports compute capability 8.9 (an Ada GPU such as the RTX 4090),
        and the zero budget selects cuDNN for this call; the check must come before that choice.
        """
        gpu_profile = ("gpu", (8, 9))
        assert (
            select_attention_backend(
                dtype=jnp.bfloat16,
                head_dim=8,
                device_kind=gpu_profile[0],
                compute_capability=gpu_profile[1],
                deterministic=True,
                dropout_rate=1.0,
                sow_weights=False,
                score_matrix_bytes=1,
                score_matrix_budget_bytes=0,
            )
            is AttentionBackend.CUDNN
        )
        monkeypatch.setattr(
            "artifex.generative_models.core.layers.flash_attention.local_device_profile",
            lambda: gpu_profile,
        )
        query = jnp.ones((2, 6, 4, 8), dtype=jnp.bfloat16)
        with pytest.raises(ValueError, match=r"dropout_rate must be in the range \[0, 1\)"):
            flash_dot_product_attention(
                query,
                query,
                query,
                dropout_rate=1.0,
                deterministic=True,
                score_matrix_budget_bytes=0,
            )


class TestParityWithNNX:
    """The module must match ``nnx.MultiHeadAttention`` element-wise."""

    def test_parameters_are_identical(self) -> None:
        """Identical seeds must produce identical parameters."""
        flash, reference = make_pair()
        assert jnp.array_equal(flash.query.kernel[...], reference.query.kernel[...])
        assert jnp.array_equal(flash.out.kernel[...], reference.out.kernel[...])

    def test_self_attention_output_matches(self) -> None:
        """Self-attention output must match the reference."""
        flash, reference = make_pair()
        x = make_inputs()
        assert jnp.allclose(flash(x), reference(x), atol=1e-6)

    def test_cross_attention_output_matches(self) -> None:
        """Cross-attention output must match the reference."""
        flash, reference = make_pair()
        q = make_inputs(seed=1)
        kv = make_inputs(seq_len=SEQ_LEN * 2, seed=2)
        assert jnp.allclose(flash(q, kv), reference(q, kv), atol=1e-6)

    def test_masked_output_matches(self) -> None:
        """A boolean mask must be honoured exactly as the reference honours it."""
        flash, reference = make_pair()
        x = make_inputs()
        mask = nnx.make_causal_mask(jnp.ones((BATCH, SEQ_LEN)))
        assert jnp.allclose(flash(x, mask=mask), reference(x, mask=mask), atol=1e-6)

    def test_normalize_qk_matches(self) -> None:
        """QK normalisation must match the reference."""
        flash, reference = make_pair(normalize_qk=True)
        x = make_inputs()
        assert jnp.allclose(flash(x), reference(x), atol=1e-6)

    def test_wider_qkv_features_match(self) -> None:
        """A projection wider than the input must match the reference."""
        flash, reference = make_pair(qkv_features=IN_FEATURES * 2)
        x = make_inputs()
        assert jnp.allclose(flash(x), reference(x), atol=1e-6)


class TestDropout:
    """Dropout must be applied to the attention weights, as nnx does."""

    def test_dropout_matches_reference(self) -> None:
        """Live dropout must match nnx given the same dropout key.

        The previous implementation applied dropout to the attention *output*
        rather than the weights, so this comparison failed by construction.
        """
        flash, reference = make_pair(dropout_rate=0.5)
        x = make_inputs()
        flash_out = flash(x, deterministic=False, rngs=nnx.Rngs(7))
        reference_out = reference(x, deterministic=False, rngs=nnx.Rngs(7))
        assert jnp.allclose(flash_out, reference_out, atol=1e-6)

    def test_dropout_changes_output(self) -> None:
        """Live dropout must actually perturb the output."""
        flash, _ = make_pair(dropout_rate=0.5)
        x = make_inputs()
        wet = flash(x, deterministic=False, rngs=nnx.Rngs(7))
        dry = flash(x, deterministic=True)
        assert not jnp.allclose(wet, dry, atol=1e-6)

    def test_broadcast_dropout_is_honoured(self) -> None:
        """``broadcast_dropout`` must change behaviour.

        It was stored and never read, so True and False gave identical output.
        """
        x = make_inputs()
        broadcast, _ = make_pair(dropout_rate=0.5, broadcast_dropout=True)
        per_element, _ = make_pair(dropout_rate=0.5, broadcast_dropout=False)
        broadcast_out = broadcast(x, deterministic=False, rngs=nnx.Rngs(7))
        per_element_out = per_element(x, deterministic=False, rngs=nnx.Rngs(7))
        assert not jnp.allclose(broadcast_out, per_element_out, atol=1e-6)

    def test_deterministic_ignores_dropout(self) -> None:
        """Deterministic mode must be reproducible."""
        flash, _ = make_pair(dropout_rate=0.5)
        x = make_inputs()
        assert jnp.array_equal(flash(x, deterministic=True), flash(x, deterministic=True))

    def test_holds_no_dropout_key_so_a_training_call_without_one_raises(self) -> None:
        """The dropout key comes at call time; none is held to fall back on silently.

        ``nnx.MultiHeadAttention`` holds a forked stream by default (``keep_rngs=True``), so a
        training call that forgets its key draws from it without complaint.
        """
        flash, _ = make_pair(dropout_rate=0.5)
        x = make_inputs()

        assert flash.rngs is None
        with pytest.raises(ValueError, match="'rngs' must be provided"):
            flash(x, deterministic=False)


class TestSowWeights:
    """``sow_weights`` must actually sow, and sow the pre-dropout weights."""

    def test_sow_weights_yields_one_intermediate(self) -> None:
        """The previous implementation yielded zero intermediates."""
        flash, reference = make_pair()
        x = make_inputs()
        flash(x, sow_weights=True)
        reference(x, sow_weights=True)
        flash_sown = nnx.pop(flash, nnx.Intermediate)
        reference_sown = nnx.pop(reference, nnx.Intermediate)
        assert len(jax.tree.leaves(flash_sown)) == len(jax.tree.leaves(reference_sown)) == 1

    def test_sown_weights_match_reference(self) -> None:
        """Sown weights must equal the reference's sown weights."""
        flash, reference = make_pair()
        x = make_inputs()
        flash(x, sow_weights=True)
        reference(x, sow_weights=True)
        flash_weights = jax.tree.leaves(nnx.pop(flash, nnx.Intermediate))[0]
        reference_weights = jax.tree.leaves(nnx.pop(reference, nnx.Intermediate))[0]
        assert jnp.allclose(flash_weights, reference_weights, atol=1e-6)

    def test_sown_weights_are_a_probability_distribution(self) -> None:
        """Sown weights are post-softmax and pre-dropout, so rows sum to one."""
        flash, _ = make_pair()
        flash(make_inputs(), sow_weights=True)
        weights = jax.tree.leaves(nnx.pop(flash, nnx.Intermediate))[0]
        assert jnp.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)

    def test_no_sowing_by_default(self) -> None:
        """Weights must not be sown unless asked for."""
        flash, _ = make_pair()
        flash(make_inputs())
        assert len(jax.tree.leaves(nnx.pop(flash, nnx.Intermediate))) == 0


class TestDecode:
    """Autoregressive decoding must be correct and traceable.

    Comparisons that reassociate the same arithmetic differently -- one long
    sequence against many single-token steps -- run at ``highest`` matmul
    precision. On CUDA, float32 matmuls default to TF32 tensor cores, which
    carry roughly 3e-3 of error and would make the comparison measure the
    tensor-core rounding rather than the decode logic.
    """

    def test_decode_matches_full_causal_attention(self) -> None:
        """Token-by-token decoding must equal one causal forward pass."""
        flash, _ = make_pair()
        x = make_inputs()
        with jax.default_matmul_precision("highest"):
            mask = nnx.make_causal_mask(jnp.ones((BATCH, SEQ_LEN)))
            expected = flash(x, mask=mask)

            flash.init_cache(x.shape)
            flash.decode = True
            decoded = jnp.stack(
                [flash(x[:, step : step + 1, :])[:, 0, :] for step in range(SEQ_LEN)], axis=1
            )
        assert jnp.allclose(decoded, expected, atol=1e-5)

    def test_decode_is_jittable(self) -> None:
        """Decoding must survive ``jax.jit``.

        ``_update_cache`` previously returned ``cached_key[:, : cur_index + 1]``,
        a traced-length slice, which raised ``IndexError`` under jit.
        """
        flash, _ = make_pair()
        x = make_inputs()
        flash.init_cache(x.shape)
        flash.decode = True

        @nnx.jit
        def decode_step(module: FlashMultiHeadAttention, token: jax.Array) -> jax.Array:
            return module(token)

        out = decode_step(flash, x[:, 0:1, :])
        assert out.shape == (BATCH, 1, IN_FEATURES)

    def test_decode_without_cache_raises(self) -> None:
        """Decoding before ``init_cache`` must fail loudly."""
        flash, _ = make_pair()
        flash.decode = True
        with pytest.raises((ValueError, AttributeError)):
            flash(make_inputs(seq_len=1))

    def test_causal_decode_matches_full_causal_attention(self) -> None:
        """A causal module must decode correctly.

        During decode a single query attends to the whole cache, so applying
        ``is_causal`` on top of the cache mask would build a ``tril`` of shape
        ``(1, max_length)`` and confine the token to position zero. Causality
        must come from the cache mask alone.
        """
        causal = FlashMultiHeadAttention(
            num_heads=NUM_HEADS,
            in_features=IN_FEATURES,
            decode=False,
            causal=True,
            rngs=nnx.Rngs(0),
        )
        x = make_inputs()
        with jax.default_matmul_precision("highest"):
            expected = causal(x)

            causal.init_cache(x.shape)
            causal.decode = True
            decoded = jnp.stack(
                [causal(x[:, step : step + 1, :])[:, 0, :] for step in range(SEQ_LEN)], axis=1
            )
        assert jnp.allclose(decoded, expected, atol=1e-5)

    def test_decode_matches_reference(self) -> None:
        """Decoded output must match the reference module's decoded output."""
        flash, reference = make_pair()
        x = make_inputs()
        for module in (flash, reference):
            module.init_cache(x.shape)
            module.decode = True
        flash_out = flash(x[:, 0:1, :])
        reference_out = reference(x[:, 0:1, :])
        assert jnp.allclose(flash_out, reference_out, atol=1e-6)


class TestPadding:
    """Padding is expressed with sequence lengths, which cuDNN accelerates."""

    def test_sequence_lengths_match_explicit_mask(self) -> None:
        """``query_seq_lengths`` must equal the equivalent boolean mask."""
        q = jax.random.normal(jax.random.key(1), (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM))
        k = jax.random.normal(jax.random.key(2), (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM))
        v = jax.random.normal(jax.random.key(3), (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM))
        lengths = jnp.array([SEQ_LEN - 3, SEQ_LEN], dtype=jnp.int32)

        actual = flash_dot_product_attention(
            q, k, v, query_seq_lengths=lengths, key_value_seq_lengths=lengths
        )
        valid = jnp.arange(SEQ_LEN)[None, :] < lengths[:, None]
        mask = valid[:, None, :, None] & valid[:, None, None, :]
        expected = flash_dot_product_attention(q, k, v, mask=mask)

        rows = valid[:, :, None, None]
        assert jnp.allclose(jnp.where(rows, actual, 0.0), jnp.where(rows, expected, 0.0), atol=1e-5)


class TestScale:
    """A custom logit scale must survive the portable path.

    The reference kernel has no ``scale`` argument and always divides by
    ``sqrt(depth)``, so the helper pre-multiplies the query to compensate. That
    compensation is easy to get wrong and needs its own check.
    """

    @staticmethod
    def make_qkv() -> tuple[jax.Array, jax.Array, jax.Array]:
        """Build query, key and value arrays."""
        shape = (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM)
        return (
            jax.random.normal(jax.random.key(1), shape),
            jax.random.normal(jax.random.key(2), shape),
            jax.random.normal(jax.random.key(3), shape),
        )

    def test_default_scale_is_inverse_sqrt_depth(self) -> None:
        """Passing the default explicitly must change nothing."""
        q, k, v = self.make_qkv()
        implicit = flash_dot_product_attention(q, k, v)
        explicit = flash_dot_product_attention(q, k, v, scale=HEAD_DIM**-0.5)
        assert jnp.allclose(implicit, explicit, atol=1e-6)

    def test_custom_scale_matches_manual_attention(self) -> None:
        """A non-default scale must match a hand-computed reference."""
        q, k, v = self.make_qkv()
        scale = 0.25
        with jax.default_matmul_precision("highest"):
            actual = flash_dot_product_attention(q, k, v, scale=scale)
            scores = jnp.einsum("bqnh,bknh->bnqk", q, k) * scale
            expected = jnp.einsum("bnqk,bknh->bqnh", jax.nn.softmax(scores, axis=-1), v)
        assert jnp.allclose(actual, expected, atol=1e-5)

    def test_custom_scale_differs_from_default(self) -> None:
        """The scale must actually take effect."""
        q, k, v = self.make_qkv()
        assert not jnp.allclose(
            flash_dot_product_attention(q, k, v),
            flash_dot_product_attention(q, k, v, scale=0.25),
            atol=1e-6,
        )


class TestBackendSelection:
    """Backend choice must be explicit, honest, and testable off-GPU."""

    def test_float32_is_not_cudnn_eligible(self) -> None:
        """cuDNN rejects float32; the default parameter dtype is float32."""
        assert not is_cudnn_eligible(
            dtype=jnp.float32, head_dim=64, device_kind="gpu", compute_capability=(9, 0)
        )

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
    def test_half_precision_is_eligible_on_gpu(self, dtype: jnp.dtype) -> None:
        """bf16 and fp16 are the supported fused dtypes."""
        assert is_cudnn_eligible(
            dtype=dtype, head_dim=64, device_kind="gpu", compute_capability=(8, 0)
        )

    def test_head_dim_must_be_a_multiple_of_eight(self) -> None:
        """cuDNN requires ``head_dim % 8 == 0``."""
        assert not is_cudnn_eligible(
            dtype=jnp.bfloat16, head_dim=60, device_kind="gpu", compute_capability=(9, 0)
        )

    def test_head_dim_limit_depends_on_architecture(self) -> None:
        """The limit is 128 below sm90 and 256 from sm90 up."""
        pre_hopper = {"dtype": jnp.bfloat16, "head_dim": 256, "device_kind": "gpu"}
        assert not is_cudnn_eligible(**pre_hopper, compute_capability=(8, 0))
        assert is_cudnn_eligible(**pre_hopper, compute_capability=(9, 0))

    def test_cpu_is_never_eligible(self) -> None:
        """There is no fused kernel off GPU."""
        assert not is_cudnn_eligible(
            dtype=jnp.bfloat16, head_dim=64, device_kind="cpu", compute_capability=None
        )

    def test_live_dropout_never_selects_cudnn(self) -> None:
        """The fused kernel's dropout seed is a compile-time constant.

        ``fused_attention_stablehlo.py`` marks ``seed`` static and bakes it into
        the custom-call backend config, so a jitted training step would reuse one
        dropout mask forever. Live dropout must therefore never be fused.
        """
        decision = select_attention_backend(
            dtype=jnp.bfloat16,
            head_dim=64,
            device_kind="gpu",
            compute_capability=(9, 0),
            deterministic=False,
            dropout_rate=0.1,
            sow_weights=False,
        )
        assert decision is AttentionBackend.XLA

    def test_sow_weights_never_selects_cudnn(self) -> None:
        """Fused kernels never materialise the weights, so they cannot be sown."""
        decision = select_attention_backend(
            dtype=jnp.bfloat16,
            head_dim=64,
            device_kind="gpu",
            compute_capability=(9, 0),
            deterministic=True,
            dropout_rate=0.0,
            sow_weights=True,
        )
        assert decision is AttentionBackend.XLA

    def test_default_selection_stays_on_xla_like_jax(self) -> None:
        """Default score_matrix_budget_bytes=None keeps XLA for every shape like JAX and Flax."""
        for score_bytes in (None, 262_144, 1_048_576, 128 * 1024 * 1024):
            decision = select_attention_backend(
                dtype=jnp.bfloat16,
                head_dim=64,
                device_kind="gpu",
                compute_capability=(9, 0),
                deterministic=True,
                dropout_rate=0.0,
                sow_weights=False,
                score_matrix_bytes=score_bytes,
            )
            assert decision is AttentionBackend.XLA

    def test_select_attention_backend_switches_to_cudnn_above_score_matrix_budget(
        self,
    ) -> None:
        """Eligible GPU calls stay on XLA within an explicit budget and switch strictly above it."""
        assert (
            xla_score_matrix_bytes(
                batch_size=8, num_heads=8, query_length=32, key_length=32, dtype=jnp.bfloat16
            )
            == 262_144
        )
        assert (
            xla_score_matrix_bytes(
                batch_size=8, num_heads=8, query_length=64, key_length=64, dtype=jnp.bfloat16
            )
            == 1_048_576
        )
        # Float64 softmax keeps float64 score matrices (8 bytes per entry) when x64 is enabled.
        with jax.enable_x64(True):
            assert (
                xla_score_matrix_bytes(
                    batch_size=2,
                    num_heads=4,
                    query_length=16,
                    key_length=16,
                    dtype=jnp.float64,
                )
                == 2 * 4 * 16 * 16 * 8
            )

        common = dict(
            dtype=jnp.bfloat16,
            head_dim=64,
            device_kind="gpu",
            compute_capability=(9, 0),
            deterministic=True,
            dropout_rate=0.0,
            sow_weights=False,
        )
        caller_budget = 16 * 1024 * 1024
        # Without score_matrix_bytes, stays on XLA even with an explicit budget.
        assert (
            select_attention_backend(**common, score_matrix_budget_bytes=caller_budget)
            is AttentionBackend.XLA
        )
        # At and below budget -> XLA.
        assert (
            select_attention_backend(
                **common,
                score_matrix_bytes=1_048_576,
                score_matrix_budget_bytes=caller_budget,
            )
            is AttentionBackend.XLA
        )
        assert (
            select_attention_backend(
                **common,
                score_matrix_bytes=caller_budget,
                score_matrix_budget_bytes=caller_budget,
            )
            is AttentionBackend.XLA
        )
        # Strictly above budget -> cuDNN.
        assert (
            select_attention_backend(
                **common,
                score_matrix_bytes=caller_budget + 1,
                score_matrix_budget_bytes=caller_budget,
            )
            is AttentionBackend.CUDNN
        )
        long_seq_bytes = xla_score_matrix_bytes(
            batch_size=4, num_heads=8, query_length=512, key_length=512, dtype=jnp.bfloat16
        )
        assert long_seq_bytes == 32 * 1024 * 1024
        assert (
            select_attention_backend(
                **common,
                score_matrix_bytes=long_seq_bytes,
                score_matrix_budget_bytes=caller_budget,
            )
            is AttentionBackend.CUDNN
        )
        # Zero budget selects cuDNN for any positive score matrix on eligible hardware.
        assert (
            select_attention_backend(**common, score_matrix_bytes=1, score_matrix_budget_bytes=0)
            is AttentionBackend.CUDNN
        )
        # Blocked capabilities stay on XLA even above an explicit budget.
        assert (
            select_attention_backend(
                dtype=jnp.bfloat16,
                head_dim=64,
                device_kind="gpu",
                compute_capability=(9, 0),
                deterministic=False,
                dropout_rate=0.1,
                sow_weights=False,
                score_matrix_bytes=long_seq_bytes,
                score_matrix_budget_bytes=caller_budget,
            )
            is AttentionBackend.XLA
        )
        with pytest.raises(ValueError, match="non-negative integer"):
            select_attention_backend(**common, score_matrix_bytes=-1)
        with pytest.raises(TypeError, match="integer"):
            select_attention_backend(**common, score_matrix_budget_bytes=True)  # type: ignore[arg-type]

    def test_xla_score_matrix_bytes_sees_traced_per_example_shape_under_vmap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Under jax.vmap, score_matrix_bytes sees the per-example traced shape, not outer batch."""
        recorded: list[int | None] = []

        def _spy_select(**kwargs: object) -> AttentionBackend:
            recorded.append(kwargs["score_matrix_bytes"])  # type: ignore[arg-type]
            return AttentionBackend.XLA

        monkeypatch.setattr(
            "artifex.generative_models.core.layers.flash_attention.local_device_profile",
            lambda: ("gpu", (9, 0)),
        )
        monkeypatch.setattr(
            "artifex.generative_models.core.layers.flash_attention.select_attention_backend",
            _spy_select,
        )

        # Trace shapes without allocating a 512 MiB score matrix on CPU.
        q_spec = jax.ShapeDtypeStruct((64, 4, 256, 8, 64), jnp.bfloat16)
        jax.eval_shape(
            lambda q, k, v: flash_dot_product_attention(q, k, v, deterministic=True),
            q_spec,
            q_spec,
            q_spec,
        )
        jax.eval_shape(
            jax.vmap(lambda q, k, v: flash_dot_product_attention(q, k, v, deterministic=True)),
            q_spec,
            q_spec,
            q_spec,
        )

        unbatched_bytes, vmapped_bytes = recorded
        assert unbatched_bytes == 64 * 4 * 8 * 256 * 256 * 4  # 512 MiB
        assert vmapped_bytes == 4 * 8 * 256 * 256 * 4  # 8 MiB per vmapped example

        # Default budget=None keeps both on XLA; explicit budget splits them; budget=0 fuses both.
        common = dict(
            dtype=jnp.bfloat16,
            head_dim=64,
            device_kind="gpu",
            compute_capability=(9, 0),
            deterministic=True,
            dropout_rate=0.0,
            sow_weights=False,
        )
        assert (
            select_attention_backend(**common, score_matrix_bytes=unbatched_bytes)
            is AttentionBackend.XLA
        )
        assert (
            select_attention_backend(**common, score_matrix_bytes=vmapped_bytes)
            is AttentionBackend.XLA
        )
        assert (
            select_attention_backend(
                **common,
                score_matrix_bytes=unbatched_bytes,
                score_matrix_budget_bytes=16 * 1024 * 1024,
            )
            is AttentionBackend.CUDNN
        )
        assert (
            select_attention_backend(
                **common,
                score_matrix_bytes=vmapped_bytes,
                score_matrix_budget_bytes=16 * 1024 * 1024,
            )
            is AttentionBackend.XLA
        )
        assert (
            select_attention_backend(
                **common, score_matrix_bytes=vmapped_bytes, score_matrix_budget_bytes=0
            )
            is AttentionBackend.CUDNN
        )

    def test_eligible_inference_selects_cudnn(self) -> None:
        """With an explicit budget exceeded and nothing blocking it, cuDNN is chosen."""
        decision = select_attention_backend(
            dtype=jnp.bfloat16,
            head_dim=64,
            device_kind="gpu",
            compute_capability=(9, 0),
            deterministic=True,
            dropout_rate=0.0,
            sow_weights=False,
            score_matrix_bytes=1,
            score_matrix_budget_bytes=0,
        )
        assert decision is AttentionBackend.CUDNN

    def test_dropout_rate_zero_is_fusable_even_when_training(self) -> None:
        """A zero rate means no dropout at all, so fusion stays available when opted in."""
        decision = select_attention_backend(
            dtype=jnp.bfloat16,
            head_dim=64,
            device_kind="gpu",
            compute_capability=(9, 0),
            deterministic=False,
            dropout_rate=0.0,
            sow_weights=False,
            score_matrix_bytes=1,
            score_matrix_budget_bytes=0,
        )
        assert decision is AttentionBackend.CUDNN

    def test_flash_mha_resolve_backend_honors_score_matrix_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FlashMultiHeadAttention.resolve_backend agrees with the score-matrix rule."""
        monkeypatch.setattr(
            "artifex.generative_models.core.layers.flash_attention.local_device_profile",
            lambda: ("gpu", (9, 0)),
        )
        mha_default = FlashMultiHeadAttention(
            num_heads=8,
            in_features=512,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            decode=False,
            rngs=nnx.Rngs(0),
        )
        assert mha_default.resolve_backend() is AttentionBackend.XLA
        assert (
            mha_default.resolve_backend(batch_size=4, query_length=512, key_length=512)
            is AttentionBackend.XLA
        )

        mha_budget = FlashMultiHeadAttention(
            num_heads=8,
            in_features=512,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            decode=False,
            score_matrix_budget_bytes=16 * 1024 * 1024,
            rngs=nnx.Rngs(0),
        )
        assert (
            mha_budget.resolve_backend(batch_size=8, query_length=64, key_length=64)
            is AttentionBackend.XLA
        )
        assert (
            mha_budget.resolve_backend(batch_size=4, query_length=512, key_length=512)
            is AttentionBackend.CUDNN
        )
        with pytest.raises(ValueError, match="batch_size, query_length, and key_length"):
            mha_budget.resolve_backend(batch_size=4, query_length=512)

    def test_short_bfloat16_attention_accuracy_and_transforms(self) -> None:
        """Short bfloat16 attention composes under jit/vmap/grad/strict and matches float64."""
        k1, k2, k3 = jax.random.split(jax.random.key(200), 3)
        q32 = jax.random.normal(k1, (2, 32, 4, 32), dtype=jnp.float32)
        k32 = jax.random.normal(k2, (2, 32, 4, 32), dtype=jnp.float32)
        v32 = jax.random.normal(k3, (2, 32, 4, 32), dtype=jnp.float32)
        q_bf = q32.astype(jnp.bfloat16)
        k_bf = k32.astype(jnp.bfloat16)
        v_bf = v32.astype(jnp.bfloat16)

        with jax.enable_x64(True):
            q64, k64, v64 = (
                q_bf.astype(jnp.float64),
                k_bf.astype(jnp.float64),
                v_bf.astype(jnp.float64),
            )
            ref64 = np.asarray(
                flash_dot_product_attention(q64, k64, v64, deterministic=True), dtype=np.float64
            )
            cond = float(
                mixed_condition_number(
                    lambda qa, ka, va: flash_dot_product_attention(qa, ka, va, deterministic=True),
                    q64,
                    k64,
                    v64,
                )
            )

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            eager = flash_dot_product_attention(q_bf, k_bf, v_bf, deterministic=True)
            jitted = jax.jit(
                lambda qa, ka, va: flash_dot_product_attention(qa, ka, va, deterministic=True)
            )(q_bf, k_bf, v_bf)
            vmapped = jax.vmap(
                lambda qa, ka, va: flash_dot_product_attention(qa, ka, va, deterministic=True)
            )(q_bf, k_bf, v_bf)
            gq = jax.grad(
                lambda qa: jnp.sum(
                    flash_dot_product_attention(qa, k_bf, v_bf, deterministic=True).astype(
                        jnp.float32
                    )
                )
            )(q_bf)

        assert_forward_error(eager, ref64, condition=cond, what="short bf16 eager vs f64")
        assert_forward_error(jitted, ref64, condition=cond, what="short bf16 jit vs f64")
        assert_forward_error(vmapped, ref64, condition=cond, what="short bf16 vmap vs f64")
        assert gq.shape == q_bf.shape
        assert bool(jnp.all(jnp.isfinite(gq)))


class TestSurface:
    """The published surface must describe only what the code does."""

    def test_segment_ids_are_not_silently_accepted(self) -> None:
        """Segment IDs never masked across segments, so they must not be accepted.

        Passing ``[0, 0, 1, 1]`` produced output bit-identical to ``[0, 0, 0, 0]``:
        the packing was ignored. Accepting the argument again would restore a
        silent wrong answer, so it must raise instead.
        """
        x = make_inputs()
        flash, _ = make_pair()
        with pytest.raises(TypeError):
            flash(x, query_segment_ids=jnp.zeros((BATCH, SEQ_LEN), dtype=jnp.int32))  # type: ignore[call-arg]

    def test_flash_attention_is_a_drop_in_attention_fn(self) -> None:
        """The helper must satisfy the nnx ``attention_fn`` contract."""
        flash = nnx.MultiHeadAttention(
            num_heads=NUM_HEADS,
            in_features=IN_FEATURES,
            decode=False,
            attention_fn=flash_dot_product_attention,
            rngs=nnx.Rngs(0),
        )
        reference = nnx.MultiHeadAttention(
            num_heads=NUM_HEADS, in_features=IN_FEATURES, decode=False, rngs=nnx.Rngs(0)
        )
        x = make_inputs()
        assert jnp.allclose(flash(x), reference(x), atol=1e-6)


class TestCausal:
    """The ``causal`` convenience must agree with an explicit causal mask."""

    @staticmethod
    def make_causal() -> FlashMultiHeadAttention:
        """Build a causal module. ``causal`` is an artifex addition to nnx."""
        return FlashMultiHeadAttention(
            num_heads=NUM_HEADS,
            in_features=IN_FEATURES,
            decode=False,
            causal=True,
            rngs=nnx.Rngs(0),
        )

    def test_causal_matches_explicit_mask(self) -> None:
        """``causal=True`` must equal passing ``nnx.make_causal_mask``."""
        causal = self.make_causal()
        explicit, _ = make_pair()
        x = make_inputs()
        mask = nnx.make_causal_mask(jnp.ones((BATCH, SEQ_LEN)))
        assert jnp.allclose(causal(x), explicit(x, mask=mask), atol=1e-6)

    def test_causal_forbids_future_tokens(self) -> None:
        """Changing a later token must not change an earlier output."""
        causal = self.make_causal()
        x = make_inputs()
        perturbed = x.at[:, -1, :].add(10.0)
        assert jnp.allclose(causal(x)[:, 0, :], causal(perturbed)[:, 0, :], atol=1e-6)

    def test_a_single_causal_query_attends_to_every_key(self) -> None:
        """One query against a cache of keys is a decode step: ``is_causal`` adds no mask.

        A ``tril`` of shape ``(1, key_length)`` would keep key 0 alone. ``nnx`` no longer passes
        ``is_causal`` while decoding (flax 0.12.11), but ``flash_dot_product_attention`` is
        public and called directly, so the function resolves the case itself; both calls then
        run the same computation, so they agree exactly.
        """
        keys = jax.random.split(jax.random.key(1), 3)
        query = jax.random.normal(keys[0], (BATCH, 1, NUM_HEADS, HEAD_DIM))
        key = jax.random.normal(keys[1], (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM))
        value = jax.random.normal(keys[2], (BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM))

        causal = flash_dot_product_attention(query, key, value, is_causal=True)

        assert jnp.array_equal(causal, flash_dot_product_attention(query, key, value))

    def test_causal_masking_of_unequal_lengths_is_refused(self) -> None:
        """Several queries against a different number of keys have no causal order."""
        query = jnp.ones((BATCH, 2, NUM_HEADS, HEAD_DIM))
        key = value = jnp.ones((BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM))

        with pytest.raises(ValueError, match="Causal masking needs equal query and key lengths"):
            flash_dot_product_attention(query, key, value, is_causal=True)


@pytest.mark.accelerator(kind="gpu")
class TestFusedBackendOnGpu:
    """Paths the CPU-only jaxlib cannot reach."""

    def test_bfloat16_fused_output_matches_reference(self) -> None:
        """The fused kernel must agree with the reference within bf16 tolerance.

        The reference runs nnx's XLA kernel over identical weights, so this
        compares fused against unfused without switching devices.
        """
        flash, reference = make_pair(
            dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, score_matrix_budget_bytes=0
        )
        assert (
            flash.resolve_backend(batch_size=BATCH, query_length=SEQ_LEN, key_length=SEQ_LEN)
            is AttentionBackend.CUDNN
        ), "expected the fused path"
        x = make_inputs(dtype=jnp.bfloat16)
        assert jnp.allclose(
            flash(x).astype(jnp.float32), reference(x).astype(jnp.float32), atol=2e-2
        )

    def test_cpu_scope_falls_back_to_xla(self) -> None:
        """A CPU-scoped block must not dispatch a CUDA-only primitive.

        ``jax.default_device`` redirects computation to the CPU while a GPU is
        still present. Selecting cuDNN there raises ``NotImplementedError`` for
        the missing CPU lowering, so the selector has to honour the scope.
        """
        flash, _ = make_pair(
            dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, score_matrix_budget_bytes=0
        )
        with jax.default_device(jax.devices("cpu")[0]):
            assert (
                flash.resolve_backend(batch_size=BATCH, query_length=SEQ_LEN, key_length=SEQ_LEN)
                is AttentionBackend.XLA
            )
            assert flash(make_inputs(dtype=jnp.bfloat16)).shape == (BATCH, SEQ_LEN, IN_FEATURES)

    def test_selected_backend_is_cudnn_for_bfloat16(self) -> None:
        """An eligible bf16 module defaults to XLA and fuses when a budget is opted into."""
        flash_default, _ = make_pair(dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
        assert (
            flash_default.resolve_backend(batch_size=4, query_length=512, key_length=512)
            is AttentionBackend.XLA
        )
        flash_optin, _ = make_pair(
            dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, score_matrix_budget_bytes=0
        )
        assert (
            flash_optin.resolve_backend(batch_size=BATCH, query_length=SEQ_LEN, key_length=SEQ_LEN)
            is AttentionBackend.CUDNN
        )

    def test_float32_module_falls_back_to_xla(self) -> None:
        """The default float32 module cannot be fused, and must say so."""
        flash, _ = make_pair()
        assert (
            flash.resolve_backend(batch_size=4, query_length=512, key_length=512)
            is AttentionBackend.XLA
        )

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
    def test_cudnn_eager_debug_nans_stays_quiet_on_masked_nonfinite_bias(
        self, dtype: jnp.dtype
    ) -> None:
        """On GPU, the fused cuDNN leaf pre-zeros masked NaN bias and stays quiet eagerly."""
        k1, k2, k3, k4 = jax.random.split(jax.random.key(59), 4)
        q = jax.random.normal(k1, (2, 8, 2, 16), dtype=dtype)
        k = jax.random.normal(k2, (2, 8, 2, 16), dtype=dtype)
        v = jax.random.normal(k3, (2, 8, 2, 16), dtype=dtype)
        mask = jnp.ones((2, 1, 8, 8), dtype=bool).at[:, :, :, -2:].set(False)
        clean_bias = jax.random.normal(k4, (2, 2, 8, 8), dtype=dtype)
        poisoned_bias = clean_bias.at[:, :, :, -2:].set(jnp.nan)

        with jax.numpy_dtype_promotion("standard"):
            expected = flash_dot_product_attention(
                q, k, v, bias=clean_bias, mask=mask, deterministic=True, score_matrix_budget_bytes=0
            )
            with jax.debug_nans(True):
                actual = flash_dot_product_attention(
                    q,
                    k,
                    v,
                    bias=poisoned_bias,
                    mask=mask,
                    deterministic=True,
                    score_matrix_budget_bytes=0,
                )
            assert bool(jnp.isfinite(actual).all())
            assert jnp.array_equal(actual, expected)


class TestPairBiasedCudnnPrepAndChunkedAttention:
    """Tests for cuDNN pair-bias preparation guards and online-softmax chunked XLA attention."""

    def test_prepare_cudnn_inputs_flattens_broadcasts_and_pads_odd_lengths(self) -> None:
        """_prepare_cudnn_inputs handles >4D batching, (T, S) broadcast, and odd bias padding."""
        from artifex.generative_models.core.layers.flash_attention import _prepare_cudnn_inputs

        # 5D triangle-style batch (B=2, N=3, T=5, H=4, D=8), key mask (2, 3, 1, 1, 7), bias (2, 3, 4, 5, 7)
        q = jnp.ones((2, 3, 5, 4, 8), dtype=jnp.bfloat16)
        k = jnp.ones((2, 3, 7, 4, 8), dtype=jnp.bfloat16)
        v = jnp.ones((2, 3, 7, 4, 8), dtype=jnp.bfloat16)
        bias = jnp.zeros((2, 3, 4, 5, 7), dtype=jnp.bfloat16)
        mask = jnp.ones((2, 3, 1, 1, 7), dtype=bool)

        q_c, k_c, v_c, b_c, m_c, batch_shape, orig_q = _prepare_cudnn_inputs(q, k, v, bias, mask)
        assert batch_shape == (2, 3)
        assert orig_q == 5
        assert q_c.shape == (6, 6, 4, 8)
        assert k_c.shape == (6, 8, 4, 8)
        assert v_c.shape == (6, 8, 4, 8)
        assert b_c is not None and b_c.shape == (6, 4, 6, 8)
        assert m_c is not None and m_c.shape == (6, 1, 6, 8)
        # Padded key column index 7 must be masked out (False)
        assert bool(jnp.all(~m_c[..., 7]))
        assert bool(jnp.all(m_c[..., :5, :7]))

    def test_chunked_attention_matches_exact_dense_float64_with_bias_mask_and_grad(self) -> None:
        """Online-softmax chunked XLA attention matches dense float64 on non-divisible shapes."""
        from artifex.generative_models.core.layers.flash_attention import (
            chunked_dot_product_attention,
            ChunkedAttentionConfig,
        )

        with jax.enable_x64(True):
            keys = jax.random.split(jax.random.key(42), 5)
            # Non-divisible odd lengths (T=7, S=9) with 2 leading batch dims (2, 3)
            q = jax.random.normal(keys[0], (2, 3, 7, 4, 8), dtype=jnp.float64)
            k = jax.random.normal(keys[1], (2, 3, 9, 4, 8), dtype=jnp.float64)
            v = jax.random.normal(keys[2], (2, 3, 9, 4, 8), dtype=jnp.float64)
            bias = jax.random.normal(keys[3], (2, 3, 4, 7, 9), dtype=jnp.float64)
            mask = jnp.ones((2, 3, 1, 1, 9), dtype=bool).at[..., -2:].set(False)

            ref = flash_dot_product_attention(
                q,
                k,
                v,
                bias=bias,
                mask=mask,
                deterministic=True,
                precision=jax.lax.Precision.HIGHEST,
            )
            cfg = ChunkedAttentionConfig(
                precision=jax.lax.Precision.HIGHEST,
                query_chunk_size=3,
                key_chunk_size=4,
            )
            chunked = chunked_dot_product_attention(
                (q, k, v),
                bias=bias,
                mask=mask,
                config=cfg,
            )
            assert chunked.dtype == jnp.float64
            assert jnp.allclose(chunked, ref, rtol=1e-12, atol=1e-12)

            # Verify reverse-mode AD parity w.r.t. (q, k, v, bias)
            g_ref = jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(
                    flash_dot_product_attention(
                        qq,
                        kk,
                        vv,
                        bias=bb,
                        mask=mask,
                        deterministic=True,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                    ** 2
                ),
                argnums=(0, 1, 2, 3),
            )(q, k, v, bias)
            g_chk = jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(
                    chunked_dot_product_attention(
                        (qq, kk, vv),
                        bias=bb,
                        mask=mask,
                        config=cfg,
                    )
                    ** 2
                ),
                argnums=(0, 1, 2, 3),
            )(q, k, v, bias)
            for gr, gc in zip(g_ref, g_chk, strict=True):
                assert jnp.allclose(gc, gr, rtol=1e-11, atol=1e-11)

    def test_chunked_attention_causal_and_gqa_and_flash_dispatch(self) -> None:
        """Chunked attention supports causal masking, GQA, and flash_dot_product_attention dispatch."""
        from artifex.generative_models.core.layers.flash_attention import (
            chunked_dot_product_attention,
            ChunkedAttentionConfig,
        )

        keys = jax.random.split(jax.random.key(77), 3)
        q = jax.random.normal(keys[0], (2, 7, 4, 8), dtype=jnp.float32)
        k = jax.random.normal(keys[1], (2, 7, 2, 8), dtype=jnp.float32)
        v = jax.random.normal(keys[2], (2, 7, 2, 8), dtype=jnp.float32)

        ref = flash_dot_product_attention(
            q, k, v, is_causal=True, deterministic=True, precision=jax.lax.Precision.HIGHEST
        )
        chunked = chunked_dot_product_attention(
            (q, k, v),
            config=ChunkedAttentionConfig(
                is_causal=True,
                precision=jax.lax.Precision.HIGHEST,
                query_chunk_size=3,
                key_chunk_size=3,
            ),
        )
        via_flash = flash_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            deterministic=True,
            precision=jax.lax.Precision.HIGHEST,
            query_chunk_size=3,
            key_chunk_size=3,
        )
        assert jnp.allclose(chunked, ref, atol=1e-5)
        assert jnp.allclose(via_flash, ref, atol=1e-5)

    def test_5d_float32_broadcast_batch_pair_bias_and_mask(self) -> None:
        """5D triangle-attention shapes with (B, 1, H, T, S) bias work on the float32 XLA path."""
        keys = jax.random.split(jax.random.key(99), 4)
        q = jax.random.normal(keys[0], (2, 4, 4, 2, 8), dtype=jnp.float32)
        k = jax.random.normal(keys[1], (2, 4, 4, 2, 8), dtype=jnp.float32)
        v = jax.random.normal(keys[2], (2, 4, 4, 2, 8), dtype=jnp.float32)
        bias = jax.random.normal(keys[3], (2, 1, 2, 4, 4), dtype=jnp.float32)
        mask = jnp.ones((2, 4, 1, 1, 4), dtype=bool)

        dense = flash_dot_product_attention(
            q, k, v, bias=bias, mask=mask, deterministic=True, precision=jax.lax.Precision.HIGHEST
        )
        chunked = flash_dot_product_attention(
            q,
            k,
            v,
            bias=bias,
            mask=mask,
            deterministic=True,
            precision=jax.lax.Precision.HIGHEST,
            query_chunk_size=2,
            key_chunk_size=2,
        )
        assert dense.shape == (2, 4, 4, 2, 8)
        assert jnp.allclose(dense, chunked, rtol=1e-5, atol=1e-5)

    def test_strict_dtype_promotion_and_factored_pair_bias_avoids_cubic_tiling(self) -> None:
        """bf16/fp32/fp64 work under strict promotion and (B, 1, H, N, N) avoids O(B*H*N^3) tiling."""
        from artifex.generative_models.core.layers.flash_attention import (
            _dispatch_cudnn_attention,
            chunked_dot_product_attention,
            ChunkedAttentionConfig,
        )

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            for dt in (jnp.bfloat16, jnp.float32, jnp.float64):
                keys = jax.random.split(jax.random.key(123), 4)
                q = jax.random.normal(keys[0], (2, 8, 8, 2, 8), dtype=dt)
                k = jax.random.normal(keys[1], (2, 8, 8, 2, 8), dtype=dt)
                v = jax.random.normal(keys[2], (2, 8, 8, 2, 8), dtype=dt)
                bias = jax.random.normal(keys[3], (2, 1, 2, 8, 8), dtype=dt)
                mask = jnp.ones((2, 8, 1, 1, 8), dtype=bool)
                cfg = ChunkedAttentionConfig(
                    precision=jax.lax.Precision.HIGHEST,
                    query_chunk_size=4,
                    key_chunk_size=4,
                )
                out_chunked = chunked_dot_product_attention(
                    (q, k, v), bias=bias, mask=mask, config=cfg
                )
                out_flash = flash_dot_product_attention(
                    q,
                    k,
                    v,
                    bias=bias,
                    mask=mask,
                    deterministic=True,
                    precision=jax.lax.Precision.HIGHEST,
                )
                assert out_chunked.dtype == dt
                assert out_flash.dtype == dt
                assert bool(jnp.all(jnp.isfinite(out_chunked)))
                assert bool(jnp.all(jnp.isfinite(out_flash)))
                tol = 5e-2 if dt == jnp.bfloat16 else (1e-5 if dt == jnp.float32 else 1e-12)
                assert jnp.allclose(
                    out_flash.astype(jnp.float64),
                    out_chunked.astype(jnp.float64),
                    rtol=tol,
                    atol=tol,
                )

                # Verify jit(grad(...)) succeeds under strict promotion for bf16/fp32/fp64.
                g_flash = jax.jit(
                    jax.grad(
                        lambda qq, kk, vv, bb: jnp.sum(
                            flash_dot_product_attention(
                                qq,
                                kk,
                                vv,
                                bias=bb,
                                mask=mask,
                                deterministic=True,
                                precision=jax.lax.Precision.HIGHEST,
                            )
                            ** 2
                        ),
                        argnums=(0, 1, 2, 3),
                    )
                )(q, k, v, bias)
                assert all(bool(jnp.all(jnp.isfinite(g))) for g in g_flash)

            # Verify int32 query_seq_lengths / key_value_seq_lengths under x64 + strict.
            q4 = jnp.ones((2, 6, 2, 8), dtype=jnp.float32)
            out_padded = flash_dot_product_attention(
                q4,
                q4,
                q4,
                query_seq_lengths=jnp.array([4, 6], dtype=jnp.int32),
                key_value_seq_lengths=jnp.array([5, 6], dtype=jnp.int32),
                deterministic=True,
            )
            assert out_padded.shape == q4.shape
            assert bool(jnp.all(jnp.isfinite(out_padded)))

            # Verify jaxpr never materializes an O(B * N * H * N * N) tiled bias for B=2, N=16, H=4.
            b_sz, n_len, n_heads, d_head = 2, 16, 4, 8
            q32 = jnp.ones((b_sz, n_len, n_len, n_heads, d_head), dtype=jnp.float32)
            k32 = jnp.ones((b_sz, n_len, n_len, n_heads, d_head), dtype=jnp.float32)
            v32 = jnp.ones((b_sz, n_len, n_len, n_heads, d_head), dtype=jnp.float32)
            bias32 = jnp.ones((b_sz, 1, n_heads, n_len, n_len), dtype=jnp.float32)
            cfg_tile = ChunkedAttentionConfig(query_chunk_size=8, key_chunk_size=8)
            jaxpr_chunked = jax.make_jaxpr(
                lambda qq, kk, vv, bb: chunked_dot_product_attention(
                    (qq, kk, vv), bias=bb, config=cfg_tile
                )
            )(q32, k32, v32, bias32)
            cubic_bias_size = b_sz * n_len * n_heads * n_len * n_len
            max_out_size = max(
                (
                    v_.aval.size
                    for eqn in jaxpr_chunked.eqns
                    for v_ in eqn.outvars
                    if hasattr(v_.aval, "size")
                ),
                default=0,
            )
            assert max_out_size < cubic_bias_size

            # Verify cuDNN factored-axis dispatch peels via lax.map (not vmap) so each slice sees (1, H, N, N).
            seen_bias_shapes: list[tuple[int, ...]] = []
            orig_dpa = jax.nn.dot_product_attention

            def _fake_cudnn(qq, kk, vv, *, bias=None, mask=None, implementation=None, **kw):
                assert implementation == "cudnn"
                if bias is not None:
                    seen_bias_shapes.append(tuple(bias.shape))
                return orig_dpa(qq, kk, vv, bias=bias, mask=mask, implementation="xla", **kw)

            monkeypatch = pytest.MonkeyPatch()
            try:
                monkeypatch.setattr(jax.nn, "dot_product_attention", _fake_cudnn)
                q_bf = q32.astype(jnp.bfloat16)
                k_bf = k32.astype(jnp.bfloat16)
                v_bf = v32.astype(jnp.bfloat16)
                b_bf = bias32.astype(jnp.bfloat16)
                out_cudnn = _dispatch_cudnn_attention((q_bf, k_bf, v_bf), b_bf, None, kwargs={})
                assert out_cudnn.shape == q_bf.shape
                assert seen_bias_shapes == [(1, n_heads, n_len, n_len)]
            finally:
                monkeypatch.undo()

    def test_strict_bfloat16_keeps_operands_narrow_and_accumulates_in_float32(self) -> None:
        """Strict-mode bfloat16 keeps Q/K/V in bfloat16 and accumulates dot_general in float32.

        This is the portable path's property: on a GPU the same call selects the fused cuDNN
        kernel, which has no dot_general, so the trace is pinned to the CPU device.
        """
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            q_bf_check = jnp.ones((2, 6, 6, 4, 8), dtype=jnp.bfloat16)
            b_bf_check = jnp.ones((2, 1, 4, 6, 6), dtype=jnp.bfloat16)
            with jax.default_device(jax.devices("cpu")[0]):
                bf_dots = _dot_general_equations(
                    lambda qq, kk, vv, bb: flash_dot_product_attention(
                        qq, kk, vv, bias=bb, deterministic=True
                    ),
                    q_bf_check,
                    q_bf_check,
                    q_bf_check,
                    b_bf_check,
                )
            dot_input_dtypes = [
                (eqn.invars[0].aval.dtype, eqn.invars[1].aval.dtype, eqn.outvars[0].aval.dtype)
                for eqn in bf_dots
            ]
            assert len(dot_input_dtypes) == 2
            assert all(
                lhs == jnp.bfloat16 and rhs == jnp.bfloat16 and out == jnp.float32
                for lhs, rhs, out in dot_input_dtypes
            )

    def test_cudnn_dispatch_passes_one_bias_slice_per_outer_batch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify cuDNN dispatch passes a ``(1, H, N, N)`` bias slice per outer batch element.

        Checks only the bias shape handed by artifex to ``jax.nn.dot_product_attention`` for
        ``B=(1,)``, ``B=(1, 2)``, and ``B=(2,)``; it does not check temporary memory allocated
        inside the compiled cuDNN kernel (tracked separately via ``memory_analysis()`` in #186).
        """
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            orig_dpa = jax.nn.dot_product_attention
            for outer_b in ((1,), (1, 2), (2,)):
                seen_shapes: list[tuple[int, ...]] = []

                def _fake_cudnn(qq, kk, vv, *, bias=None, mask=None, implementation=None, **kw):
                    assert implementation == "cudnn"
                    if bias is not None:
                        seen_shapes.append(tuple(bias.shape))
                    # Simulate cuDNN on CPU in float32 to avoid jaxlib 0.12.1 XLA:CPU LLVM
                    # v8bf16 VBROADCAST codegen crashes inside lax.map for N=6.
                    out_f32 = orig_dpa(
                        qq.astype(jnp.float32),
                        kk.astype(jnp.float32),
                        vv.astype(jnp.float32),
                        bias=None if bias is None else bias.astype(jnp.float32),
                        mask=mask,
                        implementation="xla",
                        **kw,
                    )
                    return out_f32.astype(qq.dtype)

                monkeypatch.setattr(jax.nn, "dot_product_attention", _fake_cudnn)
                q_bf = jnp.ones((*outer_b, 6, 6, 4, 8), dtype=jnp.bfloat16)
                b_bf = jnp.ones((*outer_b, 1, 4, 6, 6), dtype=jnp.bfloat16)
                out_c = _dispatch_cudnn_attention((q_bf, q_bf, q_bf), b_bf, None, kwargs={})
                assert out_c.shape == q_bf.shape
                assert seen_shapes == [(1, 4, 6, 6)]
                monkeypatch.undo()

    def test_unit_and_nested_outer_batches_match_float64_reference_with_gradients(self) -> None:
        """Unit and nested outer batches match float64 forward and eager/jit gradient references."""

        def _dense_ref_f64(
            qq: jax.Array,
            kk: jax.Array,
            vv: jax.Array,
            bb: jax.Array,
            mm: jax.Array,
        ) -> jax.Array:
            scale = jnp.asarray(1.0 / (qq.shape[-1] ** 0.5), dtype=jnp.float64)
            logits = (
                jnp.einsum(
                    "...qhd,...khd->...hqk", qq * scale, kk, precision=jax.lax.Precision.HIGHEST
                )
                + bb
            )
            # Use finite mask sentinel so the reference stays clean under jax.debug_infs(True).
            neg_large = jnp.asarray(-0.7 * float(jnp.finfo(jnp.float64).max), dtype=jnp.float64)
            masked_logits = jnp.where(mm, logits, neg_large)
            shifted = masked_logits - jnp.max(masked_logits, axis=-1, keepdims=True)
            exp_scores = jnp.where(mm, jnp.exp(shifted), jnp.asarray(0.0, dtype=jnp.float64))
            denom = jnp.sum(exp_scores, axis=-1, keepdims=True)
            safe_denom = jnp.where(
                denom > jnp.asarray(0.0, dtype=jnp.float64),
                denom,
                jnp.asarray(1.0, dtype=jnp.float64),
            )
            weights = exp_scores / safe_denom
            return jnp.einsum(
                "...hqk,...khd->...qhd", weights, vv, precision=jax.lax.Precision.HIGHEST
            )

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            keys = jax.random.split(jax.random.key(2026), 4)
            for outer_b in ((1,), (1, 2), (1, 1)):
                batch_shape = (*outer_b, 3) if outer_b != (1, 1) else (1, 1)
                q64 = jax.random.normal(keys[0], (*batch_shape, 3, 2, 4), dtype=jnp.float64)
                k64 = jax.random.normal(keys[1], (*batch_shape, 3, 2, 4), dtype=jnp.float64)
                v64 = jax.random.normal(keys[2], (*batch_shape, 3, 2, 4), dtype=jnp.float64)
                b_shape = (*outer_b, 1, 2, 3, 3) if outer_b != (1, 1) else (1, 1, 2, 3, 3)
                b64 = jax.random.normal(keys[3], b_shape, dtype=jnp.float64)
                m_bool = jnp.ones((*batch_shape, 1, 1, 3), dtype=bool)
                m_bool = m_bool.at[..., -1].set(False)

                ref_out = _dense_ref_f64(q64, k64, v64, b64, m_bool)
                kappa = mixed_condition_number(
                    lambda qq, kk, vv, bb: _dense_ref_f64(qq, kk, vv, bb, m_bool),
                    q64,
                    k64,
                    v64,
                    b64,
                )
                ref_grad = jax.grad(
                    lambda qq, kk, vv, bb: jnp.sum(_dense_ref_f64(qq, kk, vv, bb, m_bool) ** 2),
                    argnums=(0, 1, 2, 3),
                )(q64, k64, v64, b64)
                grad_kappas = tuple(
                    mixed_condition_number(
                        lambda qq, kk, vv, bb, idx=i: jax.grad(
                            lambda q_, k_, v_, b_: jnp.sum(
                                _dense_ref_f64(q_, k_, v_, b_, m_bool) ** 2
                            ),
                            argnums=idx,
                        )(qq, kk, vv, bb),
                        q64,
                        k64,
                        v64,
                        b64,
                    )
                    for i in range(4)
                )

                for dt in (jnp.float32, jnp.float64, jnp.bfloat16):
                    qd, kd, vd, bd = (
                        q64.astype(dt),
                        k64.astype(dt),
                        v64.astype(dt),
                        b64.astype(dt),
                    )
                    out_flash = flash_dot_product_attention(
                        qd,
                        kd,
                        vd,
                        bias=bd,
                        mask=m_bool,
                        deterministic=True,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                    out_chunk = chunked_dot_product_attention(
                        (qd, kd, vd),
                        bias=bd,
                        mask=m_bool,
                        config=ChunkedAttentionConfig(
                            precision=jax.lax.Precision.HIGHEST,
                            query_chunk_size=2,
                            key_chunk_size=2,
                        ),
                    )
                    assert out_flash.dtype == dt
                    assert out_chunk.dtype == dt
                    assert_forward_error(
                        out_flash,
                        ref_out,
                        condition=kappa,
                        what=f"flash_dot_product_attention outer_b={outer_b} dtype={dt}",
                    )
                    assert_forward_error(
                        out_chunk,
                        ref_out,
                        condition=kappa,
                        what=f"chunked_dot_product_attention outer_b={outer_b} dtype={dt}",
                    )

                    def _loss(
                        qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array
                    ) -> jax.Array:
                        y = flash_dot_product_attention(
                            qq,
                            kk,
                            vv,
                            bias=bb,
                            mask=m_bool,
                            deterministic=True,
                            precision=jax.lax.Precision.HIGHEST,
                        )
                        return jnp.sum(y * y)

                    g_eager = jax.grad(_loss, argnums=(0, 1, 2, 3))(qd, kd, vd, bd)
                    g_jit = jax.jit(jax.grad(_loss, argnums=(0, 1, 2, 3)))(qd, kd, vd, bd)
                    for mode_name, g_cand in (("eager", g_eager), ("jit", g_jit)):
                        for arg_i, (gc, gr, gk) in enumerate(
                            zip(g_cand, ref_grad, grad_kappas, strict=True)
                        ):
                            assert gc.dtype == dt
                            assert_forward_error(
                                gc,
                                gr,
                                condition=gk,
                                what=(
                                    f"flash_dot_product_attention {mode_name} grad[{arg_i}]"
                                    f" outer_b={outer_b} dtype={dt}"
                                ),
                            )

    def test_flash_mha_strict_mixed_dtype_promotion(self) -> None:
        """FlashMultiHeadAttention promotes mixed input/param dtypes safely under strict mode."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            cases = (
                (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, False),
                (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, True),
                (jnp.float64, jnp.float64, jnp.float64, False),
                (jnp.float64, jnp.float64, jnp.float64, True),
                (jnp.float64, None, jnp.float64, True),
            )
            for input_dt, cfg_dt, expected_dt, normalize_qk in cases:
                mha = FlashMultiHeadAttention(
                    num_heads=4,
                    in_features=16,
                    dtype=cfg_dt,
                    param_dtype=jnp.float32,
                    normalize_qk=normalize_qk,
                    decode=False,
                    rngs=nnx.Rngs(7),
                )
                x = jax.random.normal(jax.random.key(8), (2, 6, 16), dtype=input_dt)
                y_eager = mha(x, deterministic=True)
                y_jit = nnx.jit(lambda mod, inp: mod(inp, deterministic=True))(mha, x)
                assert y_eager.dtype == expected_dt
                assert y_jit.dtype == expected_dt
                assert bool(jnp.all(jnp.isfinite(y_eager)))
                assert bool(jnp.all(jnp.isfinite(y_jit)))

                grads = nnx.grad(lambda mod, inp: jnp.sum(mod(inp, deterministic=True) ** 2))(
                    mha, x
                )
                assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grads))

        # Unpeeled bfloat16 sow_weights stays bfloat16 on CPU, matching nnx.MultiHeadAttention.
        mha_sow = FlashMultiHeadAttention(
            num_heads=4,
            in_features=16,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            decode=False,
            rngs=nnx.Rngs(9),
        )
        x_bf = jax.random.normal(jax.random.key(10), (2, 6, 16), dtype=jnp.bfloat16)
        _ = mha_sow(x_bf, deterministic=True, sow_weights=True)
        intermediates = nnx.pop(mha_sow, nnx.Intermediate)
        sown_leaves = jax.tree.leaves(intermediates)
        assert sown_leaves
        assert all(leaf.dtype == jnp.bfloat16 for leaf in sown_leaves)

    def test_strict_narrow_gqa_stateful_and_masked_bias(self) -> None:
        """GQA, stateful float16 dropout/sow, masked non-finite bias, and normalize_qk strictness."""
        from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

        def _gqa_ref_f64(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            bias: jax.Array | None = None,
            mask: jax.Array | None = None,
        ) -> jax.Array:
            repeats = q.shape[-2] // k.shape[-2]
            k_rep = jnp.repeat(k, repeats, axis=-2)
            v_rep = jnp.repeat(v, repeats, axis=-2)
            scale = 1.0 / jnp.sqrt(jnp.asarray(q.shape[-1], dtype=jnp.float64))
            logits = jnp.einsum("...qhd,...khd->...hqk", q * scale, k_rep)
            if bias is not None:
                logits = logits + bias
            if mask is not None:
                logits = jnp.where(mask, logits, -1e30)
            weights = jax.nn.softmax(logits, axis=-1)
            if mask is not None:
                weights = jnp.where(mask, weights, 0.0)
            return jnp.einsum("...hqk,...khd->...qhd", weights, v_rep)

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            keys = jax.random.split(jax.random.key(404), 4)
            q64 = jax.random.normal(keys[0], (2, 5, 4, 8), dtype=jnp.float64)
            k64 = jax.random.normal(keys[1], (2, 5, 2, 8), dtype=jnp.float64)
            v64 = jax.random.normal(keys[2], (2, 5, 2, 8), dtype=jnp.float64)
            b64 = jax.random.normal(keys[3], (2, 1, 5, 5), dtype=jnp.float64)
            m_bool = jnp.ones((2, 1, 5, 5), dtype=bool).at[..., -1].set(False)

            ref_out = _gqa_ref_f64(q64, k64, v64, b64, m_bool)
            kappa = mixed_condition_number(
                lambda qq, kk, vv, bb: _gqa_ref_f64(qq, kk, vv, bb, m_bool),
                q64,
                k64,
                v64,
                b64,
            )
            ref_grad = jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(_gqa_ref_f64(qq, kk, vv, bb, m_bool) ** 2),
                argnums=(0, 1, 2, 3),
            )(q64, k64, v64, b64)
            grad_kappas = tuple(
                mixed_condition_number(
                    lambda qq, kk, vv, bb, idx=i: jax.grad(
                        lambda q_, k_, v_, b_: jnp.sum(_gqa_ref_f64(q_, k_, v_, b_, m_bool) ** 2),
                        argnums=idx,
                    )(qq, kk, vv, bb),
                    q64,
                    k64,
                    v64,
                    b64,
                )
                for i in range(4)
            )

            for dt in (jnp.bfloat16, jnp.float16):
                qd, kd, vd, bd = q64.astype(dt), k64.astype(dt), v64.astype(dt), b64.astype(dt)
                out = flash_dot_product_attention(
                    qd,
                    kd,
                    vd,
                    bias=bd,
                    mask=m_bool,
                    deterministic=True,
                    precision=jax.lax.Precision.HIGHEST,
                )
                assert out.dtype == dt
                assert_forward_error(out, ref_out, condition=kappa, what=f"gqa forward dtype={dt}")

                def _gqa_loss(
                    qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array
                ) -> jax.Array:
                    y = flash_dot_product_attention(
                        qq,
                        kk,
                        vv,
                        bias=bb,
                        mask=m_bool,
                        deterministic=True,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                    return jnp.sum(y * y)

                for mode_name, g_cand in (
                    ("eager", jax.grad(_gqa_loss, argnums=(0, 1, 2, 3))(qd, kd, vd, bd)),
                    ("jit", jax.jit(jax.grad(_gqa_loss, argnums=(0, 1, 2, 3)))(qd, kd, vd, bd)),
                ):
                    for arg_i, (gc, gr, gk) in enumerate(
                        zip(g_cand, ref_grad, grad_kappas, strict=True)
                    ):
                        assert gc.dtype == dt
                        assert_forward_error(
                            gc,
                            gr,
                            condition=gk,
                            what=f"gqa {mode_name} grad[{arg_i}] dtype={dt}",
                        )

            # Masked-out non-finite bias values do not poison eager forward or gradients.
            q_bf = q64.astype(jnp.bfloat16)
            k_bf = k64.astype(jnp.bfloat16)
            v_bf = v64.astype(jnp.bfloat16)
            with jax.debug_nans(False):
                b_poison = jnp.where(
                    m_bool, b64.astype(jnp.bfloat16), jnp.asarray(jnp.nan, dtype=jnp.bfloat16)
                )
            out_poison = flash_dot_product_attention(
                q_bf,
                k_bf,
                v_bf,
                bias=b_poison,
                mask=m_bool,
                deterministic=True,
                precision=jax.lax.Precision.HIGHEST,
            )
            assert_forward_error(
                out_poison, ref_out, condition=kappa, what="gqa masked-nan bias forward"
            )
            grad_poison = jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(
                    flash_dot_product_attention(
                        qq,
                        kk,
                        vv,
                        bias=bb,
                        mask=m_bool,
                        deterministic=True,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                    ** 2
                ),
                argnums=(0, 1, 2, 3),
            )(q_bf, k_bf, v_bf, b_poison)
            for arg_i, (gc, gr, gk) in enumerate(
                zip(grad_poison, ref_grad, grad_kappas, strict=True)
            ):
                assert_forward_error(
                    gc, gr, condition=gk, what=f"gqa masked-nan bias grad[{arg_i}]"
                )

            # Float16 with large logits (>= 16), mask, live dropout, and sow_weights avoids
            # float16 softmax overflow under debug_infs(True) and sows float16 weights.
            q_big = (q64 + 4.0).astype(jnp.float16)
            k_big = (k64 + 4.0).astype(jnp.float16)
            v_f16 = v64.astype(jnp.float16)
            sow_holder = FlashMultiHeadAttention(
                num_heads=4,
                in_features=16,
                dtype=jnp.float16,
                param_dtype=jnp.float16,
                decode=False,
                rngs=nnx.Rngs(11),
            )
            out_f16 = flash_dot_product_attention(
                q_big,
                k_big,
                v_f16,
                mask=m_bool,
                dropout_rate=0.1,
                dropout_rng=jax.random.key(12),
                deterministic=False,
                module=sow_holder,
            )
            assert out_f16.dtype == jnp.float16
            assert bool(jnp.all(jnp.isfinite(out_f16)))
            sown = jax.tree.leaves(nnx.pop(sow_holder, nnx.Intermediate))
            assert sown
            assert all(leaf.dtype == jnp.float16 for leaf in sown)

            with pytest.raises(ValueError, match="dropout_rate must be in the range"):
                flash_dot_product_attention(q_bf, k_bf, v_bf, dropout_rate=1.0, deterministic=True)
            with pytest.raises(ValueError, match="dropout_rng is required"):
                flash_dot_product_attention(q_bf, k_bf, v_bf, dropout_rate=0.1, deterministic=False)

            # FlashMultiHeadAttention(normalize_qk=True) keeps strict promotion active for
            # Q/K/V projections, attention_fn, and output projection — scoping standard
            # promotion solely inside StrictLayerNorm.
            observed_stages: list[tuple[str, str]] = []

            def _record_qkv_promote(
                arrs: tuple[jax.Array, ...], dtype: object = None
            ) -> tuple[jax.Array, ...]:
                observed_stages.append(("qkv", str(jax.config.jax_numpy_dtype_promotion)))
                from substrax.math import promote_dtype

                return promote_dtype(arrs, dtype=dtype)

            def _record_out_promote(
                arrs: tuple[jax.Array, ...], dtype: object = None
            ) -> tuple[jax.Array, ...]:
                observed_stages.append(("out", str(jax.config.jax_numpy_dtype_promotion)))
                from substrax.math import promote_dtype

                return promote_dtype(arrs, dtype=dtype)

            def _record_attn(
                query: jax.Array,
                key: jax.Array,
                value: jax.Array,
                *args: object,
                **kwargs: object,
            ) -> jax.Array:
                observed_stages.append(("attn", str(jax.config.jax_numpy_dtype_promotion)))
                return flash_dot_product_attention(query, key, value, *args, **kwargs)

            mha_norm = FlashMultiHeadAttention(
                num_heads=4,
                in_features=16,
                dtype=jnp.bfloat16,
                param_dtype=jnp.float32,
                normalize_qk=True,
                decode=False,
                qkv_promote_dtype=_record_qkv_promote,
                out_promote_dtype=_record_out_promote,
                attention_fn=_record_attn,
                rngs=nnx.Rngs(13),
            )
            out_norm = mha_norm(
                jax.random.normal(jax.random.key(14), (2, 5, 16), dtype=jnp.bfloat16),
                deterministic=True,
            )
            assert out_norm.dtype == jnp.bfloat16
            assert observed_stages == [
                ("qkv", "strict"),
                ("qkv", "strict"),
                ("qkv", "strict"),
                ("attn", "strict"),
                ("out", "strict"),
            ]


def test_masked_nan_bias_never_reaches_the_cudnn_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Masked NaN bias entries are zeroed before reaching jax.nn.dot_product_attention (cudnn)."""
    from artifex.generative_models.core.layers.flash_attention import _dispatch_cudnn_attention

    seen: list[tuple[jax.Array | None, jax.Array | None]] = []
    original = jax.nn.dot_product_attention

    def capture(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        *,
        bias: jax.Array | None = None,
        mask: jax.Array | None = None,
        implementation: str | None = None,
        **kw: object,
    ) -> jax.Array:
        del implementation
        seen.append((bias, mask))
        return original(q, k, v, bias=bias, mask=mask, implementation="xla", **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(jax.nn, "dot_product_attention", capture)
    q = jnp.ones((2, 8, 2, 16), jnp.bfloat16)
    # Bias broadcasts over batch (1, 2, 8, 8) with NaN at key 7; row 1 masks key 7, row 0 leaves it live.
    bias = jnp.zeros((1, 2, 8, 8), jnp.bfloat16).at[0, 0, 0, 7].set(jnp.nan)
    mask = jnp.ones((2, 1, 8, 8), dtype=bool).at[1, :, :, 7].set(False)
    _dispatch_cudnn_attention((q, q, q), bias, mask, kwargs={})
    assert len(seen) == 1
    b_sent, m_sent = seen[0]
    assert b_sent is not None and m_sent is not None
    assert not bool(jnp.isnan(jnp.where(m_sent, jnp.zeros((), b_sent.dtype), b_sent)).any())
    # Live NaN in unmasked row 0 still propagates.
    assert bool(jnp.isnan(b_sent[0, 0, 0, 7]))


@pytest.mark.accelerator(kind="gpu")
def test_masked_nan_bias_matches_a_zero_bias_on_cudnn() -> None:
    """On CUDA cuDNN, masked NaN bias matches clean zero bias exactly under jit, vmap, grad, jvp, scan."""
    q = jnp.ones((1, 8, 2, 16), jnp.bfloat16)
    mask = jnp.ones((1, 1, 8, 8), dtype=bool).at[:, :, :, -1].set(False)
    clean = jnp.zeros((1, 2, 8, 8), jnp.bfloat16)
    poisoned = clean.at[:, :, :, -1].set(jnp.nan)

    def run(bias: jax.Array) -> jax.Array:
        return flash_dot_product_attention(q, q, q, bias=bias, mask=mask, deterministic=True)

    out_poisoned = jax.jit(run)(poisoned)
    out_clean = jax.jit(run)(clean)
    assert jnp.array_equal(out_poisoned, out_clean)

    # Reverse-mode grad and forward-mode JVP both stay finite with zero gradient at masked entries.
    with jax.debug_nans(True):
        gq, gb = jax.jit(
            jax.grad(
                lambda qq, bb: jnp.sum(
                    flash_dot_product_attention(
                        qq, qq, qq, bias=bb, mask=mask, deterministic=True
                    ).astype(jnp.float32)
                    ** 2
                ),
                argnums=(0, 1),
            )
        )(q, poisoned)
    assert bool(jnp.isfinite(gq).all())
    assert bool(jnp.isfinite(gb).all())
    assert jnp.array_equal(gb[:, :, :, -1], jnp.zeros_like(gb[:, :, :, -1]))

    # vmap over leading batch and lax.scan over layers both match clean bias exactly.
    vmapped = jax.vmap(
        lambda bb: flash_dot_product_attention(q, q, q, bias=bb, mask=mask, deterministic=True)
    )(jnp.stack([poisoned, clean]))
    assert jnp.array_equal(vmapped[0], vmapped[1])

    def _scan_step(carry: jax.Array, bb: jax.Array) -> tuple[jax.Array, jax.Array]:
        nxt = flash_dot_product_attention(
            carry, carry, carry, bias=bb, mask=mask, deterministic=True
        )
        return nxt, nxt

    _, scanned = jax.lax.scan(_scan_step, q, jnp.stack([poisoned, poisoned]))
    assert bool(jnp.isfinite(scanned).all())


@pytest.mark.parametrize(
    ("path", "dtype"),
    [
        ("chunked", jnp.float32),
        ("chunked", jnp.bfloat16),
        ("flash", jnp.float32),
        ("flash", jnp.bfloat16),
    ],
)
@pytest.mark.parametrize("use_causal_only", [False, True])
def test_masked_nonfinite_bias_matches_clean_bias_under_jit_grad_and_vmap(
    path: str,
    dtype: jnp.dtype,
    use_causal_only: bool,
) -> None:
    """Masked NaN bias matches random finite clean bias bitwise under jit, grad, and vmap.

    Outputs, Q/K/V gradients, and live bias-gradient entries are derived to match the random
    finite clean-bias reference bitwise because masked entries are discarded before softmax;
    bias gradients at masked entries are exact zero.
    """
    k1, k2, k3, k4 = jax.random.split(jax.random.key(31), 4)
    q = jax.random.normal(k1, (2, 8, 2, 16), dtype=dtype)
    k = jax.random.normal(k2, (2, 8, 2, 16), dtype=dtype)
    v = jax.random.normal(k3, (2, 8, 2, 16), dtype=dtype)

    clean_bias = jax.random.normal(k4, (2, 2, 8, 8), dtype=dtype)
    if use_causal_only:
        mask = None
        is_causal = True
        masked_positions = (jnp.arange(8)[None, :] > jnp.arange(8)[:, None])[None, None, :, :]
        poisoned_bias = jnp.where(
            masked_positions,
            jnp.asarray(jnp.nan, dtype=dtype),
            clean_bias,
        )
    else:
        mask = jnp.ones((2, 1, 8, 8), dtype=bool).at[:, :, :, -2:].set(False)
        is_causal = False
        masked_positions = ~jnp.broadcast_to(mask, clean_bias.shape)
        poisoned_bias = clean_bias.at[:, :, :, -2:].set(jnp.nan)
    live_positions = ~masked_positions

    def attn(qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array) -> jax.Array:
        if path == "chunked":
            return chunked_dot_product_attention(
                (qq, kk, vv),
                bias=bb,
                mask=mask,
                config=ChunkedAttentionConfig(
                    is_causal=is_causal,
                    query_chunk_size=4,
                    key_chunk_size=4,
                ),
            )
        return flash_dot_product_attention(
            qq,
            kk,
            vv,
            bias=bb,
            mask=mask,
            deterministic=True,
            is_causal=is_causal,
        )

    def loss_fn(qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array) -> jax.Array:
        out = attn(qq, kk, vv, bb)
        weights = jnp.linspace(0.1, 1.0, out.size, dtype=jnp.float32).reshape(out.shape)
        return jnp.sum(out.astype(jnp.float32) * weights)

    grad_fn = jax.grad(loss_fn, argnums=(0, 1, 2, 3))
    stacked_biases = jnp.stack([poisoned_bias, clean_bias])
    zero = jnp.zeros((), dtype=dtype)

    with jax.numpy_dtype_promotion("standard"), jax.debug_nans(True):
        ref_jit = jax.jit(attn)(q, k, v, clean_bias)
        out_jit = jax.jit(attn)(q, k, v, poisoned_bias)
        assert jnp.array_equal(out_jit, ref_jit)

        ref_gq_j, ref_gk_j, ref_gv_j, ref_gb_j = jax.jit(grad_fn)(q, k, v, clean_bias)
        gq_j, gk_j, gv_j, gb_j = jax.jit(grad_fn)(q, k, v, poisoned_bias)
        assert jnp.array_equal(gq_j, ref_gq_j)
        assert jnp.array_equal(gk_j, ref_gk_j)
        assert jnp.array_equal(gv_j, ref_gv_j)
        assert jnp.array_equal(
            jnp.where(live_positions, gb_j, zero),
            jnp.where(live_positions, ref_gb_j, zero),
        )
        assert jnp.array_equal(
            jnp.where(masked_positions, gb_j, zero),
            jnp.zeros_like(gb_j),
        )

        vmapped = jax.jit(jax.vmap(lambda bb: attn(q, k, v, bb)))(stacked_biases)
        assert jnp.array_equal(vmapped[0], vmapped[1])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_padding_masked_nonfinite_bias_matches_clean_bias_under_jit_grad_vmap(
    dtype: jnp.dtype,
) -> None:
    """Padding-masked NaN bias via key_value_seq_lengths matches clean bias under jit/grad/vmap."""
    k1, k2, k3, k4 = jax.random.split(jax.random.key(37), 4)
    q = jax.random.normal(k1, (2, 8, 2, 16), dtype=dtype)
    k = jax.random.normal(k2, (2, 8, 2, 16), dtype=dtype)
    v = jax.random.normal(k3, (2, 8, 2, 16), dtype=dtype)
    kv_lens = jnp.array([6, 5], dtype=jnp.int32)
    clean_bias = jax.random.normal(k4, (2, 2, 8, 8), dtype=dtype)
    valid_k = (jnp.arange(8)[None, :] < kv_lens[:, None])[:, None, None, :]
    poisoned_bias = jnp.where(valid_k, clean_bias, jnp.asarray(jnp.nan, dtype=dtype))
    stacked = jnp.stack([poisoned_bias, clean_bias])
    zero = jnp.zeros((), dtype=dtype)

    def run(qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array) -> jax.Array:
        return flash_dot_product_attention(
            qq,
            kk,
            vv,
            bias=bb,
            key_value_seq_lengths=kv_lens,
            deterministic=True,
        )

    def loss_fn(qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array) -> jax.Array:
        return jnp.sum(run(qq, kk, vv, bb).astype(jnp.float32) ** 2)

    grad_fn = jax.grad(loss_fn, argnums=(0, 1, 2, 3))
    with jax.numpy_dtype_promotion("standard"), jax.debug_nans(True):
        assert jnp.array_equal(
            jax.jit(run)(q, k, v, poisoned_bias), jax.jit(run)(q, k, v, clean_bias)
        )
        ref_gq, ref_gk, ref_gv, ref_gb = jax.jit(grad_fn)(q, k, v, clean_bias)
        gq, gk, gv, gb = jax.jit(grad_fn)(q, k, v, poisoned_bias)
        assert jnp.array_equal(gq, ref_gq)
        assert jnp.array_equal(gk, ref_gk)
        assert jnp.array_equal(gv, ref_gv)
        assert jnp.array_equal(
            jnp.where(valid_k, gb, zero),
            jnp.where(valid_k, ref_gb, zero),
        )
        assert jnp.array_equal(
            jnp.where(~valid_k, gb, zero),
            jnp.zeros_like(gb),
        )
        vmapped = jax.jit(jax.vmap(lambda bb: run(q, k, v, bb)))(stacked)
        assert jnp.array_equal(vmapped[0], vmapped[1])


def test_flash_to_chunked_odd_and_broadcast_bias_match_clean_bias_under_jit() -> None:
    """flash -> chunked, odd causal lengths, and broadcast biases match clean bias under jit."""
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(43), 5)
    q_odd = jax.random.normal(k1, (2, 7, 2, 16), dtype=jnp.bfloat16)
    k_odd = jax.random.normal(k2, (2, 7, 2, 16), dtype=jnp.bfloat16)
    v_odd = jax.random.normal(k3, (2, 7, 2, 16), dtype=jnp.bfloat16)
    upper7 = (jnp.arange(7)[None, :] > jnp.arange(7)[:, None])[None, None, :, :]
    b_odd_clean = jax.random.normal(k4, (2, 2, 7, 7), dtype=jnp.bfloat16)
    b_odd_nan = jnp.where(upper7, jnp.asarray(jnp.nan, dtype=jnp.bfloat16), b_odd_clean)

    q_even = jax.random.normal(k1, (2, 8, 2, 16), dtype=jnp.bfloat16)
    k_even = jax.random.normal(k2, (2, 8, 2, 16), dtype=jnp.bfloat16)
    v_even = jax.random.normal(k3, (2, 8, 2, 16), dtype=jnp.bfloat16)
    m_exp = jnp.ones((2, 1, 8, 8), dtype=bool).at[:, :, :, -1].set(False)
    b_bcast_clean = jax.random.normal(k5, (1, 1, 1, 8), dtype=jnp.bfloat16)
    b_bcast_nan = b_bcast_clean.at[:, :, :, -1].set(jnp.nan)

    with jax.numpy_dtype_promotion("standard"), jax.debug_nans(True):
        run_chunked = jax.jit(
            lambda bb: flash_dot_product_attention(
                q_even,
                k_even,
                v_even,
                bias=bb,
                mask=m_exp,
                deterministic=True,
                query_chunk_size=4,
                key_chunk_size=4,
            )
        )
        assert jnp.array_equal(run_chunked(b_bcast_nan), run_chunked(b_bcast_clean))

        run_odd = jax.jit(
            lambda bb: flash_dot_product_attention(
                q_odd, k_odd, v_odd, bias=bb, is_causal=True, deterministic=True
            )
        )
        assert jnp.array_equal(run_odd(b_odd_nan), run_odd(b_odd_clean))

        run_bcast = jax.jit(
            lambda bb: flash_dot_product_attention(
                q_even, k_even, v_even, bias=bb, mask=m_exp, deterministic=True
            )
        )
        assert jnp.array_equal(run_bcast(b_bcast_nan), run_bcast(b_bcast_clean))


def test_partially_live_broadcast_bias_isolates_masked_batch_slice() -> None:
    """A broadcast bias NaN masked in batch 0 and live in batch 1 does not poison batch 0.

    Guards the full-resolution ``jnp.where(m_c, b_c, 0)`` in ``_run_cudnn_attention_leaf``
    from #151: removing that guard turns batch 0's output and Q/K/V gradients into NaN on cuDNN.
    """
    k1, k2, k3, k4 = jax.random.split(jax.random.key(47), 4)
    q = jax.random.normal(k1, (2, 8, 2, 16), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (2, 8, 2, 16), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (2, 8, 2, 16), dtype=jnp.bfloat16)
    mask = jnp.ones((2, 1, 8, 8), dtype=bool).at[0, :, :, -1].set(False)
    clean_bias = jax.random.normal(k4, (1, 1, 8, 8), dtype=jnp.bfloat16)
    partial_bias = clean_bias.at[0, 0, :, -1].set(jnp.nan)

    def attn(qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array) -> jax.Array:
        return flash_dot_product_attention(qq, kk, vv, bias=bb, mask=mask, deterministic=True)

    with jax.numpy_dtype_promotion("standard"):
        ref_out = jax.jit(attn)(q, k, v, clean_bias)
        out = jax.jit(attn)(q, k, v, partial_bias)
        assert jnp.array_equal(out[0], ref_out[0])
        assert bool(jnp.isnan(out[1]).any())

        grad_b0 = jax.jit(
            jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(attn(qq, kk, vv, bb)[0].astype(jnp.float32) ** 2),
                argnums=(0, 1, 2),
            )
        )
        ref_gq, ref_gk, ref_gv = grad_b0(q, k, v, clean_bias)
        gq, gk, gv = grad_b0(q, k, v, partial_bias)
        assert jnp.array_equal(gq[0], ref_gq[0])
        assert jnp.array_equal(gk[0], ref_gk[0])
        assert jnp.array_equal(gv[0], ref_gv[0])


@pytest.mark.parametrize(
    ("route", "promotion", "dtype", "precision", "expected"),
    [
        ("chunked", "standard", jnp.float32, None, "flagged"),
        ("chunked", "strict", jnp.float32, None, "flagged"),
        ("chunked", "standard", jnp.bfloat16, None, "flagged"),
        ("chunked", "strict", jnp.bfloat16, None, "flagged"),
        ("chunked", "standard", jnp.float16, None, "flagged"),
        ("chunked", "strict", jnp.float16, None, "flagged"),
        ("flash", "standard", jnp.float32, None, "flagged"),
        ("flash", "strict", jnp.float32, None, "flagged"),
        ("flash", "standard", jnp.float32, jax.lax.Precision.HIGHEST, "flagged"),
        ("flash", "standard", jnp.bfloat16, None, "flagged"),
        ("flash", "strict", jnp.bfloat16, None, "quiet"),
        ("flash", "standard", jnp.bfloat16, jax.lax.Precision.HIGHEST, "quiet"),
        ("flash", "standard", jnp.float16, None, "flagged"),
        ("flash", "strict", jnp.float16, None, "quiet"),
        ("flash", "standard", jnp.float16, jax.lax.Precision.HIGHEST, "quiet"),
    ],
)
def test_eager_debug_nans_behavior_matches_documented_attention_paths(
    route: str,
    promotion: str,
    dtype: jnp.dtype,
    precision: jax.lax.Precision | None,
    expected: str,
) -> None:
    """Pin documented CPU eager ``jax.debug_nans(True)`` outcomes on masked NaN bias.

    Outcomes are stated explicitly in caller terms (route, promotion, dtype, precision)
    without querying ``select_attention_backend``. The GPU cuDNN quiet outcome is pinned
    separately in ``TestFusedBackendOnGpu.test_cudnn_eager_debug_nans_stays_quiet_on_masked_nonfinite_bias``.
    """
    with jax.default_device(jax.devices("cpu")[0]):
        k1, k2, k3, k4 = jax.random.split(jax.random.key(53), 4)
        q = jax.random.normal(k1, (2, 8, 2, 16), dtype=dtype)
        k = jax.random.normal(k2, (2, 8, 2, 16), dtype=dtype)
        v = jax.random.normal(k3, (2, 8, 2, 16), dtype=dtype)
        mask = jnp.ones((2, 1, 8, 8), dtype=bool).at[:, :, :, -2:].set(False)
        clean_bias = jax.random.normal(k4, (2, 2, 8, 8), dtype=dtype)
        poisoned_bias = clean_bias.at[:, :, :, -2:].set(jnp.nan)

        def _run(bb: jax.Array) -> jax.Array:
            if route == "chunked":
                return chunked_dot_product_attention(
                    (q, k, v),
                    bias=bb,
                    mask=mask,
                    config=ChunkedAttentionConfig(
                        precision=precision,
                        query_chunk_size=4,
                        key_chunk_size=4,
                    ),
                )
            return flash_dot_product_attention(
                q, k, v, bias=bb, mask=mask, deterministic=True, precision=precision
            )

        with jax.numpy_dtype_promotion(promotion):
            clean_out = _run(clean_bias)
            with jax.debug_nans(True):
                if expected == "quiet":
                    actual = _run(poisoned_bias)
                    assert bool(jnp.isfinite(actual).all())
                    assert jnp.array_equal(actual, clean_out)
                else:
                    with pytest.raises(FloatingPointError):
                        _run(poisoned_bias)


class TestAttentionBatchChunkSize:
    """Tests for caller-controlled batch subbatching via ``chunk_size`` (#186)."""

    @pytest.mark.parametrize("bad_value", [0, -1, -8])
    def test_non_positive_chunk_size_raises_value_error(self, bad_value: int) -> None:
        """Non-positive ``chunk_size`` is rejected via ``substrax.control_flow.check_batch_size``."""
        q = jnp.ones((4, 8, 2, 16), dtype=jnp.float32)
        with pytest.raises(ValueError):
            flash_dot_product_attention(q, q, q, deterministic=True, chunk_size=bad_value)
        with pytest.raises(ValueError):
            FlashMultiHeadAttention(
                num_heads=2, in_features=32, rngs=nnx.Rngs(0), chunk_size=bad_value
            )

    @pytest.mark.parametrize("bad_value", [True, False, 1.5, "4"])
    def test_non_integer_chunk_size_raises_type_error(self, bad_value: object) -> None:
        """Boolean and non-integer ``chunk_size`` raise ``TypeError``."""
        q = jnp.ones((4, 8, 2, 16), dtype=jnp.float32)
        with pytest.raises(TypeError, match="batch_size"):
            flash_dot_product_attention(
                q,
                q,
                q,
                deterministic=True,
                chunk_size=bad_value,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="batch_size"):
            FlashMultiHeadAttention(
                num_heads=2,
                in_features=32,
                rngs=nnx.Rngs(0),
                chunk_size=bad_value,  # type: ignore[arg-type]
            )

    def test_stateful_call_with_chunk_size_raises_value_error(self) -> None:
        """``chunk_size`` requires stateless attention (no live dropout or sown weights)."""
        q = jnp.ones((4, 8, 2, 16), dtype=jnp.float32)
        with pytest.raises(ValueError, match="stateless"):
            flash_dot_product_attention(
                q,
                q,
                q,
                dropout_rate=0.1,
                deterministic=False,
                dropout_rng=jax.random.key(0),
                chunk_size=2,
            )

    @pytest.mark.parametrize("outer_b", [(10,), (1, 10), (2, 10)])
    def test_cudnn_dispatch_chunks_batch_while_keeping_batch1_bias_whole(
        self,
        monkeypatch: pytest.MonkeyPatch,
        outer_b: tuple[int, ...],
    ) -> None:
        """cuDNN subbatching feeds chunk-sized slices and never expands batch-1 bias to full B."""
        orig_dpa = jax.nn.dot_product_attention
        seen_q_batches: list[int] = []
        seen_bias_batches: list[int] = []

        def _fake_cudnn(qq, kk, vv, *, bias=None, mask=None, implementation=None, **kw):
            assert implementation == "cudnn"
            seen_q_batches.append(int(qq.shape[0]))
            if bias is not None:
                seen_bias_batches.append(int(bias.shape[0]))
            out_f32 = orig_dpa(
                qq.astype(jnp.float32),
                kk.astype(jnp.float32),
                vv.astype(jnp.float32),
                bias=None if bias is None else bias.astype(jnp.float32),
                mask=mask,
                implementation="xla",
                **kw,
            )
            return out_f32.astype(qq.dtype)

        monkeypatch.setattr(jax.nn, "dot_product_attention", _fake_cudnn)
        k1, k2, k3, k4 = jax.random.split(jax.random.key(186), 4)
        q = jax.random.normal(k1, (*outer_b, 7, 4, 8), dtype=jnp.float32)
        k = jax.random.normal(k2, (*outer_b, 7, 4, 8), dtype=jnp.float32)
        v = jax.random.normal(k3, (*outer_b, 7, 4, 8), dtype=jnp.float32)
        bias_lead = (*outer_b[:-1], 1)
        bias = jax.random.normal(k4, (*bias_lead, 4, 7, 7), dtype=jnp.float32)
        mask = jnp.ones((*outer_b, 1, 1, 7), dtype=bool).at[..., -2:].set(False)

        ref = _dispatch_cudnn_attention(
            (q, k, v), bias, mask, kwargs={"scale": None, "is_causal": False}
        )
        seen_q_batches.clear()
        seen_bias_batches.clear()

        chunked = _dispatch_cudnn_attention(
            (q, k, v),
            bias,
            mask,
            kwargs={"scale": None, "is_causal": False},
            chunk_size=4,
        )
        assert chunked.shape == q.shape
        assert seen_q_batches and all(b == 1 for b in seen_q_batches)
        assert seen_bias_batches and all(b == 1 for b in seen_bias_batches)
        with jax.enable_x64(True):
            ref64 = flash_dot_product_attention(
                q.astype(jnp.float64),
                k.astype(jnp.float64),
                v.astype(jnp.float64),
                bias=bias.astype(jnp.float64),
                mask=mask,
                deterministic=True,
            )
            cond = mixed_condition_number(
                lambda x: flash_dot_product_attention(
                    x[0], x[1], x[2], bias=x[3], mask=mask, deterministic=True
                ),
                (
                    q.astype(jnp.float64),
                    k.astype(jnp.float64),
                    v.astype(jnp.float64),
                    bias.astype(jnp.float64),
                ),
            )
        assert_forward_error(chunked, ref64, condition=cond, what="cudnn chunked output")
        assert_forward_error(ref, ref64, condition=cond, what="cudnn unchunked output")

    @pytest.mark.parametrize("chunk_size", [1, 3, 4, 16])
    def test_chunk_size_matches_unchunked_and_float64_under_jit_vmap_grad_scan(
        self, chunk_size: int
    ) -> None:
        """``chunk_size`` matches ``chunk_size=None`` and float64 under jit, vmap, grad, scan."""
        k1, k2, k3, k4 = jax.random.split(jax.random.key(187), 4)
        q = jax.random.normal(k1, (7, 8, 2, 16), dtype=jnp.float32)
        k = jax.random.normal(k2, (7, 8, 2, 16), dtype=jnp.float32)
        v = jax.random.normal(k3, (7, 8, 2, 16), dtype=jnp.float32)
        bias = jax.random.normal(k4, (1, 2, 8, 8), dtype=jnp.float32)
        mask = jnp.ones((7, 1, 1, 8), dtype=bool).at[:, :, :, -2:].set(False)

        def _call(qq, kk, vv, bb, cs):
            return flash_dot_product_attention(
                qq, kk, vv, bias=bb, mask=mask, deterministic=True, chunk_size=cs
            )

        with jax.enable_x64(True):
            ref64 = flash_dot_product_attention(
                q.astype(jnp.float64),
                k.astype(jnp.float64),
                v.astype(jnp.float64),
                bias=bias.astype(jnp.float64),
                mask=mask,
                deterministic=True,
                chunk_size=None,
            )
            cond = mixed_condition_number(
                lambda x: flash_dot_product_attention(
                    x[0], x[1], x[2], bias=x[3], mask=mask, deterministic=True
                ),
                (
                    q.astype(jnp.float64),
                    k.astype(jnp.float64),
                    v.astype(jnp.float64),
                    bias.astype(jnp.float64),
                ),
            )

        unchunked = jax.jit(lambda qq, kk, vv, bb: _call(qq, kk, vv, bb, None))(q, k, v, bias)
        chunked_eager = _call(q, k, v, bias, chunk_size)
        chunked_jit = jax.jit(lambda qq, kk, vv, bb: _call(qq, kk, vv, bb, chunk_size))(
            q, k, v, bias
        )
        assert_forward_error(chunked_eager, ref64, condition=cond, what="chunked eager")
        assert_forward_error(chunked_jit, ref64, condition=cond, what="chunked jit")
        assert_forward_error(unchunked, ref64, condition=cond, what="unchunked jit")

        # grad w.r.t. (q, k, v, batch-1 bias)
        def _loss(qq, kk, vv, bb, cs):
            return jnp.sum(_call(qq, kk, vv, bb, cs))

        grads_un = jax.jit(jax.grad(_loss, argnums=(0, 1, 2, 3)), static_argnums=(4,))(
            q, k, v, bias, None
        )
        grads_ch = jax.jit(jax.grad(_loss, argnums=(0, 1, 2, 3)), static_argnums=(4,))(
            q, k, v, bias, chunk_size
        )
        with jax.enable_x64(True):
            grads_64 = jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(
                    flash_dot_product_attention(qq, kk, vv, bias=bb, mask=mask, deterministic=True)
                ),
                argnums=(0, 1, 2, 3),
            )(
                q.astype(jnp.float64),
                k.astype(jnp.float64),
                v.astype(jnp.float64),
                bias.astype(jnp.float64),
            )
            grad_cond = mixed_condition_number(
                lambda x: jax.grad(
                    lambda qq, kk, vv, bb: jnp.sum(
                        flash_dot_product_attention(
                            qq, kk, vv, bias=bb, mask=mask, deterministic=True
                        )
                    ),
                    argnums=(0, 1, 2, 3),
                )(x[0], x[1], x[2], x[3]),
                (
                    q.astype(jnp.float64),
                    k.astype(jnp.float64),
                    v.astype(jnp.float64),
                    bias.astype(jnp.float64),
                ),
            )
        assert_forward_error(grads_ch, grads_64, condition=grad_cond, what="chunked grads")
        assert_forward_error(grads_un, grads_64, condition=grad_cond, what="unchunked grads")

        # outer vmap over (2, 7, 8, 2, 16)
        q2 = jnp.stack([q, q * 0.5], axis=0)
        k2 = jnp.stack([k, k * 0.5], axis=0)
        v2 = jnp.stack([v, v * 0.5], axis=0)
        vmap_ch = jax.vmap(lambda qq, kk, vv: _call(qq, kk, vv, bias, chunk_size))(q2, k2, v2)
        with jax.enable_x64(True):
            ref64_2 = jax.vmap(
                lambda qq, kk, vv: flash_dot_product_attention(
                    qq, kk, vv, bias=bias.astype(jnp.float64), mask=mask, deterministic=True
                )
            )(q2.astype(jnp.float64), k2.astype(jnp.float64), v2.astype(jnp.float64))
        assert_forward_error(vmap_ch, ref64_2, condition=cond, what="chunked vmap")

        # lax.scan over 2 steps
        _, scan_ch = jax.lax.scan(
            lambda c, x: (c, _call(x, k, v, bias, chunk_size)), jnp.zeros(()), q2
        )
        with jax.enable_x64(True):
            _, ref64_scan = jax.lax.scan(
                lambda c, x: (
                    c,
                    flash_dot_product_attention(
                        x,
                        k.astype(jnp.float64),
                        v.astype(jnp.float64),
                        bias=bias.astype(jnp.float64),
                        mask=mask,
                        deterministic=True,
                    ),
                ),
                jnp.zeros((), dtype=jnp.float64),
                q2.astype(jnp.float64),
            )
        assert_forward_error(scan_ch, ref64_scan, condition=cond, what="chunked scan")

    def test_flash_mha_chunk_size_default_none_and_matches_unchunked(self) -> None:
        """``FlashMultiHeadAttention`` defaults ``chunk_size=None`` and forwards a positive size."""
        m_none = FlashMultiHeadAttention(
            num_heads=2, in_features=32, decode=False, rngs=nnx.Rngs(7)
        )
        m_chunk = FlashMultiHeadAttention(
            num_heads=2, in_features=32, decode=False, chunk_size=3, rngs=nnx.Rngs(7)
        )
        assert m_none.chunk_size is None
        assert m_chunk.chunk_size == 3
        x = jax.random.normal(jax.random.key(8), (7, 8, 32), dtype=jnp.float32)
        mask = jnp.ones((7, 1, 1, 8), dtype=bool).at[:, :, :, -2:].set(False)
        out_none = m_none(x, mask=mask, deterministic=True)
        out_chunk = m_chunk(x, mask=mask, deterministic=True)
        with jax.enable_x64(True):
            m64 = FlashMultiHeadAttention(
                num_heads=2,
                in_features=32,
                decode=False,
                dtype=jnp.float64,
                param_dtype=jnp.float64,
                rngs=nnx.Rngs(7),
            )
            nnx.update(m64, jax.tree.map(lambda a: a.astype(jnp.float64), nnx.state(m_none)))
            ref64 = m64(x.astype(jnp.float64), mask=mask, deterministic=True)
            cond = mixed_condition_number(
                lambda inp: m64(inp, mask=mask, deterministic=True), x.astype(jnp.float64)
            )
        assert_forward_error(out_chunk, ref64, condition=cond, what="FlashMHA chunked")
        assert_forward_error(out_none, ref64, condition=cond, what="FlashMHA unchunked")

    def test_chunk_size_with_sequence_lengths_matches_unchunked(self) -> None:
        """``chunk_size`` slices per-batch ``query_seq_lengths`` / ``key_value_seq_lengths``."""
        k1, k2, k3 = jax.random.split(jax.random.key(188), 3)
        q = jax.random.normal(k1, (7, 8, 2, 16), dtype=jnp.float32)
        k = jax.random.normal(k2, (7, 8, 2, 16), dtype=jnp.float32)
        v = jax.random.normal(k3, (7, 8, 2, 16), dtype=jnp.float32)
        lengths = jnp.asarray([4, 6, 8, 5, 7, 3, 8], dtype=jnp.int32)
        ref = flash_dot_product_attention(
            q,
            k,
            v,
            query_seq_lengths=lengths,
            key_value_seq_lengths=lengths,
            deterministic=True,
            chunk_size=None,
        )
        chunked = flash_dot_product_attention(
            q,
            k,
            v,
            query_seq_lengths=lengths,
            key_value_seq_lengths=lengths,
            deterministic=True,
            chunk_size=3,
        )
        with jax.enable_x64(True):
            ref64 = flash_dot_product_attention(
                q.astype(jnp.float64),
                k.astype(jnp.float64),
                v.astype(jnp.float64),
                query_seq_lengths=lengths,
                key_value_seq_lengths=lengths,
                deterministic=True,
            )
            cond = mixed_condition_number(
                lambda x: flash_dot_product_attention(
                    x[0],
                    x[1],
                    x[2],
                    query_seq_lengths=lengths,
                    key_value_seq_lengths=lengths,
                    deterministic=True,
                ),
                (q.astype(jnp.float64), k.astype(jnp.float64), v.astype(jnp.float64)),
            )
        assert_forward_error(chunked, ref64, condition=cond, what="seq_lengths chunked")
        assert_forward_error(ref, ref64, condition=cond, what="seq_lengths unchunked")

    def test_chunked_dot_product_attention_honors_chunk_size(self) -> None:
        """``chunked_dot_product_attention`` and tiled ``flash_dot_product_attention`` forward ``chunk_size``."""
        k1, k2, k3, k4 = jax.random.split(jax.random.key(189), 4)
        q = jax.random.normal(k1, (7, 16, 2, 16), dtype=jnp.float32)
        k = jax.random.normal(k2, (7, 16, 2, 16), dtype=jnp.float32)
        v = jax.random.normal(k3, (7, 16, 2, 16), dtype=jnp.float32)
        bias = jax.random.normal(k4, (1, 2, 16, 16), dtype=jnp.float32)
        mask = jnp.ones((7, 1, 1, 16), dtype=bool).at[:, :, :, -3:].set(False)
        cfg = ChunkedAttentionConfig(query_chunk_size=8, key_chunk_size=8)
        direct_unchunked = chunked_dot_product_attention(
            (q, k, v), bias=bias, mask=mask, config=cfg
        )
        direct_chunked = chunked_dot_product_attention(
            (q, k, v), bias=bias, mask=mask, config=cfg, chunk_size=3
        )
        via_flash = flash_dot_product_attention(
            q,
            k,
            v,
            bias=bias,
            mask=mask,
            deterministic=True,
            query_chunk_size=8,
            key_chunk_size=8,
            chunk_size=3,
        )
        with jax.enable_x64(True):
            ref64 = chunked_dot_product_attention(
                (q.astype(jnp.float64), k.astype(jnp.float64), v.astype(jnp.float64)),
                bias=bias.astype(jnp.float64),
                mask=mask,
                config=cfg,
            )
            cond = mixed_condition_number(
                lambda x: chunked_dot_product_attention(
                    (x[0], x[1], x[2]), bias=x[3], mask=mask, config=cfg
                ),
                (
                    q.astype(jnp.float64),
                    k.astype(jnp.float64),
                    v.astype(jnp.float64),
                    bias.astype(jnp.float64),
                ),
            )
        assert_forward_error(direct_unchunked, ref64, condition=cond, what="tiled unchunked")
        assert_forward_error(direct_chunked, ref64, condition=cond, what="tiled chunked")
        assert_forward_error(via_flash, ref64, condition=cond, what="flash->tiled chunked")

    @pytest.mark.accelerator(kind="gpu")
    @pytest.mark.parametrize("outer_b", [(128,), (1, 128), (2, 128)])
    def test_cudnn_compiled_temp_memory_stays_below_cubic_sum_with_chunk_size(
        self, outer_b: tuple[int, ...]
    ) -> None:
        """With ``chunk_size=4``, cuDNN compiled temp stays strictly below ``B*H*T*S*2`` bytes."""
        n, h, d = 128, 4, 32
        k1, k2, k3, k4 = jax.random.split(jax.random.key(1860), 4)
        q = jax.random.normal(k1, (*outer_b, n, h, d), dtype=jnp.bfloat16)
        k = jax.random.normal(k2, (*outer_b, n, h, d), dtype=jnp.bfloat16)
        v = jax.random.normal(k3, (*outer_b, n, h, d), dtype=jnp.bfloat16)
        bias_lead = (*outer_b[:-1], 1)
        bias = jax.random.normal(k4, (*bias_lead, h, n, n), dtype=jnp.bfloat16)
        mask = jnp.ones((*outer_b, 1, 1, n), dtype=bool).at[..., -4:].set(False)
        total_b = 1
        for dim in outer_b:
            total_b *= dim
        cubic_bytes = total_b * h * n * n * 2

        def _run(qq, kk, vv, bb, cs):
            return flash_dot_product_attention(
                qq,
                kk,
                vv,
                bias=bb,
                mask=mask,
                deterministic=True,
                score_matrix_budget_bytes=0,
                chunk_size=cs,
            )

        fn_un = jax.jit(lambda qq, kk, vv, bb: _run(qq, kk, vv, bb, None))
        fn_ch = jax.jit(lambda qq, kk, vv, bb: _run(qq, kk, vv, bb, 4))
        temp_un = fn_un.lower(q, k, v, bias).compile().memory_analysis().temp_size_in_bytes
        temp_ch = fn_ch.lower(q, k, v, bias).compile().memory_analysis().temp_size_in_bytes
        # Positive control: unchunked cuDNN allocates the full B*H*T*S bias+mask sum.
        assert temp_un >= cubic_bytes
        assert temp_ch < cubic_bytes

        vg_un = jax.jit(
            jax.value_and_grad(
                lambda qq, kk, vv, bb: jnp.sum(_run(qq, kk, vv, bb, None).astype(jnp.float32)),
                argnums=(0, 1, 2, 3),
            )
        )
        vg_ch = jax.jit(
            jax.value_and_grad(
                lambda qq, kk, vv, bb: jnp.sum(_run(qq, kk, vv, bb, 4).astype(jnp.float32)),
                argnums=(0, 1, 2, 3),
            )
        )
        temp_vg_un = vg_un.lower(q, k, v, bias).compile().memory_analysis().temp_size_in_bytes
        temp_vg_ch = vg_ch.lower(q, k, v, bias).compile().memory_analysis().temp_size_in_bytes
        assert temp_vg_ch < temp_vg_un
        if len(outer_b) == 1 or outer_b[0] == 1:
            assert temp_vg_ch < cubic_bytes

        out_un = fn_un(q, k, v, bias)
        out_ch = fn_ch(q, k, v, bias)
        assert jnp.array_equal(out_ch, out_un)

    def test_bfloat16_shared_bias_grad_accumulates_in_float32(self) -> None:
        """Chunked bfloat16 shared-bias gradient accumulates in float32 without stagnation.

        With 512 chunks of size 4 (outer batch 2048) and a consistent-sign value ramp,
        sequential bfloat16 carry accumulation stagnates (forward error ratio > 30), while
        promoting the shared batch-1 bias to float32 before ``map_in_chunks`` keeps the
        chunked gradient within the LAPACK forward-error bound against a float64 reference.
        """
        outer_b, seq_len, num_heads, head_dim = 2048, 4, 1, 4
        k1, k2, k3, k4 = jax.random.split(jax.random.key(1861), 4)
        q = (0.2 * jax.random.normal(k1, (outer_b, seq_len, num_heads, head_dim))).astype(
            jnp.bfloat16
        )
        k = (0.2 * jax.random.normal(k2, (outer_b, seq_len, num_heads, head_dim))).astype(
            jnp.bfloat16
        )
        ramp = jnp.linspace(0.5, 2.0, seq_len, dtype=jnp.float32)[None, :, None, None]
        v = (ramp + 0.05 * jax.random.normal(k3, (outer_b, seq_len, num_heads, head_dim))).astype(
            jnp.bfloat16
        )
        bias = (0.1 * jax.random.normal(k4, (1, num_heads, seq_len, seq_len))).astype(jnp.bfloat16)
        mask = jnp.ones((outer_b, 1, 1, seq_len), dtype=bool)

        def _grad_bias(qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array, cs: int | None):
            return jax.grad(
                lambda b: jnp.sum(
                    flash_dot_product_attention(
                        qq,
                        kk,
                        vv,
                        bias=b,
                        mask=mask,
                        deterministic=True,
                        chunk_size=cs,
                    ).astype(jnp.float32)
                )
            )(bb)

        g_none = jax.jit(lambda qq, kk, vv, bb: _grad_bias(qq, kk, vv, bb, None))(q, k, v, bias)
        g_chunk4 = jax.jit(lambda qq, kk, vv, bb: _grad_bias(qq, kk, vv, bb, 4))(q, k, v, bias)
        assert g_none.dtype == jnp.bfloat16
        assert g_chunk4.dtype == jnp.bfloat16

        with jax.enable_x64(True):
            q64 = q.astype(jnp.float64)
            k64 = k.astype(jnp.float64)
            v64 = v.astype(jnp.float64)
            b64 = bias.astype(jnp.float64)

            def _grad_bias_64(
                inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> jax.Array:
                qq, kk, vv, bb = inputs
                return jax.grad(
                    lambda b: jnp.sum(
                        flash_dot_product_attention(
                            qq, kk, vv, bias=b, mask=mask, deterministic=True
                        )
                    )
                )(bb)

            g_ref64 = _grad_bias_64((q64, k64, v64, b64))
            cond = mixed_condition_number(_grad_bias_64, (q64, k64, v64, b64), batch_size=16)
            ref_norm = float(jnp.linalg.norm(g_ref64))
            err_none = float(jnp.linalg.norm(g_none.astype(jnp.float64) - g_ref64)) / ref_norm
            err_chunk4 = float(jnp.linalg.norm(g_chunk4.astype(jnp.float64) - g_ref64)) / ref_norm

        print(
            f"bf16 shared bias grad rel_l2 vs float64 (B={outer_b}, chunk_size=4, cond={cond:.3f}): "
            f"chunk_size=None -> {err_none:.6e}, chunk_size=4 -> {err_chunk4:.6e}"
        )
        assert_forward_error(g_none, g_ref64, condition=cond, what="unchunked bf16 bias grad")
        assert_forward_error(g_chunk4, g_ref64, condition=cond, what="chunked bf16 bias grad")

    @pytest.mark.parametrize("chunk_size", [1, 2, 4, 32])
    def test_bfloat16_identical_items_shared_bias_grad_is_exact_multiple(
        self, chunk_size: int
    ) -> None:
        """1024 identical batch items yield exactly 1024x the single-item bfloat16 bias grad.

        Because 1024 is a power of two, scaling a single-item bfloat16 gradient by 1024 is
        exact in bfloat16. Without float32 accumulation across chunks, sequential bfloat16
        carry summation stagnates and fails exact equality across all tested chunk sizes.
        """
        n_items, seq_len, num_heads, head_dim = 1024, 4, 1, 4
        k1, k2, k3, k4 = jax.random.split(jax.random.key(1862), 4)
        q1 = jax.random.normal(k1, (1, seq_len, num_heads, head_dim), dtype=jnp.bfloat16)
        k1_arr = jax.random.normal(k2, (1, seq_len, num_heads, head_dim), dtype=jnp.bfloat16)
        v1 = jax.random.normal(k3, (1, seq_len, num_heads, head_dim), dtype=jnp.bfloat16)
        bias = jax.random.normal(k4, (1, num_heads, seq_len, seq_len), dtype=jnp.bfloat16)
        mask1 = jnp.ones((1, 1, 1, seq_len), dtype=bool)

        q = jnp.broadcast_to(q1, (n_items, seq_len, num_heads, head_dim))
        k = jnp.broadcast_to(k1_arr, (n_items, seq_len, num_heads, head_dim))
        v = jnp.broadcast_to(v1, (n_items, seq_len, num_heads, head_dim))
        mask = jnp.broadcast_to(mask1, (n_items, 1, 1, seq_len))

        def _grad_bias(
            qq: jax.Array,
            kk: jax.Array,
            vv: jax.Array,
            bb: jax.Array,
            mm: jax.Array,
            cs: int | None,
        ) -> jax.Array:
            return jax.grad(
                lambda b: jnp.sum(
                    flash_dot_product_attention(
                        qq, kk, vv, bias=b, mask=mm, deterministic=True, chunk_size=cs
                    ).astype(jnp.float32)
                )
            )(bb)

        g_single = jax.jit(lambda bb: _grad_bias(q1, k1_arr, v1, bb, mask1, None))(bias)
        expected = (jnp.float32(n_items) * g_single.astype(jnp.float32)).astype(jnp.bfloat16)
        actual = jax.jit(lambda bb: _grad_bias(q, k, v, bb, mask, chunk_size))(bias)

        assert actual.dtype == jnp.bfloat16
        assert jnp.array_equal(actual, expected)

    def test_bfloat16_shared_bias_chunk_size_under_vmap_scan_jvp(self) -> None:
        """The bfloat16 float32-promoted shared-bias path composes under vmap, scan, and jvp."""
        outer_b, seq_len, num_heads, head_dim = 16, 4, 2, 8
        chunk_size = 4
        k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(1863), 5)
        q = jax.random.normal(k1, (2, outer_b, seq_len, num_heads, head_dim), dtype=jnp.bfloat16)
        k = jax.random.normal(k2, (2, outer_b, seq_len, num_heads, head_dim), dtype=jnp.bfloat16)
        v = jax.random.normal(k3, (2, outer_b, seq_len, num_heads, head_dim), dtype=jnp.bfloat16)
        bias = jax.random.normal(k4, (1, num_heads, seq_len, seq_len), dtype=jnp.bfloat16)
        tangent_bias = jax.random.normal(k5, (1, num_heads, seq_len, seq_len), dtype=jnp.bfloat16)
        mask = jnp.ones((outer_b, 1, 1, seq_len), dtype=bool).at[:, :, :, -1:].set(False)

        def _attn(
            qq: jax.Array, kk: jax.Array, vv: jax.Array, bb: jax.Array, cs: int | None
        ) -> jax.Array:
            return flash_dot_product_attention(
                qq, kk, vv, bias=bb, mask=mask, deterministic=True, chunk_size=cs
            )

        with jax.numpy_dtype_promotion("strict"):
            # 1. jax.vmap (forward + grad w.r.t. shared bfloat16 bias)
            vmap_out = jax.jit(jax.vmap(lambda qq, kk, vv: _attn(qq, kk, vv, bias, chunk_size)))(
                q, k, v
            )
            vmap_grad = jax.jit(
                jax.grad(
                    lambda bb: jnp.sum(
                        jax.vmap(lambda qq, kk, vv: _attn(qq, kk, vv, bb, chunk_size))(
                            q, k, v
                        ).astype(jnp.float32)
                    )
                )
            )(bias)

            # 2. jax.lax.scan (forward + grad w.r.t. shared bfloat16 bias)
            def _scan_run(bb: jax.Array) -> jax.Array:
                _, ys = jax.lax.scan(
                    lambda c, x: (c, _attn(x[0], x[1], x[2], bb, chunk_size)),
                    jnp.zeros((), dtype=jnp.bfloat16),
                    (q, k, v),
                )
                return ys

            scan_out = jax.jit(_scan_run)(bias)
            scan_grad = jax.jit(jax.grad(lambda bb: jnp.sum(_scan_run(bb).astype(jnp.float32))))(
                bias
            )

            # 3. jax.jvp (forward primal + tangent w.r.t. shared bfloat16 bias)
            jvp_primal, jvp_tangent = jax.jit(
                lambda bb, tb: jax.jvp(
                    lambda b: _attn(q[0], k[0], v[0], b, chunk_size), (bb,), (tb,)
                )
            )(bias, tangent_bias)

        assert vmap_out.dtype == jnp.bfloat16
        assert vmap_grad.dtype == jnp.bfloat16
        assert scan_out.dtype == jnp.bfloat16
        assert scan_grad.dtype == jnp.bfloat16
        assert jvp_primal.dtype == jnp.bfloat16
        assert jvp_tangent.dtype == jnp.bfloat16
        assert jnp.array_equal(vmap_out, scan_out)

        with jax.enable_x64(True):
            q64 = q.astype(jnp.float64)
            k64 = k.astype(jnp.float64)
            v64 = v.astype(jnp.float64)
            b64 = bias.astype(jnp.float64)
            tb64 = tangent_bias.astype(jnp.float64)

            def _vmap64(inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
                qq, kk, vv, bb = inputs
                return jax.vmap(lambda a, b, c: _attn(a, b, c, bb, None))(qq, kk, vv)

            def _vmap_grad64(
                inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> jax.Array:
                qq, kk, vv, bb = inputs
                return jax.grad(
                    lambda b_in: jnp.sum(
                        jax.vmap(lambda a, b, c: _attn(a, b, c, b_in, None))(qq, kk, vv)
                    )
                )(bb)

            def _jvp64(
                inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array]:
                qq, kk, vv, bb, tbb = inputs
                return jax.jvp(lambda b_in: _attn(qq, kk, vv, b_in, None), (bb,), (tbb,))

            ref_vmap = _vmap64((q64, k64, v64, b64))
            cond_vmap = mixed_condition_number(_vmap64, (q64, k64, v64, b64), batch_size=32)
            ref_vmap_grad = _vmap_grad64((q64, k64, v64, b64))
            cond_vmap_grad = mixed_condition_number(
                _vmap_grad64, (q64, k64, v64, b64), batch_size=32
            )
            ref_jvp_p, ref_jvp_t = _jvp64((q64[0], k64[0], v64[0], b64, tb64))
            cond_jvp = mixed_condition_number(
                _jvp64, (q64[0], k64[0], v64[0], b64, tb64), batch_size=32
            )

        assert_forward_error(vmap_out, ref_vmap, condition=cond_vmap, what="bf16 vmap out")
        assert_forward_error(scan_out, ref_vmap, condition=cond_vmap, what="bf16 scan out")
        assert_forward_error(
            vmap_grad, ref_vmap_grad, condition=cond_vmap_grad, what="bf16 vmap grad"
        )
        assert_forward_error(
            scan_grad, ref_vmap_grad, condition=cond_vmap_grad, what="bf16 scan grad"
        )
        assert_forward_error(
            (jvp_primal, jvp_tangent),
            (ref_jvp_p, ref_jvp_t),
            condition=cond_jvp,
            what="bf16 jvp",
        )
