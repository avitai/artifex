"""Parity, transform, and compilation tests for cached autoregressive decoding (#202)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import (
    assert_forward_error,
    mixed_condition_number,
    THRESHOLD,
    unit_roundoff,
)
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.configuration import (
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.core.configuration.autoregressive_config import WaveNetConfig
from artifex.generative_models.core.layers.positional import rotate_heads
from artifex.generative_models.models.autoregressive import (
    TransformerAutoregressiveModel,
    WaveNet,
)


def _make_transformer(
    *,
    positional_encoding: str = "sinusoidal",
    vocab_size: int = 11,
    sequence_length: int = 12,
    embed_dim: int = 16,
    num_heads: int = 2,
    num_layers: int = 2,
    dropout_rate: float = 0.0,
    seed: int = 0,
) -> TransformerAutoregressiveModel:
    network = TransformerNetworkConfig(
        name="network",
        hidden_dims=(embed_dim,),
        activation="gelu",
        embed_dim=embed_dim,
        num_heads=num_heads,
        positional_encoding=positional_encoding,
    )
    config = TransformerConfig(
        name="transformer",
        vocab_size=vocab_size,
        sequence_length=sequence_length,
        network=network,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
    )
    return TransformerAutoregressiveModel(config, rngs=nnx.Rngs(seed))


def _make_wavenet(
    *,
    vocab_size: int = 11,
    sequence_length: int = 16,
    residual_channels: int = 8,
    skip_channels: int = 8,
    num_blocks: int = 2,
    layers_per_block: int = 3,
    kernel_size: int = 2,
    dilation_base: int = 2,
    use_gated_activation: bool = True,
    dropout_rate: float = 0.0,
    seed: int = 0,
) -> WaveNet:
    config = WaveNetConfig(
        name="wavenet",
        vocab_size=vocab_size,
        sequence_length=sequence_length,
        residual_channels=residual_channels,
        skip_channels=skip_channels,
        num_blocks=num_blocks,
        layers_per_block=layers_per_block,
        kernel_size=kernel_size,
        dilation_base=dilation_base,
        use_gated_activation=use_gated_activation,
        dropout_rate=dropout_rate,
    )
    return WaveNet(config, rngs=nnx.Rngs(seed))


def _copy_state_as_float64(src: nnx.Module, dst: nnx.Module) -> None:
    """Copy non-cache leaves of ``src`` into ``dst``, casting floating-point leaves to float64."""
    state = nnx.state(src, nnx.Not(nnx.Cache))
    nnx.update(
        dst,
        jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.float64)
                if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
                else leaf
            ),
            state,
        ),
    )


def _transformer_logits_from_embeddings(
    model: TransformerAutoregressiveModel, embeddings: jax.Array
) -> jax.Array:
    """Run the transformer stack from pre-lookup embeddings for condition-number estimation."""
    hidden = embeddings
    if model.pos_encoding is not None:
        hidden = model.pos_encoding(hidden)
    seq_len = hidden.shape[1]
    causal = nnx.make_causal_mask(jnp.ones((1, seq_len), dtype=jnp.bool_), dtype=jnp.bool_)
    for layer in model.transformer_layers:
        hidden = layer(hidden, mask=causal)
    return model.output_projection(model.layer_norm(hidden))


def _wavenet_logits_from_embeddings(model: WaveNet, embeddings: jax.Array) -> jax.Array:
    """Run the WaveNet stack from pre-lookup embeddings for condition-number estimation."""
    residual = model.initial_conv(embeddings)
    skips = []
    for block in model.residual_blocks:
        residual, skip = block(residual)
        skips.append(skip)
    skip_sum = jnp.sum(jnp.stack(skips, axis=0), axis=0)
    post1 = model.post_conv1(model.activation_fn(skip_sum))
    return model.post_conv2(model.activation_fn(post1))


def _transformer_cached_logits(
    model: TransformerAutoregressiveModel, tokens: jax.Array
) -> jax.Array:
    """Collect per-step logits using ``init_cache`` and ``decode_step`` without mutating ``model``."""
    batch, seq_len = tokens.shape
    graphdef, state = nnx.split(model)
    work = nnx.merge(graphdef, state)
    embed_dtype = work.token_embedding.embedding[...].dtype
    work.init_cache((batch, seq_len, work.embed_dim), dtype=embed_dtype)
    per_step = [
        work.decode_step(tokens[:, pos : pos + 1], jnp.asarray(pos, dtype=jnp.int32))
        for pos in range(seq_len)
    ]
    return jnp.stack(per_step, axis=1)


def _wavenet_cached_logits(model: WaveNet, tokens: jax.Array) -> jax.Array:
    """Collect per-step logits using ``init_cache`` and ``decode_step`` over ``tokens``."""
    batch, seq_len = tokens.shape
    embed_dtype = model.input_embedding.embedding[...].dtype
    cache = model.init_cache(batch, dtype=embed_dtype)
    per_step = []
    for pos in range(seq_len):
        logits_t, cache = model.decode_step(tokens[:, pos], cache)
        per_step.append(logits_t)
    return jnp.stack(per_step, axis=1)


def _transformer_ref64_and_cond(
    model: TransformerAutoregressiveModel, tokens: jax.Array
) -> tuple[np.ndarray, float]:
    """Compute float64 uncached transformer logits and Gohberg-Koltracht condition number."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
        model64 = TransformerAutoregressiveModel(model.config, rngs=nnx.Rngs(0))
        model64.eval()
        _copy_state_as_float64(model, model64)
        emb64 = model64.token_embedding(tokens)
        ref64 = _transformer_logits_from_embeddings(model64, emb64)
        cond = float(
            mixed_condition_number(
                lambda emb: _transformer_logits_from_embeddings(model64, emb), emb64
            )
        )
        return np.asarray(ref64, dtype=np.float64), cond


def _wavenet_ref64_and_cond(model: WaveNet, tokens: jax.Array) -> tuple[np.ndarray, float]:
    """Compute float64 uncached WaveNet logits and Gohberg-Koltracht condition number."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
        model64 = WaveNet(model.config, rngs=nnx.Rngs(0))
        model64.eval()
        _copy_state_as_float64(model, model64)
        emb64 = model64.input_embedding(tokens)
        ref64 = _wavenet_logits_from_embeddings(model64, emb64)
        cond = float(
            mixed_condition_number(lambda emb: _wavenet_logits_from_embeddings(model64, emb), emb64)
        )
        return np.asarray(ref64, dtype=np.float64), cond


def _top2_margin(scores: np.ndarray) -> np.ndarray:
    """Return top1 - top2 margin along the vocabulary axis in float64."""
    part = np.partition(scores, -2, axis=-1)
    return part[..., -1] - part[..., -2]


def _forward_error_bound(
    ref64_logits: np.ndarray, condition: float, dtype: jnp.dtype = jnp.float32
) -> float:
    """Return ``e = THRESHOLD * condition * u * ||ref||_inf`` proved by ``assert_forward_error``."""
    return float(THRESHOLD * condition * unit_roundoff(dtype) * float(np.max(np.abs(ref64_logits))))


def _guarded_greedy_agreement(
    actual_tokens: jax.Array,
    reference_tokens: jax.Array,
    ref64_logits: np.ndarray,
    *,
    start: int,
    condition: float,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[int, int]:
    """Assert exact prefix token agreement where the reference top-2 margin exceeds ``2e``."""
    bound = 2.0 * _forward_error_bound(ref64_logits, condition, dtype)
    margins = _top2_margin(ref64_logits[:, start - 1 : -1, :])
    prefix_safe = np.cumprod((margins > bound).astype(np.int32), axis=1).astype(np.bool_)
    checked = int(np.sum(prefix_safe))
    excluded = int(np.sum(~prefix_safe))
    assert checked > 0, "Expected at least one prefix greedy step with top-2 margin above 2e."
    actual_np = np.asarray(actual_tokens[:, start:])
    ref_np = np.asarray(reference_tokens[:, start:])
    assert np.array_equal(np.where(prefix_safe, actual_np, 0), np.where(prefix_safe, ref_np, 0))
    return checked, excluded


def _guarded_stochastic_agreement(
    actual_tokens: jax.Array,
    reference_tokens: jax.Array,
    ref64_logits: np.ndarray,
    key: jax.Array,
    *,
    start: int,
    temperature: float,
    condition: float,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[int, int]:
    """Assert exact prefix agreement for Gumbel-max draws where perturbed margin exceeds ``2e / T``."""
    batch, length, vocab = ref64_logits.shape
    perturbed_steps = []
    for pos in range(start, length):
        gumbel = np.asarray(
            jax.random.gumbel(
                jax.random.fold_in(key, jnp.asarray(pos, dtype=jnp.int32)),
                (batch, vocab),
                dtype=dtype,
            ),
            dtype=np.float64,
        )
        perturbed_steps.append(ref64_logits[:, pos - 1, :] / temperature + gumbel)
    perturbed = np.stack(perturbed_steps, axis=1)
    u_add = unit_roundoff(dtype) * float(np.max(np.abs(perturbed)))
    bound = 2.0 * (_forward_error_bound(ref64_logits, condition, dtype) / temperature + u_add)
    margins = _top2_margin(perturbed)
    prefix_safe = np.cumprod((margins > bound).astype(np.int32), axis=1).astype(np.bool_)
    checked = int(np.sum(prefix_safe))
    excluded = int(np.sum(~prefix_safe))
    assert checked > 0, "Expected at least one stochastic prefix step clearing 2e / T."
    actual_np = np.asarray(actual_tokens[:, start:])
    ref_np = np.asarray(reference_tokens[:, start:])
    assert np.array_equal(np.where(prefix_safe, actual_np, 0), np.where(prefix_safe, ref_np, 0))
    return checked, excluded


@pytest.mark.parametrize("positional_encoding", ["sinusoidal", "learned"])
def test_transformer_generate_with_cache_raises_past_positional_table(
    positional_encoding: str,
) -> None:
    """generate_with_cache raises the same ValueError as generate when max_length exceeds max_len."""
    model = _make_transformer(positional_encoding=positional_encoding, sequence_length=4)
    model.eval()

    with pytest.raises(ValueError, match="Sequence length 6 exceeds maximum length 4"):
        model.generate(n_samples=1, max_length=6, rngs=nnx.Rngs(sample=0))

    with pytest.raises(ValueError, match="Sequence length 6 exceeds maximum length 4"):
        model.generate_with_cache(n_samples=1, max_length=6, rngs=nnx.Rngs(sample=0))

    @nnx.jit
    def _jitted_overflow(m: TransformerAutoregressiveModel) -> jax.Array:
        return m.generate_with_cache(n_samples=1, max_length=6, rngs=nnx.Rngs(sample=0))

    with pytest.raises(ValueError, match="Sequence length 6 exceeds maximum length 4"):
        _jitted_overflow(model)


@pytest.mark.parametrize("positional_encoding", ["sinusoidal", "learned", "rotary"])
def test_transformer_cached_logits_and_greedy_decoding_match_uncached(
    positional_encoding: str,
) -> None:
    """Per-step cached transformer logits match uncached logits within derived forward error."""
    model = _make_transformer(positional_encoding=positional_encoding, sequence_length=10)
    model.eval()
    tokens = jax.random.randint(jax.random.key(7), (2, 8), 0, model.vocab_size)

    with jax.enable_x64(True):
        model64 = _make_transformer(positional_encoding=positional_encoding, sequence_length=10)
        model64.eval()
        _copy_state_as_float64(model, model64)
        emb64 = model64.token_embedding(tokens)
        ref64 = _transformer_logits_from_embeddings(model64, emb64)
        cached64 = _transformer_cached_logits(model64, tokens)
        cond = float(
            mixed_condition_number(
                lambda emb: _transformer_logits_from_embeddings(model64, emb), emb64
            )
        )
        assert_forward_error(
            cached64,
            ref64,
            condition=cond,
            what=f"transformer ({positional_encoding}) cached logits f64 vs uncached f64",
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        uncached_f32 = model(tokens)["logits"]
        cached_f32 = _transformer_cached_logits(model, tokens)
        assert_forward_error(
            cached_f32,
            ref64,
            condition=cond,
            what=f"transformer ({positional_encoding}) cached logits f32 vs f64",
        )
        assert_forward_error(
            uncached_f32,
            ref64,
            condition=cond,
            what=f"transformer ({positional_encoding}) uncached logits f32 vs f64",
        )

        # Greedy decoding parity (prompt=None and explicit prompt), guarded by 2e prefix rule.
        prompt = jnp.array([3, 1, 4], dtype=jnp.int32)
        for gen_kwargs, start in [
            ({"n_samples": 2, "max_length": 8, "top_k": 1}, 1),
            ({"n_samples": 2, "prompt": prompt, "max_length": 8, "top_k": 1}, 3),
        ]:
            uncached_seq = model.generate(**gen_kwargs, rngs=nnx.Rngs(sample=11))
            cached_seq = model.generate_with_cache(**gen_kwargs, rngs=nnx.Rngs(sample=11))
            assert cached_seq.shape == uncached_seq.shape
            assert jnp.array_equal(cached_seq[:, :start], uncached_seq[:, :start])
            seq_ref64, seq_cond = _transformer_ref64_and_cond(model, uncached_seq)
            assert_forward_error(
                _transformer_cached_logits(model, uncached_seq),
                seq_ref64,
                condition=seq_cond,
                what=f"transformer ({positional_encoding}) greedy trajectory cached logits",
            )
            assert_forward_error(
                model(uncached_seq)["logits"],
                seq_ref64,
                condition=seq_cond,
                what=f"transformer ({positional_encoding}) greedy trajectory uncached logits",
            )
            _guarded_greedy_agreement(
                cached_seq, uncached_seq, seq_ref64, start=start, condition=seq_cond
            )


def test_transformer_generate_with_cache_sampling_options_and_transforms() -> None:
    """generate_with_cache supports temperature/top_k/top_p, nnx.jit, vmap, grad, and 0 recompile."""
    model = _make_transformer(positional_encoding="rotary", sequence_length=10, dropout_rate=0.5)
    model.train()
    prompt = jnp.array([[2, 5]], dtype=jnp.int32)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        # 1. Inference mode preserved; model remains in training mode with untouched graphdef.
        graphdef_before = nnx.graphdef(model)
        seq = model.generate_with_cache(
            n_samples=2,
            prompt=prompt,
            max_length=8,
            temperature=0.8,
            top_k=5,
            top_p=0.9,
            rngs=nnx.Rngs(sample=3),
        )
        assert seq.shape == (2, 8)
        assert jnp.array_equal(seq[:, :2], jnp.tile(prompt, (2, 1)))
        assert model.dropout.deterministic is False
        assert nnx.graphdef(model) == graphdef_before

        # 2. nnx.jit cached logits match float64 and greedy tokens agree within the 2e guard.
        @nnx.jit
        def _jitted_gen(m: TransformerAutoregressiveModel, key: jax.Array) -> jax.Array:
            return m.generate_with_cache(
                n_samples=2, prompt=prompt, max_length=8, top_k=1, rngs=nnx.Rngs(sample=key)
            )

        @nnx.jit
        def _jitted_logits(m: TransformerAutoregressiveModel, toks: jax.Array) -> jax.Array:
            return _transformer_cached_logits(m, toks)

        key = jax.random.key(5)
        eager = model.generate_with_cache(
            n_samples=2, prompt=prompt, max_length=8, top_k=1, rngs=nnx.Rngs(sample=key)
        )
        jitted = _jitted_gen(model, key)
        eval_view = _make_transformer(positional_encoding="rotary", sequence_length=10)
        eval_view.eval()
        nnx.update(eval_view, nnx.state(model, nnx.Param))
        jit_ref64, jit_cond = _transformer_ref64_and_cond(eval_view, eager)
        assert_forward_error(
            _jitted_logits(eval_view, eager),
            jit_ref64,
            condition=jit_cond,
            what="transformer nnx.jit cached logits vs f64",
        )
        _guarded_greedy_agreement(jitted, eager, jit_ref64, start=2, condition=jit_cond)

        # 3. Second call on twin model compiles nothing (identical compiled program -> bitwise).
        twin = _make_transformer(positional_encoding="rotary", sequence_length=10, dropout_rate=0.5)
        first = model.generate_with_cache(n_samples=2, max_length=8, rngs=nnx.Rngs(sample=9))
        with expect_compiles(0):
            second = twin.generate_with_cache(n_samples=2, max_length=8, rngs=nnx.Rngs(sample=9))
        assert jnp.array_equal(first, second)

        # 4. jax.vmap over distinct keys matches sequential calls within the derived 2e/T guard.
        temperature = 0.5
        keys = jax.random.split(jax.random.key(13), 3)
        vmapped = jax.vmap(
            lambda k: model.generate_with_cache(
                n_samples=1, max_length=6, temperature=temperature, rngs=nnx.Rngs(sample=k)
            )
        )(keys)
        expected_vmap = jnp.stack(
            [
                model.generate_with_cache(
                    n_samples=1, max_length=6, temperature=temperature, rngs=nnx.Rngs(sample=k)
                )
                for k in keys
            ],
            axis=0,
        )
        vmapped_logits = jax.vmap(lambda t: _transformer_cached_logits(eval_view, t))(expected_vmap)
        for idx, k in enumerate(keys):
            v_ref64, v_cond = _transformer_ref64_and_cond(eval_view, expected_vmap[idx])
            assert_forward_error(
                vmapped_logits[idx],
                v_ref64,
                condition=v_cond,
                what=f"transformer vmap[{idx}] cached logits vs f64",
            )
            _guarded_stochastic_agreement(
                vmapped[idx],
                expected_vmap[idx],
                v_ref64,
                k,
                start=1,
                temperature=temperature,
                condition=v_cond,
            )

    # 5. Explicit rngs required (None refused).
    with pytest.raises(TypeError, match="rngs"):
        model.generate_with_cache(n_samples=1, max_length=6, rngs=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("positional_encoding", ["sinusoidal", "learned", "rotary"])
def test_transformer_cached_parameter_gradients_match_float64_uncached(
    positional_encoding: str,
) -> None:
    """Cached step-logit gradients match float64 uncached gradients across all encodings."""

    # For non-rotary attention, softmax(q . (k + b_k) / sqrt(d)) is shift-invariant in b_k
    # because q . b_k adds the same scalar to every key score of a query, so dL/d(key.bias) == 0
    # identically (a float64 evaluation gives ~1e-15 roundoff, which a per-leaf relative ratio
    # cannot score). Exclude only those shift-invariant key.bias leaves so all other parameters,
    # including LearnedPositionalEncoding.pe scattered via dynamic_slice_in_dim, are verified.
    def _non_invariant_param(path: tuple[object, ...], val: object) -> bool:
        if not isinstance(val, nnx.Param):
            return False
        if positional_encoding != "rotary" and len(path) >= 2 and path[-2:] == ("key", "bias"):
            return False
        return True

    eval_model = _make_transformer(positional_encoding=positional_encoding, sequence_length=8)
    eval_model.eval()
    tokens = jax.random.randint(jax.random.key(19), (2, 6), 0, eval_model.vocab_size)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        gd32, p32, rest32 = nnx.split(eval_model, _non_invariant_param, ...)
        uncached_grad = jax.grad(
            lambda p: jnp.sum(nnx.merge(gd32, p, rest32)(tokens)["logits"] ** 2)
        )(p32)
        cached_grad = jax.grad(
            lambda p: jnp.sum(_transformer_cached_logits(nnx.merge(gd32, p, rest32), tokens) ** 2)
        )(p32)

    with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
        model64 = _make_transformer(positional_encoding=positional_encoding, sequence_length=8)
        model64.eval()
        _copy_state_as_float64(eval_model, model64)
        gd64, p64, rest64 = nnx.split(model64, _non_invariant_param, ...)

        def _grad_map64(params: nnx.State) -> nnx.State:
            return jax.grad(lambda p: jnp.sum(nnx.merge(gd64, p, rest64)(tokens)["logits"] ** 2))(
                params
            )

        ref_grad64 = _grad_map64(p64)
        grad_cond = mixed_condition_number(_grad_map64, p64, batch_size=64)

    assert_forward_error(
        cached_grad,
        ref_grad64,
        condition=grad_cond,
        what=f"transformer ({positional_encoding}) cached parameter gradients f32 vs f64",
    )
    assert_forward_error(
        uncached_grad,
        ref_grad64,
        condition=grad_cond,
        what=f"transformer ({positional_encoding}) uncached parameter gradients f32 vs f64",
    )


@pytest.mark.parametrize(
    ("use_gated_activation", "kernel_size"),
    [(True, 2), (False, 2), (True, 3), (True, 5)],
)
def test_wavenet_cached_logits_and_generate_fast_match_uncached(
    use_gated_activation: bool,
    kernel_size: int,
) -> None:
    """Queue-based WaveNet incremental logits and generate_fast match uncached WaveNet."""
    model = _make_wavenet(
        use_gated_activation=use_gated_activation,
        kernel_size=kernel_size,
        sequence_length=16,
    )
    model.eval()
    tokens = jax.random.randint(jax.random.key(23), (2, 14), 0, model.vocab_size)

    with jax.enable_x64(True):
        model64 = _make_wavenet(
            use_gated_activation=use_gated_activation,
            kernel_size=kernel_size,
            sequence_length=16,
        )
        model64.eval()
        _copy_state_as_float64(model, model64)
        emb64 = model64.input_embedding(tokens)
        ref64 = _wavenet_logits_from_embeddings(model64, emb64)
        cached64 = _wavenet_cached_logits(model64, tokens)
        cond = float(
            mixed_condition_number(lambda emb: _wavenet_logits_from_embeddings(model64, emb), emb64)
        )
        assert_forward_error(
            cached64,
            ref64,
            condition=cond,
            what=f"wavenet (gated={use_gated_activation}, k={kernel_size}) cached f64 vs uncached f64",
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        uncached_f32 = model(tokens)["logits"]
        cached_f32 = _wavenet_cached_logits(model, tokens)
        assert_forward_error(
            cached_f32,
            ref64,
            condition=cond,
            what=f"wavenet (gated={use_gated_activation}, k={kernel_size}) cached f32 vs f64",
        )
        assert_forward_error(
            uncached_f32,
            ref64,
            condition=cond,
            what=f"wavenet (gated={use_gated_activation}, k={kernel_size}) uncached f32 vs f64",
        )

        uncached_seq = model.generate(n_samples=2, max_length=14, top_k=1, rngs=nnx.Rngs(sample=31))
        fast_seq = model.generate_fast(
            n_samples=2, max_length=14, top_k=1, rngs=nnx.Rngs(sample=31)
        )
        assert fast_seq.shape == (2, 14)
        assert jnp.array_equal(fast_seq[:, :1], uncached_seq[:, :1])
        seq_ref64, seq_cond = _wavenet_ref64_and_cond(model, uncached_seq)
        assert_forward_error(
            _wavenet_cached_logits(model, uncached_seq),
            seq_ref64,
            condition=seq_cond,
            what=f"wavenet (gated={use_gated_activation}, k={kernel_size}) greedy cached logits",
        )
        assert_forward_error(
            model(uncached_seq)["logits"],
            seq_ref64,
            condition=seq_cond,
            what=f"wavenet (gated={use_gated_activation}, k={kernel_size}) greedy uncached logits",
        )
        _guarded_greedy_agreement(fast_seq, uncached_seq, seq_ref64, start=1, condition=seq_cond)


def test_wavenet_generate_fast_transforms_and_compile_reuse() -> None:
    """WaveNet.generate_fast supports nnx.jit, vmap, grad vs float64, strict, and 0 recompile."""
    model = _make_wavenet(dropout_rate=0.5, sequence_length=12)
    model.train()

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        graphdef_before = nnx.graphdef(model)
        eager = model.generate_fast(
            n_samples=2, max_length=10, temperature=0.8, top_k=4, rngs=nnx.Rngs(sample=41)
        )
        assert eager.shape == (2, 10)
        assert model.dropout.deterministic is False
        assert nnx.graphdef(model) == graphdef_before

        @nnx.jit
        def _jitted_fast(m: WaveNet, key: jax.Array) -> jax.Array:
            return m.generate_fast(n_samples=2, max_length=10, top_k=1, rngs=nnx.Rngs(sample=key))

        @nnx.jit
        def _jitted_wavenet_logits(m: WaveNet, toks: jax.Array) -> jax.Array:
            return _wavenet_cached_logits(m, toks)

        key = jax.random.key(43)
        plain = model.generate_fast(n_samples=2, max_length=10, top_k=1, rngs=nnx.Rngs(sample=key))
        jitted = _jitted_fast(model, key)
        eval_view = _make_wavenet(sequence_length=12)
        eval_view.eval()
        nnx.update(eval_view, nnx.state(model, nnx.Param))
        jit_ref64, jit_cond = _wavenet_ref64_and_cond(eval_view, plain)
        assert_forward_error(
            _jitted_wavenet_logits(eval_view, plain),
            jit_ref64,
            condition=jit_cond,
            what="wavenet nnx.jit cached logits vs f64",
        )
        _guarded_greedy_agreement(jitted, plain, jit_ref64, start=1, condition=jit_cond)

        twin = _make_wavenet(dropout_rate=0.5, sequence_length=12)
        first = model.generate_fast(n_samples=2, max_length=10, rngs=nnx.Rngs(sample=47))
        with expect_compiles(0):
            second = twin.generate_fast(n_samples=2, max_length=10, rngs=nnx.Rngs(sample=47))
        assert jnp.array_equal(first, second)

        temperature = 0.5
        keys = jax.random.split(jax.random.key(53), 3)
        vmapped = jax.vmap(
            lambda k: model.generate_fast(
                n_samples=1, max_length=8, temperature=temperature, rngs=nnx.Rngs(sample=k)
            )
        )(keys)
        expected_vmap = jnp.stack(
            [
                model.generate_fast(
                    n_samples=1, max_length=8, temperature=temperature, rngs=nnx.Rngs(sample=k)
                )
                for k in keys
            ],
            axis=0,
        )
        vmapped_logits = jax.vmap(lambda t: _wavenet_cached_logits(eval_view, t))(expected_vmap)
        for idx, k in enumerate(keys):
            v_ref64, v_cond = _wavenet_ref64_and_cond(eval_view, expected_vmap[idx])
            assert_forward_error(
                vmapped_logits[idx],
                v_ref64,
                condition=v_cond,
                what=f"wavenet vmap[{idx}] cached logits vs f64",
            )
            _guarded_stochastic_agreement(
                vmapped[idx],
                expected_vmap[idx],
                v_ref64,
                k,
                start=1,
                temperature=temperature,
                condition=v_cond,
            )

        # Prompt continuation in generate_fast matches generate on guarded prefix steps.
        eval_model = _make_wavenet(sequence_length=12)
        eval_model.eval()
        prompt = jnp.array([3, 1, 4], dtype=jnp.int32)
        fast_cond = eval_model.generate_fast(
            n_samples=2, prompt=prompt, max_length=10, top_k=1, rngs=nnx.Rngs(sample=59)
        )
        assert jnp.array_equal(fast_cond[:, :3], jnp.tile(prompt, (2, 1)))

        # Gradients through cached step logits match float64 uncached gradients.
        tokens = jax.random.randint(jax.random.key(61), (2, 8), 0, eval_model.vocab_size)
        uncached_grad = nnx.grad(lambda m: jnp.sum(m(tokens)["logits"] ** 2))(eval_model)
        cached_grad = nnx.grad(lambda m: jnp.sum(_wavenet_cached_logits(m, tokens) ** 2))(
            eval_model
        )
        with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
            model64 = _make_wavenet(sequence_length=12)
            model64.eval()
            _copy_state_as_float64(eval_model, model64)
            graphdef64, params64, rest64 = nnx.split(model64, nnx.Param, ...)

            def _wavenet_grad_map64(params: nnx.State) -> nnx.State:
                return jax.grad(
                    lambda p: jnp.sum(nnx.merge(graphdef64, p, rest64)(tokens)["logits"] ** 2)
                )(params)

            ref_grad64 = _wavenet_grad_map64(params64)
            grad_cond = mixed_condition_number(_wavenet_grad_map64, params64, batch_size=64)

        assert_forward_error(
            cached_grad,
            ref_grad64,
            condition=grad_cond,
            what="wavenet cached parameter gradients f32 vs f64",
        )
        assert_forward_error(
            uncached_grad,
            ref_grad64,
            condition=grad_cond,
            what="wavenet uncached parameter gradients f32 vs f64",
        )

    with pytest.raises(TypeError, match="rngs"):
        model.generate_fast(n_samples=1, max_length=8, rngs=None)  # type: ignore[arg-type]


def test_cached_and_uncached_stochastic_decoding_guarded_parity() -> None:
    """Stochastic cached draws equal uncached bitwise wherever Gumbel-max margin exceeds 2e / T."""
    temperature = 0.5
    t_model = _make_transformer(positional_encoding="rotary", sequence_length=10, vocab_size=8)
    w_model = _make_wavenet(sequence_length=10, vocab_size=8)
    t_model.eval()
    w_model.eval()

    prompt = jnp.array([2, 4], dtype=jnp.int32)
    t_key = jax.random.key(71)
    w_key = jax.random.key(73)
    t_uncached = t_model.generate(
        n_samples=2,
        prompt=prompt,
        max_length=8,
        temperature=temperature,
        rngs=nnx.Rngs(sample=t_key),
    )
    t_cached = t_model.generate_with_cache(
        n_samples=2,
        prompt=prompt,
        max_length=8,
        temperature=temperature,
        rngs=nnx.Rngs(sample=t_key),
    )
    w_uncached = w_model.generate(
        n_samples=2, max_length=8, temperature=temperature, rngs=nnx.Rngs(sample=w_key)
    )
    w_cached = w_model.generate_fast(
        n_samples=2, max_length=8, temperature=temperature, rngs=nnx.Rngs(sample=w_key)
    )

    t_ref64, t_cond = _transformer_ref64_and_cond(t_model, t_uncached)
    w_ref64, w_cond = _wavenet_ref64_and_cond(w_model, w_uncached)

    assert_forward_error(
        _transformer_cached_logits(t_model, t_uncached),
        t_ref64,
        condition=t_cond,
        what="transformer stochastic trajectory cached logits f32 vs f64",
    )
    assert_forward_error(
        t_model(t_uncached)["logits"],
        t_ref64,
        condition=t_cond,
        what="transformer stochastic trajectory uncached logits f32 vs f64",
    )
    assert_forward_error(
        _wavenet_cached_logits(w_model, w_uncached),
        w_ref64,
        condition=w_cond,
        what="wavenet stochastic trajectory cached logits f32 vs f64",
    )
    assert_forward_error(
        w_model(w_uncached)["logits"],
        w_ref64,
        condition=w_cond,
        what="wavenet stochastic trajectory uncached logits f32 vs f64",
    )

    _guarded_stochastic_agreement(
        t_cached, t_uncached, t_ref64, t_key, start=2, temperature=temperature, condition=t_cond
    )
    _guarded_stochastic_agreement(
        w_cached, w_uncached, w_ref64, w_key, start=1, temperature=temperature, condition=w_cond
    )


def _count_scan_eqns(jaxpr: jax.extend.core.Jaxpr) -> int:
    """Count top-level and nested ``scan`` primitives in a traced jaxpr."""
    total = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            total += 1
        for sub in eqn.params.values():
            if hasattr(sub, "jaxpr"):
                total += _count_scan_eqns(sub.jaxpr)
    return total


def _transformer_prefill_then_decode_logits(
    model: TransformerAutoregressiveModel, tokens: jax.Array, prompt_len: int
) -> jax.Array:
    """Run one-pass ``prefill_cache`` on ``tokens[:, :prompt_len]`` then ``decode_step`` for rest."""
    batch, seq_len = tokens.shape
    graphdef, state = nnx.split(model)
    work = nnx.merge(graphdef, state)
    embed_dtype = work.token_embedding.embedding[...].dtype
    work.init_cache((batch, seq_len, work.embed_dim), dtype=embed_dtype)
    last_prompt_logits = work.prefill_cache(tokens[:, :prompt_len])
    per_step = [last_prompt_logits]
    for pos in range(prompt_len, seq_len):
        per_step.append(
            work.decode_step(tokens[:, pos : pos + 1], jnp.asarray(pos, dtype=jnp.int32))
        )
    return jnp.stack(per_step, axis=1)


def _wavenet_prefill_then_decode_logits(
    model: WaveNet, tokens: jax.Array, prompt_len: int
) -> jax.Array:
    """Run one-pass ``prefill_cache`` on ``tokens[:, :prompt_len]`` then ``decode_step`` for rest."""
    seq_len = tokens.shape[1]
    last_prompt_logits, cache = model.prefill_cache(tokens[:, :prompt_len])
    per_step = [last_prompt_logits]
    for pos in range(prompt_len, seq_len):
        logits_t, cache = model.decode_step(tokens[:, pos], cache)
        per_step.append(logits_t)
    return jnp.stack(per_step, axis=1)


@pytest.mark.parametrize("positional_encoding", ["sinusoidal", "learned", "rotary"])
def test_transformer_one_pass_prefill_matches_float64_for_all_prompt_lengths(
    positional_encoding: str,
) -> None:
    """One-pass transformer prefill matches float64 uncached for P=1..L-1, jit, vmap, and grad."""
    seq_len = 8
    model = _make_transformer(positional_encoding=positional_encoding, sequence_length=seq_len)
    model.eval()
    tokens = jax.random.randint(jax.random.key(83), (2, seq_len), 0, model.vocab_size)
    ref64, cond = _transformer_ref64_and_cond(model, tokens)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        # 1. Every prompt length P in 1..L-1 matches float64 uncached logits and sets cache_index=P.
        for prompt_len in range(1, seq_len):
            logits = _transformer_prefill_then_decode_logits(model, tokens, prompt_len)
            assert logits.shape == (2, seq_len - prompt_len + 1, model.vocab_size)
            assert_forward_error(
                logits,
                ref64[:, prompt_len - 1 :, :],
                condition=cond,
                what=f"transformer ({positional_encoding}) one-pass prefill P={prompt_len} vs f64",
            )

        # Verify cache_index == P, trailing cache slots stay zero, and prefill uses 0 scan loops.
        prompt_len = 4
        graphdef, state = nnx.split(model)
        work = nnx.merge(graphdef, state)
        embed_dtype = work.token_embedding.embedding[...].dtype
        work.init_cache((2, seq_len, work.embed_dim), dtype=embed_dtype)
        last_logits = work.prefill_cache(tokens[:, :prompt_len])
        assert last_logits.shape == (2, model.vocab_size)
        for layer in work.transformer_layers:
            assert layer.attention.cache_index is not None
            assert layer.attention.cached_key is not None
            assert layer.attention.cached_value is not None
            assert int(layer.attention.cache_index[...]) == prompt_len
            assert jnp.all(layer.attention.cached_key[...][:, prompt_len:, :, :] == 0)
            assert jnp.all(layer.attention.cached_value[...][:, prompt_len:, :, :] == 0)
        if positional_encoding == "rotary":
            layer0 = work.transformer_layers[0]
            assert layer0.attention.cached_key is not None
            expected_k0 = rotate_heads(
                layer0.attention.key(layer0.norm1(work.token_embedding(tokens[:, :prompt_len])))
            )
            assert jnp.array_equal(layer0.attention.cached_key[...][:, :prompt_len], expected_k0)

        def _pure_prefill(prompt_in: jax.Array) -> jax.Array:
            w = nnx.merge(graphdef, state)
            w.init_cache((prompt_in.shape[0], seq_len, w.embed_dim), dtype=embed_dtype)
            return w.prefill_cache(prompt_in)

        prefill_jaxpr = jax.make_jaxpr(_pure_prefill)(tokens[:, :prompt_len])
        assert _count_scan_eqns(prefill_jaxpr.jaxpr) == 0

        # 2. Under nnx.jit for P=1..L-1.
        @nnx.jit(static_argnames=("p_len",))
        def _jitted_prefill_decode(
            m: TransformerAutoregressiveModel, toks: jax.Array, p_len: int
        ) -> jax.Array:
            return _transformer_prefill_then_decode_logits(m, toks, p_len)

        for prompt_len in (1, 4, seq_len - 1):
            jitted_logits = _jitted_prefill_decode(model, tokens, prompt_len)
            assert_forward_error(
                jitted_logits,
                ref64[:, prompt_len - 1 :, :],
                condition=cond,
                what=f"transformer ({positional_encoding}) jit prefill P={prompt_len} vs f64",
            )

        # 3. Under jax.vmap over distinct prompts (shape [num_prompts, seq_len]).
        prompt_batch = jax.random.randint(jax.random.key(89), (3, seq_len), 0, model.vocab_size)
        vmap_ref64, vmap_cond = _transformer_ref64_and_cond(model, prompt_batch)
        vmapped_logits = jax.vmap(
            lambda seq_1d: _transformer_prefill_then_decode_logits(model, seq_1d[None, :], 3)[0]
        )(prompt_batch)
        assert_forward_error(
            vmapped_logits,
            vmap_ref64[:, 2:, :],
            condition=vmap_cond,
            what=f"transformer ({positional_encoding}) vmap over prompts prefill vs f64",
        )

        # 4. Empty prompt and prompt longer than cache raise ValueError.
        with pytest.raises(ValueError, match="at least one prompt token"):
            work.prefill_cache(tokens[:, :0])
        with pytest.raises(ValueError, match="exceeds"):
            work.prefill_cache(jnp.zeros((2, seq_len + 1), dtype=jnp.int32))

        # 5. Parameter gradients through one-pass prefill + decode match float64 uncached gradients.
        def _non_invariant(path: tuple[object, ...], val: object) -> bool:
            if not isinstance(val, nnx.Param):
                return False
            if positional_encoding != "rotary" and len(path) >= 2 and path[-2:] == ("key", "bias"):
                return False
            return True

        gd32, p32, rest32 = nnx.split(model, _non_invariant, ...)
        prefill_grad = jax.grad(
            lambda p: jnp.sum(
                _transformer_prefill_then_decode_logits(nnx.merge(gd32, p, rest32), tokens, 3) ** 2
            )
        )(p32)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
            m64 = _make_transformer(
                positional_encoding=positional_encoding, sequence_length=seq_len
            )
            m64.eval()
            _copy_state_as_float64(model, m64)
            gd64, p64, rest64 = nnx.split(m64, _non_invariant, ...)

            def _prefill_grad_map64(params: nnx.State) -> nnx.State:
                return jax.grad(
                    lambda p: jnp.sum(nnx.merge(gd64, p, rest64)(tokens)["logits"][:, 2:, :] ** 2)
                )(params)

            ref_grad64 = _prefill_grad_map64(p64)
            grad_cond = mixed_condition_number(_prefill_grad_map64, p64, batch_size=64)
        assert_forward_error(
            prefill_grad,
            ref_grad64,
            condition=grad_cond,
            what=f"transformer ({positional_encoding}) prefill+decode gradients f32 vs f64",
        )


@pytest.mark.parametrize(
    ("use_gated_activation", "kernel_size"),
    [(True, 2), (False, 2), (True, 3), (True, 5)],
)
def test_wavenet_one_pass_prefill_matches_float64_for_all_prompt_lengths(
    use_gated_activation: bool,
    kernel_size: int,
) -> None:
    """One-pass WaveNet prefill matches float64 uncached for P=1..L-1, jit, and vmap."""
    seq_len = 10
    model = _make_wavenet(
        use_gated_activation=use_gated_activation,
        kernel_size=kernel_size,
        sequence_length=seq_len,
    )
    model.eval()
    tokens = jax.random.randint(jax.random.key(97), (2, seq_len), 0, model.vocab_size)
    ref64, cond = _wavenet_ref64_and_cond(model, tokens)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        # 1. Every prompt length P in 1..L-1 (covering P < buf_len, P == buf_len, P > buf_len).
        for prompt_len in range(1, seq_len):
            logits = _wavenet_prefill_then_decode_logits(model, tokens, prompt_len)
            assert logits.shape == (2, seq_len - prompt_len + 1, model.vocab_size)
            assert_forward_error(
                logits,
                ref64[:, prompt_len - 1 :, :],
                condition=cond,
                what=(
                    f"wavenet (gated={use_gated_activation}, k={kernel_size}) "
                    f"one-pass prefill P={prompt_len} vs f64"
                ),
            )

        # Verify queue shapes and 0 scan primitives in prefill_cache.
        prompt_len = 5
        last_logits, cache = model.prefill_cache(tokens[:, :prompt_len])
        init_buf, block_bufs, _step = cache
        assert last_logits.shape == (2, model.vocab_size)
        assert init_buf.shape == (
            2,
            (model.initial_conv.kernel_size - 1) * model.initial_conv.dilation,
            model.residual_channels,
        )
        for block, buf in zip(model.residual_blocks, block_bufs, strict=True):
            assert buf.shape == (
                2,
                (block.kernel_size - 1) * block.dilation,
                model.residual_channels,
            )

        graphdef, state = nnx.split(model)
        prefill_jaxpr = jax.make_jaxpr(lambda p: nnx.merge(graphdef, state).prefill_cache(p))(
            tokens[:, :prompt_len]
        )
        assert _count_scan_eqns(prefill_jaxpr.jaxpr) == 0

        # 2. Under nnx.jit.
        @nnx.jit(static_argnames=("p_len",))
        def _jitted_wavenet_prefill_decode(m: WaveNet, toks: jax.Array, p_len: int) -> jax.Array:
            return _wavenet_prefill_then_decode_logits(m, toks, p_len)

        for prompt_len in (1, 5, seq_len - 1):
            jitted_logits = _jitted_wavenet_prefill_decode(model, tokens, prompt_len)
            assert_forward_error(
                jitted_logits,
                ref64[:, prompt_len - 1 :, :],
                condition=cond,
                what=f"wavenet (k={kernel_size}) jit prefill P={prompt_len} vs f64",
            )

        # 3. Under jax.vmap over distinct prompts.
        prompt_batch = jax.random.randint(jax.random.key(101), (3, seq_len), 0, model.vocab_size)
        vmap_ref64, vmap_cond = _wavenet_ref64_and_cond(model, prompt_batch)
        vmapped_logits = jax.vmap(
            lambda seq_1d: _wavenet_prefill_then_decode_logits(model, seq_1d[None, :], 4)[0]
        )(prompt_batch)
        assert_forward_error(
            vmapped_logits,
            vmap_ref64[:, 3:, :],
            condition=vmap_cond,
            what=f"wavenet (k={kernel_size}) vmap over prompts prefill vs f64",
        )

        # 4. Empty prompt raises ValueError.
        with pytest.raises(ValueError, match="at least one prompt token"):
            model.prefill_cache(tokens[:, :0])

        # 5. Parameter gradients through one-pass prefill + decode match float64 uncached gradients.
        prefill_grad = nnx.grad(
            lambda m: jnp.sum(_wavenet_prefill_then_decode_logits(m, tokens, 4) ** 2)
        )(model)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("standard"):
            m64 = _make_wavenet(
                use_gated_activation=use_gated_activation,
                kernel_size=kernel_size,
                sequence_length=seq_len,
            )
            m64.eval()
            _copy_state_as_float64(model, m64)
            gd64, p64, rest64 = nnx.split(m64, nnx.Param, ...)

            def _wavenet_prefill_grad_map64(params: nnx.State) -> nnx.State:
                return jax.grad(
                    lambda p: jnp.sum(nnx.merge(gd64, p, rest64)(tokens)["logits"][:, 3:, :] ** 2)
                )(params)

            ref_grad64 = _wavenet_prefill_grad_map64(p64)
            grad_cond = mixed_condition_number(_wavenet_prefill_grad_map64, p64, batch_size=64)
        assert_forward_error(
            prefill_grad,
            ref_grad64,
            condition=grad_cond,
            what=f"wavenet (gated={use_gated_activation}, k={kernel_size}) prefill+decode grad f32 vs f64",
        )


def test_cached_generation_uses_single_decode_scan_with_no_prefill_scan() -> None:
    """End-to-end cached generation runs one parallel prefill and one decode scan."""
    t_model = _make_transformer(positional_encoding="rotary", sequence_length=8)
    w_model = _make_wavenet(sequence_length=8)
    t_model.eval()
    w_model.eval()
    prompt = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    key = jax.random.key(103)

    t_gd, t_st = nnx.split(t_model)
    w_gd, w_st = nnx.split(w_model)

    t_jaxpr = jax.make_jaxpr(
        lambda p, k: nnx.merge(t_gd, t_st).generate_with_cache(
            n_samples=1, prompt=p, max_length=8, top_k=1, rngs=nnx.Rngs(sample=k)
        )
    )(prompt, key)
    w_jaxpr = jax.make_jaxpr(
        lambda p, k: nnx.merge(w_gd, w_st).generate_fast(
            n_samples=1, prompt=p, max_length=8, top_k=1, rngs=nnx.Rngs(sample=k)
        )
    )(prompt, key)

    assert _count_scan_eqns(t_jaxpr.jaxpr) == 1
    assert _count_scan_eqns(w_jaxpr.jaxpr) == 1
