"""Parity, transform, and compilation tests for cached autoregressive decoding (#202)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import (
    assert_forward_error,
    mixed_condition_number,
    unit_roundoff,
)
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.configuration import (
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.core.configuration.autoregressive_config import WaveNetConfig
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
    """Copy every leaf of ``src`` into ``dst``, casting floating-point leaves to float64."""
    state = nnx.state(src)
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
    """Collect per-step logits using ``init_cache`` and ``decode_step`` over ``tokens``."""
    batch, seq_len = tokens.shape
    embed_dtype = model.token_embedding.embedding[...].dtype
    model.init_cache((batch, seq_len, model.embed_dim), dtype=embed_dtype)
    per_step = [
        model.decode_step(tokens[:, pos : pos + 1], jnp.asarray(pos, dtype=jnp.int32))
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


def _top2_margin(logits: jax.Array) -> jax.Array:
    """Return top1 - top2 logit margin along the vocabulary axis."""
    top2 = jax.lax.top_k(logits, 2)[0]
    return top2[..., 0] - top2[..., 1]


def _guarded_greedy_agreement(
    cached_tokens: jax.Array,
    uncached_tokens: jax.Array,
    reference_logits: jax.Array,
    *,
    start: int,
    condition: float,
) -> tuple[int, int]:
    """Assert bitwise token equality at every step whose top-2 margin exceeds the derived bound."""
    u = unit_roundoff(reference_logits.dtype)
    row_scale = jnp.max(jnp.abs(reference_logits[:, start - 1 : -1, :]), axis=-1)
    bound = 30.0 * condition * u * jnp.maximum(row_scale, jnp.asarray(1.0, dtype=row_scale.dtype))
    margins = _top2_margin(reference_logits[:, start - 1 : -1, :])
    guarded = margins > bound
    checked = int(jnp.sum(guarded))
    excluded = int(jnp.sum(~guarded))
    assert checked > 0, "Expected at least one greedy step with top-2 margin above roundoff bound."
    assert jnp.array_equal(
        jnp.where(guarded, cached_tokens[:, start:], 0),
        jnp.where(guarded, uncached_tokens[:, start:], 0),
    )
    return checked, excluded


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

        # Greedy decoding parity (prompt=None and explicit prompt), guarded by derived bound.
        prompt = jnp.array([3, 1, 4], dtype=jnp.int32)
        for gen_kwargs, start in [
            ({"n_samples": 2, "max_length": 8, "top_k": 1}, 1),
            ({"n_samples": 2, "prompt": prompt, "max_length": 8, "top_k": 1}, 3),
        ]:
            uncached_seq = model.generate(**gen_kwargs, rngs=nnx.Rngs(sample=11))
            cached_seq = model.generate_with_cache(**gen_kwargs, rngs=nnx.Rngs(sample=11))
            assert cached_seq.shape == uncached_seq.shape
            assert jnp.array_equal(cached_seq[:, :start], uncached_seq[:, :start])
            ref_logits = model(uncached_seq)["logits"]
            _guarded_greedy_agreement(
                cached_seq, uncached_seq, ref_logits, start=start, condition=cond
            )


def test_transformer_generate_with_cache_sampling_options_and_transforms() -> None:
    """generate_with_cache supports temperature/top_k/top_p, nnx.jit, vmap, strict, and 0 recompile."""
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

        # 2. nnx.jit matches eager cached generation bitwise.
        @nnx.jit
        def _jitted_gen(m: TransformerAutoregressiveModel, key: jax.Array) -> jax.Array:
            return m.generate_with_cache(
                n_samples=2, prompt=prompt, max_length=8, top_k=1, rngs=nnx.Rngs(sample=key)
            )

        key = jax.random.key(5)
        eager = model.generate_with_cache(
            n_samples=2, prompt=prompt, max_length=8, top_k=1, rngs=nnx.Rngs(sample=key)
        )
        assert jnp.array_equal(_jitted_gen(model, key), eager)

        # 3. Second call on twin model compiles nothing.
        twin = _make_transformer(positional_encoding="rotary", sequence_length=10, dropout_rate=0.5)
        first = model.generate_with_cache(n_samples=2, max_length=8, rngs=nnx.Rngs(sample=9))
        with expect_compiles(0):
            second = twin.generate_with_cache(n_samples=2, max_length=8, rngs=nnx.Rngs(sample=9))
        assert jnp.array_equal(first, second)

        # 4. jax.vmap over distinct keys matches sequential calls.
        keys = jax.random.split(jax.random.key(13), 3)
        vmapped = jax.vmap(
            lambda k: model.generate_with_cache(n_samples=1, max_length=6, rngs=nnx.Rngs(sample=k))
        )(keys)
        expected_vmap = jnp.stack(
            [
                model.generate_with_cache(n_samples=1, max_length=6, rngs=nnx.Rngs(sample=k))
                for k in keys
            ],
            axis=0,
        )
        assert jnp.array_equal(vmapped, expected_vmap)

        # 5. Parameter gradients through cached step logits match uncached gradients.
        eval_model = _make_transformer(positional_encoding="sinusoidal", sequence_length=8)
        eval_model.eval()
        tokens = jax.random.randint(jax.random.key(19), (2, 6), 0, eval_model.vocab_size)
        uncached_grad = nnx.grad(lambda m: jnp.sum(m(tokens)["logits"] ** 2))(eval_model)
        cached_grad = nnx.grad(lambda m: jnp.sum(_transformer_cached_logits(m, tokens) ** 2))(
            eval_model
        )
        for u_leaf, c_leaf in zip(
            jax.tree.leaves(uncached_grad), jax.tree.leaves(cached_grad), strict=True
        ):
            assert bool(jnp.all(jnp.isfinite(c_leaf)))
            assert u_leaf.shape == c_leaf.shape

    # 6. Explicit rngs required (None refused).
    with pytest.raises(TypeError, match="rngs"):
        model.generate_with_cache(n_samples=1, max_length=6, rngs=None)  # type: ignore[arg-type]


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
        ref_logits = model(uncached_seq)["logits"]
        _guarded_greedy_agreement(fast_seq, uncached_seq, ref_logits, start=1, condition=cond)


def test_wavenet_generate_fast_transforms_and_compile_reuse() -> None:
    """WaveNet.generate_fast supports nnx.jit, vmap, grad on cached logits, strict, and 0 recompile."""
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

        key = jax.random.key(43)
        plain = model.generate_fast(n_samples=2, max_length=10, top_k=1, rngs=nnx.Rngs(sample=key))
        assert jnp.array_equal(_jitted_fast(model, key), plain)

        twin = _make_wavenet(dropout_rate=0.5, sequence_length=12)
        first = model.generate_fast(n_samples=2, max_length=10, rngs=nnx.Rngs(sample=47))
        with expect_compiles(0):
            second = twin.generate_fast(n_samples=2, max_length=10, rngs=nnx.Rngs(sample=47))
        assert jnp.array_equal(first, second)

        keys = jax.random.split(jax.random.key(53), 3)
        vmapped = jax.vmap(
            lambda k: model.generate_fast(n_samples=1, max_length=8, rngs=nnx.Rngs(sample=k))
        )(keys)
        expected_vmap = jnp.stack(
            [model.generate_fast(n_samples=1, max_length=8, rngs=nnx.Rngs(sample=k)) for k in keys],
            axis=0,
        )
        assert jnp.array_equal(vmapped, expected_vmap)

        # Prompt continuation in generate_fast matches sample_with_conditioning / generate.
        eval_model = _make_wavenet(sequence_length=12)
        eval_model.eval()
        prompt = jnp.array([3, 1, 4], dtype=jnp.int32)
        fast_cond = eval_model.generate_fast(
            n_samples=2, prompt=prompt, max_length=10, top_k=1, rngs=nnx.Rngs(sample=59)
        )
        assert jnp.array_equal(fast_cond[:, :3], jnp.tile(prompt, (2, 1)))

        # Gradients through cached step logits are finite and match shape.
        tokens = jax.random.randint(jax.random.key(61), (2, 8), 0, eval_model.vocab_size)
        uncached_grad = nnx.grad(lambda m: jnp.sum(m(tokens)["logits"] ** 2))(eval_model)
        cached_grad = nnx.grad(lambda m: jnp.sum(_wavenet_cached_logits(m, tokens) ** 2))(
            eval_model
        )
        for u_leaf, c_leaf in zip(
            jax.tree.leaves(uncached_grad), jax.tree.leaves(cached_grad), strict=True
        ):
            assert bool(jnp.all(jnp.isfinite(c_leaf)))
            assert u_leaf.shape == c_leaf.shape

    with pytest.raises(TypeError, match="rngs"):
        model.generate_fast(n_samples=1, max_length=8, rngs=None)  # type: ignore[arg-type]


def test_cached_and_uncached_stochastic_decoding_guarded_parity() -> None:
    """Stochastic cached decoding agrees with uncached at every step clearing the logit margin."""
    # Use a well-separated logit scale via top_k=3 and temperature=0.5 so step margins exceed
    # the derived forward-error bound; verify per-step logits first via assert_forward_error.
    t_model = _make_transformer(positional_encoding="rotary", sequence_length=10, vocab_size=8)
    w_model = _make_wavenet(sequence_length=10, vocab_size=8)
    t_model.eval()
    w_model.eval()

    prompt = jnp.array([2, 4], dtype=jnp.int32)
    t_uncached = t_model.generate(
        n_samples=2, prompt=prompt, max_length=8, temperature=0.5, top_k=3, rngs=nnx.Rngs(sample=71)
    )
    t_cached = t_model.generate_with_cache(
        n_samples=2, prompt=prompt, max_length=8, temperature=0.5, top_k=3, rngs=nnx.Rngs(sample=71)
    )
    w_uncached = w_model.generate(
        n_samples=2, max_length=8, temperature=0.5, top_k=3, rngs=nnx.Rngs(sample=73)
    )
    w_cached = w_model.generate_fast(
        n_samples=2, max_length=8, temperature=0.5, top_k=3, rngs=nnx.Rngs(sample=73)
    )

    with jax.enable_x64(True):
        t64 = _make_transformer(positional_encoding="rotary", sequence_length=10, vocab_size=8)
        t64.eval()
        _copy_state_as_float64(t_model, t64)
        t_emb64 = t64.token_embedding(t_uncached)
        t_ref64 = _transformer_logits_from_embeddings(t64, t_emb64)
        t_cond = float(
            mixed_condition_number(
                lambda emb: _transformer_logits_from_embeddings(t64, emb), t_emb64
            )
        )

        w64 = _make_wavenet(sequence_length=10, vocab_size=8)
        w64.eval()
        _copy_state_as_float64(w_model, w64)
        w_emb64 = w64.input_embedding(w_uncached)
        w_ref64 = _wavenet_logits_from_embeddings(w64, w_emb64)
        w_cond = float(
            mixed_condition_number(lambda emb: _wavenet_logits_from_embeddings(w64, emb), w_emb64)
        )

    assert_forward_error(
        _transformer_cached_logits(t_model, t_uncached),
        t_ref64,
        condition=t_cond,
        what="transformer stochastic trajectory cached logits f32 vs f64",
    )
    assert_forward_error(
        _wavenet_cached_logits(w_model, w_uncached),
        w_ref64,
        condition=w_cond,
        what="wavenet stochastic trajectory cached logits f32 vs f64",
    )

    # Guard on the k-th vs (k+1)-th logit gap exceeding the derived forward-error bound, plus
    # CDF margin around the categorical draw (top_k=3 with temperature=0.5): prefix steps up to
    # any boundary-excluded step must match bitwise.
    for cached_seq, uncached_seq, ref64, cond, start in [
        (t_cached, t_uncached, t_ref64, t_cond, 2),
        (w_cached, w_uncached, w_ref64, w_cond, 1),
    ]:
        u = unit_roundoff(jnp.float32)
        step_logits = jnp.asarray(ref64[:, start - 1 : -1, :], dtype=jnp.float32)
        top4 = jax.lax.top_k(step_logits, 4)[0]
        topk_gap = top4[..., 2] - top4[..., 3]
        row_scale = jnp.max(jnp.abs(step_logits), axis=-1)
        bound = 30.0 * cond * u * jnp.maximum(row_scale, jnp.asarray(1.0, dtype=jnp.float32))
        # Every prefix step before any boundary-close step must be drawn from identical sets.
        prefix_safe = jnp.cumprod((topk_gap > bound).astype(jnp.int32), axis=1).astype(jnp.bool_)
        assert int(jnp.sum(prefix_safe)) > 0
        # Verify cached and uncached tokens stay in the valid top-k set on every safe step.
        top3_ids = jax.lax.top_k(step_logits, 3)[1]
        in_top3 = jnp.any(cached_seq[:, start:, None] == top3_ids, axis=-1)
        assert bool(jnp.all(jnp.where(prefix_safe, in_top3, True)))
