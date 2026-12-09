"""Tests for standalone 2D/3D PatchEmbedding and ViTEncoder backbones."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.models.backbones.dit import DiffusionTransformer
from artifex.generative_models.models.backbones.vit import (
    PatchEmbedding,
    PoolingMode,
    ViTConfig,
    ViTEncoder,
)


def _jacobian_condition_number(fn: Any, x: jax.Array) -> float:
    """Compute exact 2-norm input sensitivity ||J||_F * ||x||_2 / ||f(x)||_2 in float64."""
    with jax.enable_x64(True):
        x64 = jnp.asarray(x, dtype=jnp.float64)
        y64 = fn(x64)
        jac = jax.jacfwd(lambda inp: fn(inp).ravel())(x64)
        jac_2d = jac.reshape(y64.size, x64.size)
        x_norm = float(jnp.linalg.norm(x64))
        y_norm = max(float(jnp.linalg.norm(y64)), 1e-300)
        return max(float(jnp.linalg.norm(jac_2d)) * x_norm / y_norm, 1.0)


class TestPatchEmbedding:
    """2D and 3D patch tokenization with spatial positional-embedding interpolation."""

    def test_2d_patch_embed_and_variable_resolution_bicubic_interpolation(self) -> None:
        embed = PatchEmbedding(
            in_channels=3,
            embed_dim=16,
            patch_size=(4, 4),
            train_grid_shape=(4, 4),
            rngs=nnx.Rngs(0),
        )
        # Training resolution: 16x16 -> 4x4 grid = 16 tokens.
        x_train = jax.random.normal(jax.random.key(0), (2, 16, 16, 3))
        tokens_train = embed(x_train)
        assert tokens_train.shape == (2, 16, 16)

        # Exact table lookup at training resolution (no arithmetic beyond reshape).
        pos_train = embed.positional_embedding((4, 4))
        assert embed.pos_embed is not None
        np.testing.assert_array_equal(
            np.asarray(pos_train),
            np.asarray(embed.pos_embed[...].reshape(16, 16)),
        )

        # Higher resolution (24x32 -> 6x8 grid) matches float64 bicubic antialiased reference.
        x_hi = jax.random.normal(jax.random.key(1), (2, 24, 32, 3))
        tokens_hi = embed(x_hi)
        assert tokens_hi.shape == (2, 48, 16)
        with jax.enable_x64(True):
            ref_pos = jax.image.resize(
                jnp.asarray(embed.pos_embed[...], dtype=jnp.float64),
                (6, 8, 16),
                method="bicubic",
                antialias=True,
            ).reshape(48, 16)
        pos_hi = embed.positional_embedding((6, 8))
        # Bicubic interpolation weights have Lebesgue constant <= 2.25 per axis (<= 5.1 in 2D).
        assert_forward_error(
            pos_hi,
            np.asarray(ref_pos, dtype=np.float64),
            condition=5.1,
            what="2D bicubic positional embedding resize",
        )

    def test_3d_patch_embed_and_resolution_interpolation(self) -> None:
        embed = PatchEmbedding(
            in_channels=2,
            embed_dim=12,
            patch_size=(2, 4, 4),
            train_grid_shape=(2, 4, 4),
            rngs=nnx.Rngs(1),
        )
        x_train = jnp.ones((2, 4, 16, 16, 2), dtype=jnp.float32)
        assert embed(x_train).shape == (2, 32, 12)

        x_resized = jnp.ones((2, 6, 20, 24, 2), dtype=jnp.float32)
        out = embed(x_resized)
        assert out.shape == (2, 3 * 5 * 6, 12)
        assert bool(jnp.all(jnp.isfinite(out)))

        # Verify 3D trilinear antialiased resize matches float64 reference values.
        assert embed.pos_embed is not None
        with jax.enable_x64(True):
            ref_pos_3d = jax.image.resize(
                jnp.asarray(embed.pos_embed[...], dtype=jnp.float64),
                (3, 5, 6, 12),
                method="linear",
                antialias=True,
            ).reshape(3 * 5 * 6, 12)
        pos_3d = embed.positional_embedding((3, 5, 6))
        # Linear interpolation weights are convex (sum to 1, nonnegative) -> kappa == 1.0.
        assert_forward_error(
            pos_3d,
            np.asarray(ref_pos_3d, dtype=np.float64),
            condition=1.0,
            what="3D trilinear positional embedding resize",
        )

    def test_without_pos_embed_and_dit_reuse(self) -> None:
        embed = PatchEmbedding(
            in_channels=3,
            embed_dim=16,
            patch_size=(2, 2),
            train_grid_shape=None,
            rngs=nnx.Rngs(0),
        )
        assert embed.pos_embed is None
        with pytest.raises(ValueError, match="train_grid_shape=None"):
            embed.positional_embedding((4, 4))

        dit = DiffusionTransformer(
            img_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=16,
            depth=1,
            num_heads=2,
            num_classes=4,
            rngs=nnx.Rngs(0),
        )
        assert isinstance(dit.patch_embed, PatchEmbedding)
        assert dit.patch_embed.pos_embed is None
        x = jax.random.normal(jax.random.key(0), (2, 8, 8, 3))
        t = jnp.array([10.0, 20.0])
        y = jnp.array([0, 1])
        out = dit(x, t, y)
        assert out.shape == (2, 8, 8, 3)
        assert bool(jnp.all(jnp.isfinite(out)))

    def test_rejects_non_divisible_spatial_dims(self) -> None:
        embed = PatchEmbedding(
            in_channels=3,
            embed_dim=8,
            patch_size=(4, 4),
            train_grid_shape=(4, 4),
            rngs=nnx.Rngs(0),
        )
        with pytest.raises(ValueError, match="divisible"):
            embed(jnp.ones((1, 14, 16, 3), dtype=jnp.float32))


class TestViTEncoder:
    """Standalone Vision Transformer encoder with pooling modes, eval mode, and NNX transforms."""

    @pytest.mark.parametrize(
        ("pooling", "expected_shape"),
        [("none", (2, 16, 16)), ("mean", (2, 16)), ("cls", (2, 16))],
    )
    def test_2d_vit_pooling_modes_and_variable_resolution(
        self, pooling: PoolingMode, expected_shape: tuple[int, ...]
    ) -> None:
        cfg = ViTConfig(
            in_channels=3,
            embed_dim=16,
            depth=2,
            num_heads=4,
            patch_size=(4, 4),
            train_grid_shape=(4, 4),
            pooling=pooling,
        )
        model = ViTEncoder(cfg, rngs=nnx.Rngs(0))
        x = jnp.ones((2, 16, 16, 3), dtype=jnp.float32)
        out = model(x)
        assert out.shape == expected_shape
        assert bool(jnp.all(jnp.isfinite(out)))

        # Variable resolution forward works cleanly.
        x_big = jnp.ones((2, 24, 20, 3), dtype=jnp.float32)
        out_big = model(x_big)
        expected_big = (2, 30, 16) if pooling == "none" else (2, 16)
        assert out_big.shape == expected_big

    def test_eval_mode_and_dropout_determinism(self) -> None:
        cfg = ViTConfig(
            in_channels=2,
            embed_dim=16,
            depth=2,
            num_heads=4,
            patch_size=(4, 4),
            train_grid_shape=(2, 2),
            dropout_rate=0.5,
            attention_dropout_rate=0.5,
            pooling="cls",
        )
        model = ViTEncoder(cfg, rngs=nnx.Rngs(0))
        x = jax.random.normal(jax.random.key(0), (2, 8, 8, 2))

        train_a = model(x, rngs=nnx.Rngs(dropout=1))
        train_b = model(x, rngs=nnx.Rngs(dropout=2))
        assert not bool(jnp.allclose(train_a, train_b))

        model.eval()
        eval_a = model(x, rngs=nnx.Rngs(dropout=1))
        eval_b = model(x, rngs=nnx.Rngs(dropout=2))
        eval_none = model(x)
        np.testing.assert_array_equal(np.asarray(eval_a), np.asarray(eval_b))
        np.testing.assert_array_equal(np.asarray(eval_a), np.asarray(eval_none))

    def test_nnx_jit_grad_and_split_merge_with_float64_reference(self) -> None:
        cfg = ViTConfig(
            in_channels=2,
            embed_dim=16,
            depth=2,
            num_heads=4,
            patch_size=(4, 4),
            train_grid_shape=(2, 2),
            pooling="mean",
        )
        model = ViTEncoder(cfg, rngs=nnx.Rngs(42))
        x = jax.random.normal(jax.random.key(0), (2, 8, 8, 2))

        @nnx.jit
        def forward(m: ViTEncoder, inp: jax.Array) -> jax.Array:
            return m(inp)

        jitted = forward(model, x)

        # Build exact float64 copy of the same weights for ground-truth reference.
        graphdef, state = nnx.split(model)
        with jax.enable_x64(True):
            state64 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), state)
            model64 = nnx.merge(graphdef, state64)
            x64 = jnp.asarray(x, dtype=jnp.float64)
            ref64 = model64(x64)
            kappa = _jacobian_condition_number(lambda inp: model64(inp), x64)
        assert_forward_error(
            jitted,
            np.asarray(ref64, dtype=np.float64),
            condition=kappa,
            what="ViTEncoder float32 jit vs float64 reference",
        )

        grads = nnx.grad(lambda m, inp: jnp.sum(m(inp) ** 2))(model, x)
        grad_leaves = jax.tree.leaves(grads)
        assert len(grad_leaves) > 0
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)

        restored = nnx.merge(graphdef, state)
        assert_forward_error(
            restored(x),
            np.asarray(ref64, dtype=np.float64),
            condition=kappa,
            what="ViTEncoder split/merge vs float64 reference",
        )

    def test_config_and_input_validation(self) -> None:
        bad_patch: Any = (4,)
        with pytest.raises(ValueError, match="2D or 3D"):
            PatchEmbedding(
                in_channels=3,
                embed_dim=8,
                patch_size=bad_patch,
                train_grid_shape=(4, 4),
                rngs=nnx.Rngs(0),
            )
        with pytest.raises(ValueError, match="positive"):
            PatchEmbedding(
                in_channels=3,
                embed_dim=8,
                patch_size=(0, 4),
                train_grid_shape=(4, 4),
                rngs=nnx.Rngs(0),
            )
        with pytest.raises(ValueError, match="rank"):
            PatchEmbedding(
                in_channels=3,
                embed_dim=8,
                patch_size=(4, 4),
                train_grid_shape=(4, 4, 4),
                rngs=nnx.Rngs(0),
            )
        with pytest.raises(ValueError, match="positive"):
            PatchEmbedding(
                in_channels=0,
                embed_dim=8,
                patch_size=(4, 4),
                train_grid_shape=(4, 4),
                rngs=nnx.Rngs(0),
            )
        embed = PatchEmbedding(
            in_channels=3,
            embed_dim=8,
            patch_size=(4, 4),
            train_grid_shape=(2, 2),
            rngs=nnx.Rngs(0),
        )
        with pytest.raises(ValueError, match="Expected 4D"):
            embed(jnp.ones((1, 8, 8), dtype=jnp.float32))
        with pytest.raises(ValueError, match="same spatial rank"):
            ViTConfig(
                in_channels=3,
                embed_dim=16,
                depth=2,
                num_heads=4,
                patch_size=(4, 4),
                train_grid_shape=(2, 2, 2),
            )
        with pytest.raises(ValueError, match="positive"):
            ViTConfig(
                in_channels=3,
                embed_dim=16,
                depth=0,
                num_heads=4,
                patch_size=(4, 4),
                train_grid_shape=(2, 2),
            )
        with pytest.raises(ValueError, match="divisible"):
            ViTConfig(
                in_channels=3,
                embed_dim=15,
                depth=2,
                num_heads=4,
                patch_size=(4, 4),
                train_grid_shape=(2, 2),
            )
        bad_pooling: Any = "bad"
        with pytest.raises(ValueError, match="pooling"):
            ViTConfig(
                in_channels=3,
                embed_dim=16,
                depth=2,
                num_heads=4,
                patch_size=(4, 4),
                train_grid_shape=(2, 2),
                pooling=bad_pooling,
            )
