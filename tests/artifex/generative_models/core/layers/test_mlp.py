"""Tests for Tree-Mode MLP, TabularResNetBlock, and ResidualMLP layers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing import TraceCounter

from artifex.generative_models.core.layers import (
    MLP,
    MLPConfig,
    ResidualMLP,
    ResidualMLPConfig,
    TabularResNetBlock,
    TabularResNetBlockConfig,
)


class TestTreeModeMLP:
    """Tests for Tree-Mode (graph=False) MLP."""

    def test_tree_mode_split_state_and_jit_vmap_grad(self) -> None:
        mlp = MLP(
            MLPConfig(
                hidden_dims=(16, 8),
                in_features=6,
                activation="silu",
                dropout_rate=0.25,
                use_layer_norm=True,
            ),
            rngs=nnx.Rngs(0),
        )
        graphdef, state = nnx.split(mlp)
        leaves = jax.tree_util.tree_leaves(state)
        assert len(leaves) > 0
        for leaf in leaves:
            assert isinstance(leaf, jax.Array)
        for dropout in mlp.dropouts:
            assert dropout.rngs is None

        x = jax.random.normal(jax.random.key(1), (4, 6), dtype=jnp.float32)
        rebuilt = nnx.merge(graphdef, state)
        rebuilt.eval()
        y_eager = rebuilt(x)
        assert y_eager.shape == (4, 8)
        assert bool(jnp.all(jnp.isfinite(y_eager)))

        counter = TraceCounter()
        jitted = jax.jit(counter.wrap(lambda m, inp: m(inp)))
        with counter.expect(new_traces=1):
            y_jit = jitted(rebuilt, x)
        with counter.expect(new_traces=0):
            jitted(rebuilt, x + 0.5)
        np.testing.assert_allclose(np.asarray(y_jit), np.asarray(y_eager), atol=1e-6)

        y_vmap = jax.vmap(lambda row: rebuilt(row[None, :])[0])(x)
        np.testing.assert_allclose(np.asarray(y_vmap), np.asarray(y_eager), atol=1e-5)

        mlp.train()
        y_t1 = mlp(x, rngs=nnx.Rngs(dropout=11))
        y_t2 = mlp(x, rngs=nnx.Rngs(dropout=22))
        assert not bool(jnp.allclose(y_t1, y_t2))
        mlp.eval()
        np.testing.assert_array_equal(np.asarray(mlp(x)), np.asarray(mlp(x)))

    def test_float64_finite_difference_gradient_parity(self) -> None:
        with jax.enable_x64(True):
            mlp = MLP(
                MLPConfig(
                    hidden_dims=(8, 4),
                    in_features=5,
                    activation="gelu",
                    use_layer_norm=True,
                ),
                rngs=nnx.Rngs(42),
            )
            mlp.eval()
            x = jax.random.normal(jax.random.key(3), (3, 5), dtype=jnp.float64)
            grad_x = jax.grad(lambda inp: jnp.sum(mlp(inp) ** 2))(x)
            eps = 1e-6
            fd = np.zeros_like(np.asarray(x))
            for i in range(x.shape[0]):
                for j in range(x.shape[1]):
                    e = jnp.zeros_like(x).at[i, j].set(eps)
                    fd[i, j] = float(
                        (jnp.sum(mlp(x + e) ** 2) - jnp.sum(mlp(x - e) ** 2)) / (2.0 * eps)
                    )
            np.testing.assert_allclose(np.asarray(grad_x), fd, rtol=1e-6, atol=1e-7)

    def test_validation_and_num_params(self) -> None:
        with pytest.raises(ValueError, match="hidden_dims"):
            MLPConfig(hidden_dims=(), in_features=4)
        with pytest.raises(ValueError, match="use_batch_norm and use_layer_norm"):
            MLPConfig(hidden_dims=(8,), in_features=4, use_batch_norm=True, use_layer_norm=True)
        with pytest.raises(ValueError, match="dropout_rate"):
            MLPConfig(hidden_dims=(8,), in_features=4, dropout_rate=1.0)
        mlp = MLP(MLPConfig(hidden_dims=(10, 5), in_features=4, use_bias=True), rngs=nnx.Rngs(0))
        assert mlp.get_num_params() == (4 * 10 + 10) + (10 * 5 + 5)


class TestTabularResNetBlockAndResidualMLP:
    """Tests for Gorishniy et al. (NeurIPS 2021) Pre-Norm TabularResNetBlock and ResidualMLP."""

    def test_tabular_resnet_block_identity_when_zero_weights_and_fd_grad(self) -> None:
        with jax.enable_x64(True):
            block = TabularResNetBlock(
                TabularResNetBlockConfig(
                    features=6,
                    hidden_features=12,
                    activation="silu",
                    norm="layer",
                    dropout_rate=0.0,
                ),
                rngs=nnx.Rngs(0),
            )
            block.eval()
            x = jax.random.normal(jax.random.key(5), (4, 6), dtype=jnp.float64)
            y = block(x)
            assert y.shape == (4, 6)

            grad_x = jax.grad(lambda inp: jnp.sum(block(inp) ** 2))(x)
            eps = 1e-6
            fd = np.zeros_like(np.asarray(x))
            for i in range(x.shape[0]):
                for j in range(x.shape[1]):
                    e = jnp.zeros_like(x).at[i, j].set(eps)
                    fd[i, j] = float(
                        (jnp.sum(block(x + e) ** 2) - jnp.sum(block(x - e) ** 2)) / (2.0 * eps)
                    )
            np.testing.assert_allclose(np.asarray(grad_x), fd, rtol=1e-6, atol=1e-7)

            block.linear2.kernel[...] = jnp.zeros_like(block.linear2.kernel[...])
            assert block.linear2.bias is not None
            block.linear2.bias[...] = jnp.zeros_like(block.linear2.bias[...])
            np.testing.assert_allclose(np.asarray(block(x)), np.asarray(x), atol=1e-12)

    def test_residual_mlp_representation_and_output_modes_and_jit(self) -> None:
        backbone = ResidualMLP(
            ResidualMLPConfig(
                in_features=8,
                hidden_dim=16,
                num_blocks=2,
                out_features=None,
                dropout_rate=0.2,
                norm="layer",
            ),
            rngs=nnx.Rngs(1),
        )
        for leaf in jax.tree_util.tree_leaves(nnx.state(backbone)):
            assert isinstance(leaf, jax.Array)
        x = jax.random.normal(jax.random.key(2), (5, 8), dtype=jnp.float32)

        backbone.train()
        h1 = backbone(x, rngs=nnx.Rngs(dropout=10))
        h2 = backbone(x, rngs=nnx.Rngs(dropout=20))
        assert h1.shape == (5, 16)
        assert not bool(jnp.allclose(h1, h2))

        backbone.eval()
        counter = TraceCounter()
        jitted = jax.jit(counter.wrap(lambda m, inp: m(inp)))
        with counter.expect(new_traces=1):
            he = jitted(backbone, x)
        with counter.expect(new_traces=0):
            jitted(backbone, x * 2.0)
        np.testing.assert_allclose(np.asarray(he), np.asarray(backbone(x)), atol=1e-6)

        head_model = ResidualMLP(
            ResidualMLPConfig(
                in_features=8,
                hidden_dim=16,
                num_blocks=2,
                out_features=3,
                norm="batch",
            ),
            rngs=nnx.Rngs(7),
        )
        head_model.eval()
        out = head_model(x)
        assert out.shape == (5, 3)
        assert head_model.get_num_params() > 0

        with pytest.raises(ValueError, match="num_blocks"):
            ResidualMLPConfig(in_features=8, hidden_dim=16, num_blocks=0)
        with pytest.raises(ValueError, match="norm"):
            TabularResNetBlockConfig(features=8, norm="invalid")  # type: ignore[arg-type]

        # Precision and param_dtype forwarding through ResidualMLP and TabularResNetBlock.
        with jax.enable_x64(True):
            model64 = ResidualMLP(
                ResidualMLPConfig(
                    in_features=6,
                    hidden_dim=12,
                    num_blocks=2,
                    out_features=3,
                    dtype=jnp.float64,
                    param_dtype=jnp.float64,
                    precision=jax.lax.Precision.HIGHEST,
                ),
                rngs=nnx.Rngs(9),
            )
            assert model64.input_proj.precision == jax.lax.Precision.HIGHEST
            assert model64.input_proj.kernel[...].dtype == jnp.float64
            assert model64.output_proj is not None
            assert model64.output_proj.precision == jax.lax.Precision.HIGHEST
            for blk in model64.blocks:
                assert blk.linear1.precision == jax.lax.Precision.HIGHEST
                assert blk.linear2.precision == jax.lax.Precision.HIGHEST
                assert blk.linear1.kernel[...].dtype == jnp.float64
            y64 = model64(jnp.ones((4, 6), dtype=jnp.float64))
            assert y64.dtype == jnp.float64 and y64.shape == (4, 3)
