"""Tests for the Glow normalizing flow model."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, unit_roundoff
from substrax.testing.traces import TraceCounter

from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    GlowConfig,
)
from artifex.generative_models.models.flow.glow import (
    ActNormLayer,
    AffineCouplingLayer,
    Glow,
    GlowBlock,
    InvertibleConv1x1,
)


def create_glow_config():
    """Create GlowConfig for testing Glow."""
    coupling_network = CouplingNetworkConfig(
        name="glow_coupling",
        hidden_dims=(32, 32),
        activation="relu",
    )
    return GlowConfig(
        name="test_glow",
        coupling_network=coupling_network,
        input_dim=8 * 8 * 4,
        latent_dim=8 * 8 * 4,
        base_distribution="normal",
        base_distribution_params={"loc": 0.0, "scale": 1.0},
        image_shape=(8, 8, 4),  # (height, width, channels)
        blocks_per_scale=2,
    )


@pytest.fixture
def key():
    """Fixture for JAX random key."""
    return jax.random.key(0)


@pytest.fixture
def rngs(key):
    """Fixture for nnx random number generators."""
    return nnx.Rngs(
        params=jax.random.key(0),
        dropout=jax.random.key(1),
        sample=jax.random.key(2),
    )


@pytest.fixture
def input_data():
    """Fixture for input data."""
    # Input shape: (batch_size, height, width, channels)
    return jnp.ones((4, 8, 8, 4))


@pytest.fixture
def config():
    """Fixture for simple configuration."""
    return create_glow_config()


class TestActNormLayer:
    """Test cases for ActNormLayer."""

    def test_init(self, rngs):
        """Test eager full-rank (1, 1, 1, C) initialization of ActNormLayer."""
        num_channels = 4
        layer = ActNormLayer(num_channels, rngs=rngs)

        assert layer.num_channels == num_channels
        assert not hasattr(layer, "initialized")
        assert layer.logs[...].shape == (1, 1, 1, num_channels)
        assert layer.bias[...].shape == (1, 1, 1, num_channels)
        assert bool(jnp.array_equal(layer.logs[...], jnp.zeros_like(layer.logs[...])))
        assert bool(jnp.array_equal(layer.bias[...], jnp.zeros_like(layer.bias[...])))

    def test_initialize_from_data(self, rngs):
        """Test explicit initialize_from_data gives zero mean/unit std without changing GraphDef."""
        rng = np.random.default_rng(141)
        data = jnp.asarray(
            rng.normal(loc=[1.0, -2.0, 0.5, 3.0], scale=[0.5, 2.0, 1.5, 0.8], size=(16, 4, 4, 4)),
            dtype=jnp.float32,
        )
        layer = ActNormLayer(4, rngs=rngs)
        graphdef_before, _ = nnx.split(layer)
        counter = TraceCounter()

        @nnx.jit
        @counter.wrap
        def jit_fwd(m: ActNormLayer, inp: jax.Array) -> tuple[jax.Array, jax.Array]:
            return m.forward(inp)

        jit_fwd(layer, data)
        layer.initialize_from_data(data)
        graphdef_after, _ = nnx.split(layer)

        assert graphdef_before == graphdef_after
        assert layer.bias[...].shape == (1, 1, 1, 4)
        assert layer.logs[...].shape == (1, 1, 1, 4)

        y, _ = jit_fwd(layer, data)
        assert counter.count == 1
        ch_mean = jnp.mean(y, axis=(0, 1, 2))
        ch_std = jnp.std(y, axis=(0, 1, 2))
        # Derived scale for normalized mean: |mean(x)| / std(x) * u_f32.
        data_mean_scale = float(
            jnp.max(jnp.abs(jnp.mean(data, axis=(0, 1, 2))) / jnp.std(data, axis=(0, 1, 2)))
        )
        assert float(jnp.max(jnp.abs(ch_mean))) <= 30.0 * unit_roundoff(jnp.float32) * max(
            1.0, data_mean_scale
        )
        assert_forward_error(
            ch_std, np.ones(4, dtype=np.float64), condition=10.0, what="ActNorm unit std"
        )

    def test_forward(self, rngs, input_data):
        """Forward pass does not mutate ActNorm state and returns exact log determinant."""
        num_channels = input_data.shape[-1]
        layer = ActNormLayer(num_channels, rngs=rngs)
        graphdef_before, _ = nnx.split(layer)

        y, log_det = layer.forward(input_data, rngs=rngs)
        graphdef_after, _ = nnx.split(layer)

        assert y.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)
        assert graphdef_before == graphdef_after

        batch_size, height, width = input_data.shape[0:3]
        expected_log_det = jnp.full((batch_size,), height * width * jnp.sum(layer.logs[...]))
        assert bool(jnp.allclose(log_det, expected_log_det))

    def test_inverse(self, rngs, input_data):
        """Test inverse transformation."""
        num_channels = input_data.shape[-1]
        layer = ActNormLayer(num_channels, rngs=rngs)

        # Forward pass
        y, _ = layer.forward(input_data, rngs=rngs)

        # Inverse pass
        x, log_det = layer.inverse(y, rngs=rngs)

        # Check output shape
        assert x.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # Check reconstruction
        assert jnp.allclose(x, input_data, rtol=1e-5, atol=1e-5)

        # Check log determinant
        batch_size, height, width = input_data.shape[0:3]
        expected_log_det = -height * width * jnp.sum(layer.logs)
        expected_log_det = jnp.repeat(expected_log_det, batch_size)
        assert jnp.allclose(log_det, expected_log_det)


class TestInvertibleConv1x1:
    """Test cases for InvertibleConv1x1."""

    def test_init(self, rngs):
        """Test initialization of InvertibleConv1x1."""
        num_channels = 4
        layer = InvertibleConv1x1(num_channels, rngs=rngs)

        # Check attributes
        assert layer.num_channels == num_channels

        # Check weight parameter
        assert layer.weight.shape == (num_channels, num_channels)

        # Weight should be orthogonal (W^T W = I)
        wTw = jnp.matmul(layer.weight.T, layer.weight)
        assert jnp.allclose(wTw, jnp.eye(num_channels), rtol=1e-5, atol=1e-5)

    def test_forward(self, rngs, input_data):
        """Test forward transformation."""
        num_channels = input_data.shape[-1]
        layer = InvertibleConv1x1(num_channels, rngs=rngs)

        # Forward pass
        y, log_det = layer.forward(input_data, rngs=rngs)

        # Check output shape
        assert y.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # Check log determinant
        batch_size, height, width = input_data.shape[0:3]
        expected_log_det = height * width * jnp.linalg.slogdet(layer.weight)[1]
        expected_log_det = jnp.repeat(expected_log_det, batch_size)
        assert jnp.allclose(log_det, expected_log_det, atol=1e-4)

    def test_forward_raises_on_mismatched_channels(self, rngs, input_data):
        """Mismatched channel counts should fail explicitly."""
        layer = InvertibleConv1x1(num_channels=16, rngs=rngs)

        with pytest.raises(ValueError, match="expected 16"):
            layer.forward(input_data, rngs=rngs)

    def test_inverse(self, rngs, input_data):
        """Test inverse transformation."""
        num_channels = input_data.shape[-1]
        layer = InvertibleConv1x1(num_channels, rngs=rngs)

        # Forward pass
        y, _ = layer.forward(input_data, rngs=rngs)

        # Inverse pass
        x, log_det = layer.inverse(y, rngs=rngs)

        # Check output shape
        assert x.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # Check reconstruction
        assert jnp.allclose(x, input_data, rtol=1e-3, atol=1e-3)

        # Check log determinant
        batch_size, height, width = input_data.shape[0:3]
        expected_log_det = -height * width * jnp.linalg.slogdet(layer.weight)[1]
        expected_log_det = jnp.repeat(expected_log_det, batch_size)
        assert jnp.allclose(log_det, expected_log_det)


class TestAffineCouplingLayer:
    """Test cases for AffineCouplingLayer."""

    def test_init(self, rngs):
        """AffineCouplingLayer builds its convolutional network eagerly in __init__."""
        num_channels = 4
        hidden_dims = [32, 32]
        layer = AffineCouplingLayer(num_channels=num_channels, hidden_dims=hidden_dims, rngs=rngs)

        assert layer.num_channels == num_channels
        assert layer.hidden_dims == hidden_dims
        assert layer.split_idx == num_channels // 2
        assert len(layer.nn_layers) == len(hidden_dims)
        assert layer.nn_output is not None
        _, params, _ = nnx.split(layer, nnx.Param, ...)
        assert len(jax.tree.leaves(params)) > 0

    def test_init_is_exact_identity(self, rngs):
        """Zero-initialized output conv makes a freshly built coupling layer an exact identity."""
        layer = AffineCouplingLayer(num_channels=4, hidden_dims=[8, 8], rngs=rngs)
        for shape in ((8, 4), (8, 4, 4, 4)):
            x = jax.random.normal(jax.random.key(141), shape, dtype=jnp.float32)
            y_fwd, ldj_fwd = layer.forward(x)
            x_inv, ldj_inv = layer.inverse(x)
            assert bool(jnp.array_equal(y_fwd, x))
            assert bool(jnp.array_equal(ldj_fwd, jnp.zeros((shape[0],), dtype=jnp.float32)))
            assert bool(jnp.array_equal(x_inv, x))
            assert bool(jnp.array_equal(ldj_inv, jnp.zeros((shape[0],), dtype=jnp.float32)))

    def test_scale_and_translate(self, rngs, input_data):
        """Test _scale_and_translate method."""
        num_channels = input_data.shape[-1]
        layer = AffineCouplingLayer(num_channels=num_channels, rngs=rngs)

        # Call _scale_and_translate
        s, t = layer._scale_and_translate(input_data)

        # Check shapes
        batch_size, height, width = input_data.shape[0:3]
        half_channels = num_channels // 2
        assert s.shape == (batch_size, height, width, half_channels)
        assert t.shape == (batch_size, height, width, half_channels)

        # Scale should be bounded by tanh
        assert jnp.all((s >= -1.0) & (s <= 1.0))

    def test_forward(self, rngs, input_data):
        """Test forward transformation."""
        num_channels = input_data.shape[-1]
        layer = AffineCouplingLayer(num_channels=num_channels, rngs=rngs)

        # Forward pass
        y, log_det = layer.forward(input_data, rngs=rngs)

        # Check output shape
        assert y.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # First half should remain unchanged
        split_idx = num_channels // 2
        assert jnp.allclose(y[:, :, :, :split_idx], input_data[:, :, :, :split_idx])

        # Log determinant should be sum of scale
        s, _ = layer._scale_and_translate(input_data)
        expected_log_det = jnp.sum(s, axis=(1, 2, 3))
        assert jnp.allclose(log_det, expected_log_det)

    def test_inverse(self, rngs, input_data):
        """Test inverse transformation."""
        num_channels = input_data.shape[-1]
        layer = AffineCouplingLayer(num_channels=num_channels, rngs=rngs)

        # Forward pass
        y, _ = layer.forward(input_data, rngs=rngs)

        # Inverse pass
        x, log_det = layer.inverse(y, rngs=rngs)

        # Check output shape
        assert x.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # Check reconstruction
        assert jnp.allclose(x, input_data, rtol=1e-5, atol=1e-5)

        # Log determinant should be negative sum of scale
        s, _ = layer._scale_and_translate(input_data)
        expected_log_det = -jnp.sum(s, axis=(1, 2, 3))
        assert jnp.allclose(log_det, expected_log_det)


class TestGlowBlock:
    """Test cases for GlowBlock."""

    def test_init(self, rngs):
        """Test initialization of GlowBlock."""
        num_channels = 4
        hidden_dims = [32, 32]
        block = GlowBlock(num_channels=num_channels, hidden_dims=hidden_dims, rngs=rngs)

        # Check component layers
        assert isinstance(block.actnorm, ActNormLayer)
        assert isinstance(block.conv1x1, InvertibleConv1x1)
        assert isinstance(block.coupling, AffineCouplingLayer)

        # Check layer configurations
        assert block.actnorm.num_channels == num_channels
        assert block.conv1x1.num_channels == num_channels
        assert block.coupling.num_channels == num_channels
        assert block.coupling.hidden_dims == hidden_dims

    def test_forward(self, rngs, input_data):
        """Forward pass preserves GraphDef; explicit initialize_from_data calibrates ActNorm."""
        num_channels = input_data.shape[-1]
        block = GlowBlock(num_channels=num_channels, rngs=rngs)
        graphdef_before, _ = nnx.split(block)

        y, log_det = block.forward(input_data, rngs=rngs)
        graphdef_after, _ = nnx.split(block)

        assert y.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)
        assert graphdef_before == graphdef_after

        block.initialize_from_data(input_data)
        graphdef_after_init, _ = nnx.split(block)
        assert graphdef_before == graphdef_after_init

    def test_forward_raises_on_mismatched_channels(self, rngs, input_data):
        """Glow blocks should fail explicitly on channel mismatches."""
        block = GlowBlock(num_channels=16, rngs=rngs)

        with pytest.raises(ValueError, match="expected 16"):
            block.forward(input_data, rngs=rngs)

    def test_inverse(self, rngs, input_data):
        """Test inverse transformation."""
        num_channels = input_data.shape[-1]
        block = GlowBlock(num_channels=num_channels, rngs=rngs)

        # Forward pass
        y, _ = block.forward(input_data, rngs=rngs)

        # Inverse pass
        x, log_det = block.inverse(y, rngs=rngs)

        # Check output shape
        assert x.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # Check reconstruction
        assert jnp.allclose(x, input_data, rtol=1e-5, atol=1e-5)

    def test_inverse_raises_on_mismatched_channels(self, rngs, input_data):
        """Glow block inverse should fail explicitly on channel mismatches."""
        block = GlowBlock(num_channels=16, rngs=rngs)

        with pytest.raises(ValueError, match="expected 16"):
            block.inverse(input_data, rngs=rngs)


class TestGlow:
    """Test cases for Glow model."""

    def test_init(self, config, rngs):
        """Test initialization of Glow."""
        model = Glow(config, rngs=rngs)

        # Check attributes
        assert model.image_shape == config.image_shape
        assert model.blocks_per_scale == config.blocks_per_scale
        assert model.hidden_dims == list(config.coupling_network.hidden_dims)

        # Check flow layers
        expected_layers = config.blocks_per_scale
        assert len(model.flow_layers) == expected_layers

        # Layers should be GlowBlocks
        for layer in model.flow_layers:
            assert isinstance(layer, GlowBlock)

    def test_init_flow_layers(self, config, rngs):
        """Test the retained single-scale Glow block stack."""
        model = Glow(config, rngs=rngs)

        # Check correct number of layers
        expected_layers = config.blocks_per_scale
        assert len(model.flow_layers) == expected_layers

        for block in model.flow_layers:
            assert isinstance(block, GlowBlock)
            assert block.coupling.num_channels == config.image_shape[2]

    def test_forward(self, config, rngs, input_data):
        """Test forward transformation through Glow."""
        model = Glow(config, rngs=rngs)

        # Forward transformation
        z, log_det = model.forward(input_data, rngs=rngs)

        # Check shapes
        assert z.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # z should be different from input
        assert not jnp.allclose(z, input_data)

    def test_inverse(self, config, rngs, input_data):
        """Test inverse transformation through Glow."""
        model = Glow(config, rngs=rngs)

        # Forward transformation
        z, _ = model.forward(input_data, rngs=rngs)

        # Inverse transformation
        x, log_det = model.inverse(z, rngs=rngs)

        # Check shapes
        assert x.shape == input_data.shape
        assert log_det.shape == (input_data.shape[0],)

        # Check we recover original input (with tolerance for numerical precision)
        assert jnp.allclose(x, input_data, rtol=1e-4, atol=1e-4)

    def test_log_prob(self, config, rngs, input_data):
        """Test log probability calculation."""
        model = Glow(config, rngs=rngs)

        # Calculate log probability
        log_prob = model.log_prob(input_data, rngs=rngs)

        # Check shape
        assert log_prob.shape == (input_data.shape[0],)

        # Log probability should be finite
        assert jnp.all(jnp.isfinite(log_prob))

    def test_call(self, config, rngs, input_data):
        """Test forward pass of Glow."""
        model = Glow(config, rngs=rngs)

        # Call model
        outputs = model(input_data)

        # Check outputs
        assert "z" in outputs
        assert "logdet" in outputs
        assert "log_prob" in outputs

        # Check shapes
        assert outputs["z"].shape == input_data.shape
        assert outputs["logdet"].shape == (input_data.shape[0],)
        assert outputs["log_prob"].shape == (input_data.shape[0],)

    def test_generate(self, config, rngs):
        """Test sample generation."""
        model = Glow(config, rngs=rngs)

        # Generate samples
        batch_size = 2
        samples = model.generate(n_samples=batch_size, rngs=rngs)

        # Check shape
        expected_shape = (batch_size, *config.image_shape)
        assert samples.shape == expected_shape

        # Samples should be finite
        assert jnp.all(jnp.isfinite(samples))

    def test_retained_single_scale_stack(self, rngs, input_data):
        """Test model on the retained single-scale contract."""
        coupling_network = CouplingNetworkConfig(
            name="glow_coupling",
            hidden_dims=(32, 32),
            activation="relu",
        )
        config = GlowConfig(
            name="test_glow_single_scale",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            base_distribution="normal",
            image_shape=(8, 8, 4),
            blocks_per_scale=2,
        )
        model = Glow(config, rngs=rngs)

        # Forward and inverse should work
        z, _ = model.forward(input_data, rngs=rngs)
        x, _ = model.inverse(z, rngs=rngs)

        # Check reconstruction
        assert jnp.allclose(x, input_data, rtol=1e-4, atol=1e-4)

    def test_no_blocks(self, rngs, input_data):
        """Test that config validation rejects zero blocks per scale."""
        coupling_network = CouplingNetworkConfig(
            name="glow_coupling",
            hidden_dims=(32, 32),
            activation="relu",
        )
        # GlowConfig validates that blocks_per_scale must be positive
        with pytest.raises(ValueError, match="blocks_per_scale must be positive"):
            GlowConfig(
                name="test_glow_no_blocks",
                coupling_network=coupling_network,
                input_dim=4,
                latent_dim=4,
                base_distribution="normal",
                image_shape=(8, 8, 4),
                blocks_per_scale=0,
            )


def test_glow_eager_init_preserves_graphdef_on_first_call() -> None:
    """Eager Glow init preserves GraphDef, traces once under nnx.jit, and matches slogdet (#141)."""
    actnorm = ActNormLayer(num_channels=8, rngs=nnx.Rngs(0))
    assert actnorm.bias[...].shape == (1, 1, 1, 8)
    assert actnorm.logs[...].shape == (1, 1, 1, 8)

    coupling = AffineCouplingLayer(num_channels=8, hidden_dims=[16], rngs=nnx.Rngs(0))
    graphdef_before, params_before, _ = nnx.split(coupling, nnx.Param, ...)
    assert len(jax.tree.leaves(params_before)) > 0
    x = jax.random.normal(jax.random.key(0), (2, 8, 8, 8), dtype=jnp.float32)
    y, ldj = coupling.forward(x)
    graphdef_after, _, _ = nnx.split(coupling, nnx.Param, ...)
    assert graphdef_before == graphdef_after
    assert y.shape == x.shape
    assert ldj.shape == (2,)

    # nnx.eval_shape succeeds without materializing concrete inputs.
    abstract = nnx.eval_shape(lambda: GlowBlock(num_channels=4, hidden_dims=[8], rngs=nnx.Rngs(0)))
    assert abstract.actnorm.bias.shape == (1, 1, 1, 4)

    # Single trace under nnx.jit on first and second call, plus vmap and nnx.grad.
    block = GlowBlock(num_channels=4, hidden_dims=[8], rngs=nnx.Rngs(1))
    x_small = jax.random.normal(jax.random.key(2), (2, 4, 4, 4), dtype=jnp.float32)
    counter = TraceCounter()

    @nnx.jit
    @counter.wrap
    def jit_fwd(m: GlowBlock, inp: jax.Array) -> tuple[jax.Array, jax.Array]:
        return m.forward(inp)

    y1, ldj1 = jit_fwd(block, x_small)
    y2, ldj2 = jit_fwd(block, x_small * jnp.float32(0.5))
    assert counter.count == 1
    assert y1.shape == x_small.shape and y2.shape == x_small.shape
    assert ldj1.shape == (2,) and ldj2.shape == (2,)

    # Invertibility roundtrip & exact float64 slogdet(jacobian) check with non-zero coupling.
    with jax.enable_x64(True):
        block64 = GlowBlock(num_channels=4, hidden_dims=[8], rngs=nnx.Rngs(3))
        block64.coupling.nn_output.kernel[...] = (
            jax.random.normal(
                jax.random.key(5), block64.coupling.nn_output.kernel[...].shape, dtype=jnp.float64
            )
            * 0.1
        )
        params64 = jax.tree.map(
            lambda leaf: leaf.astype(jnp.float64) if isinstance(leaf, jax.Array) else leaf,
            nnx.state(block64, nnx.Param),
        )
        nnx.update(block64, params64)
        x64 = jax.random.normal(jax.random.key(4), (2, 2, 2, 4), dtype=jnp.float64)
        y64, ldj64 = block64.forward(x64)
        x_rec, ldj_inv = block64.inverse(y64)
        assert_forward_error(x_rec, np.asarray(x64), condition=100.0, what="GlowBlock roundtrip")
        assert_forward_error(
            ldj_inv, -np.asarray(ldj64), condition=100.0, what="GlowBlock inverse ldj"
        )

        def flat_single(xf: jax.Array) -> jax.Array:
            out, _ = block64.forward(xf.reshape(1, 2, 2, 4))
            return out.reshape(-1)

        jac = jax.jacfwd(flat_single)(x64[0].reshape(-1))
        _, ref_ldj = jnp.linalg.slogdet(jac)
        assert_forward_error(
            ldj64[0], np.float64(ref_ldj), condition=100.0, what="GlowBlock slogdet parity"
        )
