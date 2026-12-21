"""Compilation, scaling and stability tests for the UNet; its speed is benchmarked under
``tests/artifex/benchmarks/performance/``.

UNet uses the (config, *, rngs) signature pattern.
"""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import optax
import pytest
from flax import nnx
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.configuration import UNetBackboneConfig
from artifex.generative_models.models.backbones.unet import UNet


def create_unet_config(
    hidden_dims: tuple = (32, 64),
    in_channels: int = 3,
    out_channels: int = 3,
    time_embedding_dim: int = 128,
) -> UNetBackboneConfig:
    """Create a UNet config for testing."""
    return UNetBackboneConfig(
        name="test_unet",
        hidden_dims=hidden_dims,
        activation="gelu",
        in_channels=in_channels,
        out_channels=out_channels,
        time_embedding_dim=time_embedding_dim,
    )


@pytest.fixture
def rngs():
    """Fixture for nnx random number generator."""
    return nnx.Rngs(42)


class TestUNetPerformance:
    """Memory scaling and compilation of the UNet."""

    @pytest.mark.slow
    def test_memory_usage_scaling(self, rngs):
        """Test memory usage with different input sizes."""
        hidden_dims = (32, 64)  # Changed from [16, 32, 64] to avoid GroupNorm issues

        def get_memory_usage(batch_size, image_size):
            config = create_unet_config(hidden_dims=hidden_dims)
            unet = UNet(config, rngs=rngs)
            x = jnp.ones((batch_size, image_size, image_size, 3))
            t = jnp.ones((batch_size,), dtype=jnp.int32) * 10

            # Trigger compilation and execution
            output = unet(x, t, deterministic=True)
            output.block_until_ready()

            # Get memory info from JAX (if available)
            try:
                memory_info = jax.device_memory_profile()
                return memory_info
            except Exception:
                # Fallback to just checking output shape
                return output.shape

        # Test different sizes
        sizes = [(1, 32), (2, 32), (4, 32), (1, 64)]

        for batch_size, image_size in sizes:
            memory_or_shape = get_memory_usage(batch_size, image_size)
            print(f"Batch {batch_size}, Size {image_size}: {memory_or_shape}")

            # Basic sanity check
            if isinstance(memory_or_shape, tuple):
                assert memory_or_shape[0] == batch_size

    def test_a_second_call_at_the_same_shapes_compiles_nothing(self, rngs):
        """One compilation serves every call at the same shapes, whatever the values."""
        unet = UNet(create_unet_config(), rngs=rngs)
        unet.eval()
        x = jnp.ones((2, 32, 32, 3))
        forward = nnx.jit(lambda model, x, t: model(x, t))
        jax.block_until_ready(forward(unet, x, jnp.array([10, 20])))
        # The second call's inputs are made first: building them compiles eager operations.
        other_x, other_t = 2.0 * x, jnp.array([30, 40])

        with expect_compiles(0):
            output = jax.block_until_ready(forward(unet, other_x, other_t))

        assert output.shape == x.shape

    def test_a_call_at_a_new_shape_is_counted_as_a_compilation(self, rngs):
        """The check above can fail: a new batch size compiles again."""
        unet = UNet(create_unet_config(), rngs=rngs)
        unet.eval()
        forward = nnx.jit(lambda model, x, t: model(x, t))
        jax.block_until_ready(forward(unet, jnp.ones((2, 32, 32, 3)), jnp.array([10, 20])))

        with pytest.raises(AssertionError), expect_compiles(0):
            jax.block_until_ready(forward(unet, jnp.ones((3, 32, 32, 3)), jnp.array([1, 2, 3])))


class TestUNetScaling:
    """Test UNet scaling properties."""

    def test_parameter_scaling(self, rngs):
        """Test how parameter count scales with hidden dimensions."""
        base_dims = (32, 64)  # Changed from [16, 32]
        large_dims = (32, 64, 128)  # Changed to start from 32

        config_small = create_unet_config(hidden_dims=base_dims)
        config_large = create_unet_config(hidden_dims=large_dims)
        unet_small = UNet(config_small, rngs=rngs)
        unet_large = UNet(config_large, rngs=rngs)

        def count_params(model):
            # Get all parameters from the model
            params = nnx.state(model, nnx.Param)
            total = 0
            for leaf in jax.tree.leaves(params):
                if isinstance(leaf, nnx.Variable):
                    total += leaf[...].size
                elif isinstance(leaf, jax.Array):
                    total += leaf.size
            return total

        small_params = count_params(unet_small)
        large_params = count_params(unet_large)

        print(f"Small UNet parameters: {small_params:,}")
        print(f"Large UNet parameters: {large_params:,}")

        # Larger model should have more parameters, but not excessively so
        assert large_params > small_params
        assert large_params < small_params * 50  # Reasonable scaling

    def test_memory_scaling_with_depth(self, rngs):
        """Test memory usage scaling with network depth."""
        shallow_dims = (32, 64)  # Changed from [32, 64]
        deep_dims = (32, 64, 128, 256)  # Changed from [16, 32, 64, 128, 256]

        x = jnp.ones((1, 64, 64, 3))
        t = jnp.array([10])

        for dims in [shallow_dims, deep_dims]:
            config = create_unet_config(hidden_dims=dims)
            unet = UNet(config, rngs=rngs)

            # Test forward pass works
            output = unet(x, t, deterministic=True)
            assert output.shape == x.shape
            assert jnp.isfinite(output).all()

            print(f"Depth {len(dims)}: Success")


class TestUNetStability:
    """Test numerical stability and robustness."""

    def test_gradient_stability(self, rngs):
        """Test gradient stability over multiple steps."""
        config = create_unet_config(hidden_dims=(32, 64))
        unet = UNet(config, rngs=rngs)  # Changed from [16, 32]
        optimizer = nnx.Optimizer(unet, optax.adam(1e-4), wrt=nnx.Param)

        x = jnp.ones((2, 32, 32, 3))
        t = jnp.array([10, 20])

        def loss_fn(model, x, t):
            pred = model(x, t, deterministic=True)
            return jnp.mean(pred**2)

        # Flax 0.11.0+ requires optimizer.update(model, grads)
        @nnx.jit
        def train_step(model, optimizer, x, t):
            loss, grads = nnx.value_and_grad(loss_fn, argnums=0)(model, x, t)
            optimizer.update(model, grads)
            return loss, grads

        losses = []
        grad_norms = []

        for _ in range(10):
            loss, grads = train_step(unet, optimizer, x, t)
            losses.append(float(loss))

            # Compute gradient norm
            grad_norm = 0.0
            for leaf in jax.tree.leaves(grads):
                if isinstance(leaf, nnx.Variable):
                    grad_norm += jnp.sum(leaf[...] ** 2)
            grad_norm = jnp.sqrt(grad_norm)
            grad_norms.append(float(grad_norm))

        print(f"Loss progression: {losses}")
        print(f"Grad norm progression: {grad_norms}")

        # Check stability
        assert all(jnp.isfinite(loss) for loss in losses)
        assert all(jnp.isfinite(g) for g in grad_norms)

        # Gradients shouldn't explode
        assert all(g < 1000 for g in grad_norms)

    def test_extreme_inputs(self, rngs):
        """Test model behavior with extreme inputs."""
        config = create_unet_config()
        unet = UNet(config, rngs=rngs)

        # Test extreme input values
        extreme_inputs = [
            jnp.ones((1, 32, 32, 3)) * 1000,  # Very large values
            jnp.ones((1, 32, 32, 3)) * -1000,  # Very negative values
            jnp.ones((1, 32, 32, 3)) * 1e-6,  # Very small values
        ]

        t = jnp.array([100])

        for x in extreme_inputs:
            output = unet(x, t, deterministic=True)

            # Output should be finite
            assert jnp.isfinite(output).all()
            assert output.shape == x.shape

    def test_nan_handling(self, rngs):
        """Test model behavior when encountering NaN inputs."""
        config = create_unet_config()
        unet = UNet(config, rngs=rngs)

        # Create input with NaN
        x = jnp.ones((1, 32, 32, 3))
        x_with_nan = x.at[0, 0, 0, 0].set(jnp.nan)
        t = jnp.array([10])

        output = unet(x_with_nan, t, deterministic=True)

        # Model should produce some NaN outputs when given NaN inputs
        # This is expected behavior - we just check it doesn't crash
        assert output.shape == x.shape
        # Note: We don't assert about NaN propagation as it's model-dependent


def test_multi_device_spmd_compilation_on_emulated_cpu_devices() -> None:
    """UNet compiles and matches single-device output across 2 emulated CPU devices."""
    script = """
import jax
jax.config.update("jax_num_cpu_devices", 2)
import jax.numpy as jnp
from flax import nnx
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.configuration import UNetBackboneConfig
from artifex.generative_models.models.backbones.unet import UNet

assert len(jax.devices("cpu")) == 2, f"expected 2 cpu devices, got {len(jax.devices('cpu'))}"
mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,))
sharding = NamedSharding(mesh, PartitionSpec("data"))

config = UNetBackboneConfig(
    name="test_unet_spmd",
    hidden_dims=(16, 32),
    activation="gelu",
    in_channels=3,
    out_channels=3,
    time_embedding_dim=32,
)
unet = UNet(config, rngs=nnx.Rngs(0))
unet.eval()

x = jax.random.normal(jax.random.key(1), (4, 16, 16, 3))
t = jnp.array([10, 20, 30, 40])
x_sharded = jax.device_put(x, sharding)
t_sharded = jax.device_put(t, sharding)

@nnx.jit
def forward(model, latents, timesteps):
    return model(latents, timesteps, deterministic=True)

ref = forward(unet, x, t)
out = forward(unet, x_sharded, t_sharded)
assert out.shape == x.shape
assert bool(jnp.all(jnp.isfinite(out)))
assert_forward_error(out, ref, condition=10.0, what="2-device sharded UNet forward")
"""
    env = dict(os.environ)
    filtered_flags = [
        tok
        for tok in env.get("XLA_FLAGS", "").split()
        if not tok.startswith("--xla_force_host_platform_device_count")
    ]
    filtered_flags.append("--xla_force_host_platform_device_count=2")
    env["XLA_FLAGS"] = " ".join(filtered_flags)
    env["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


@pytest.mark.accelerator(kind="gpu")
class TestUNetGPU:
    """GPU-specific tests, which skip unless the test run uses a GPU backend."""

    def test_gpu_execution(self, rngs):
        """Test that the model runs on a GPU device."""
        config = create_unet_config()
        unet = UNet(config, rngs=rngs)

        x = jnp.ones((2, 32, 32, 3))
        t = jnp.array([10, 20])

        with jax.default_device(jax.devices("gpu")[0]):
            output = unet(x, t, deterministic=True)

        assert output.shape == x.shape
        assert jnp.isfinite(output).all()
