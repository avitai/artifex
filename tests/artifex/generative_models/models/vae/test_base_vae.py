"""Unit tests for base VAE implementation."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration.network_configs import (
    DecoderConfig,
    EncoderConfig,
)
from artifex.generative_models.core.configuration.vae_config import VAEConfig
from artifex.generative_models.models.vae.base import VAE
from artifex.generative_models.models.vae.decoders import create_decoder
from artifex.generative_models.models.vae.encoders import create_encoder


@pytest.fixture
def rng_key():
    """Fixture for random number generator."""
    return jax.random.key(42)


@pytest.fixture
def rngs(rng_key):
    """Fixture for nnx random number generators."""
    params_key, dropout_key, sample_key = jax.random.split(rng_key, 3)
    return nnx.Rngs(params=params_key, dropout=dropout_key, sample=sample_key)


@pytest.fixture
def vae_config():
    """Fixture for VAEConfig."""
    input_dim = 100
    latent_dim = 10

    encoder_config = EncoderConfig(
        name="test_encoder",
        hidden_dims=(64, 32),
        activation="relu",
        input_shape=(input_dim,),
        latent_dim=latent_dim,
    )

    decoder_config = DecoderConfig(
        name="test_decoder",
        hidden_dims=(32, 64),
        activation="relu",
        output_shape=(input_dim,),
        latent_dim=latent_dim,
    )

    return VAEConfig(
        name="test_vae",
        encoder=encoder_config,
        decoder=decoder_config,
        kl_weight=1.0,
    )


@pytest.fixture
def vae_components(rngs, vae_config):
    """Fixture for VAE and test data."""
    input_dim = 100
    latent_dim = 10
    batch_size = 2

    # Create sample input
    x = jnp.ones((batch_size, input_dim))

    return {
        "config": vae_config,
        "x": x,
        "latent_dim": latent_dim,
        "input_dim": input_dim,
        "batch_size": batch_size,
    }


class TestVAE:
    """Test suite for the base VAE class."""

    def test_create_encoder_rejects_placeholder_resnet_surface(self, rngs):
        """The retained VAE helper surface should reject the dead resnet path explicitly."""
        config = EncoderConfig(
            name="test_encoder",
            hidden_dims=(64, 32),
            activation="relu",
            input_shape=(100,),
            latent_dim=10,
        )

        with pytest.raises(ValueError, match="resnet"):
            create_encoder(config, encoder_type="resnet", rngs=rngs)

    def test_create_decoder_rejects_placeholder_resnet_surface(self, rngs):
        """The retained VAE helper surface should reject the dead resnet path explicitly."""
        config = DecoderConfig(
            name="test_decoder",
            hidden_dims=(32, 64),
            activation="relu",
            output_shape=(100,),
            latent_dim=10,
        )

        with pytest.raises(ValueError, match="resnet"):
            create_decoder(config, decoder_type="resnet", rngs=rngs)

    def test_initialization(self, rngs, vae_components):
        """Test VAE initialization."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Check attributes are correctly set
        assert vae.latent_dim == latent_dim
        assert vae.encoder is not None
        assert vae.decoder is not None

    def test_vae_eval_mode_is_deterministic_and_stores_no_rngs(self, vae_config):
        """VAE stores no self.rngs and produces bitwise-identical outputs in .eval()."""
        model = VAE(vae_config, rngs=nnx.Rngs(0))
        assert not hasattr(model, "rngs")
        model.eval()
        x = jnp.ones((4, 100), dtype=jnp.float32)
        out1 = model(x)
        out2 = model(x)
        assert bool(jnp.array_equal(out1["reconstructed"], out2["reconstructed"]))
        assert bool(jnp.array_equal(out1["z"], out1["mean"]))

    def test_encode(self, rngs, vae_components):
        """Test VAE encode method."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Test encode method
        mean, log_var = vae.encode(x)

        # Check shapes
        assert mean.shape == (x.shape[0], latent_dim)
        assert log_var.shape == (x.shape[0], latent_dim)

    def test_decode(self, rngs, vae_components):
        """Test VAE decode method."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Create latent vectors
        z = jnp.ones((x.shape[0], latent_dim))

        # Test decode method
        reconstructed = vae.decode(z)

        # Check shape
        assert reconstructed.shape == x.shape

    def test_reparameterize(self, rngs, vae_components):
        """Test VAE reparameterize method."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Create mean and log_var
        mean = jnp.zeros((x.shape[0], latent_dim))
        log_var = jnp.zeros((x.shape[0], latent_dim))

        # Test reparameterize method
        z = vae.reparameterize(mean, log_var, rngs=rngs)

        # Check shape
        assert z.shape == (x.shape[0], latent_dim)

    def test_numerical_stability(self, rngs, vae_components):
        """Test VAE handles extreme values without numerical issues."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Test with very large log_var values
        mean = jnp.zeros((2, latent_dim))
        large_log_var = jnp.ones((2, latent_dim)) * 100.0

        # This should not produce NaN or Inf due to clipping
        z = vae.reparameterize(mean, large_log_var, rngs=rngs)
        assert not jnp.any(jnp.isnan(z))
        assert not jnp.any(jnp.isinf(z))

        # Test with very small log_var values
        small_log_var = jnp.ones((2, latent_dim)) * -100.0
        z = vae.reparameterize(mean, small_log_var, rngs=rngs)
        assert not jnp.any(jnp.isnan(z))
        assert not jnp.any(jnp.isinf(z))

    def test_forward_pass(self, rngs, vae_components):
        """Test VAE forward pass."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        outputs = vae(x, rngs=rngs)

        # Check outputs
        assert "reconstructed" in outputs
        assert "mean" in outputs
        assert "log_var" in outputs
        assert "z" in outputs

        # Check shapes
        assert outputs["reconstructed"].shape == x.shape
        assert outputs["mean"].shape == (x.shape[0], latent_dim)
        assert outputs["log_var"].shape == (x.shape[0], latent_dim)
        assert outputs["z"].shape == (x.shape[0], latent_dim)

    def test_loss_function(self, rngs, vae_components):
        """Test VAE loss function."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Forward pass to get outputs
        outputs = vae(x, rngs=rngs)

        # Test loss function
        losses = vae.loss_fn(x, outputs)

        # Check loss components
        assert "reconstruction_loss" in losses
        assert "kl_loss" in losses
        assert "total_loss" in losses
        assert "loss" not in losses

        # Check values are reasonable
        assert not jnp.isnan(losses["reconstruction_loss"])
        assert not jnp.isnan(losses["kl_loss"])
        assert not jnp.isnan(losses["total_loss"])

        # Test with custom beta
        beta = 0.5
        custom_losses = vae.loss_fn(x, outputs, beta=beta)

        # Check beta affects the total loss
        expected_loss = custom_losses["reconstruction_loss"] + beta * custom_losses["kl_loss"]
        assert jnp.isclose(custom_losses["total_loss"], expected_loss)

    def test_custom_reconstruction_loss(self, rngs, vae_components):
        """Test VAE with custom reconstruction loss function."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Run forward pass
        outputs = vae(x, rngs=rngs)

        # Define custom loss function (JAX/Optax convention: predictions, targets)
        def custom_loss_fn(predictions, targets):
            return jnp.mean(jnp.abs(predictions - targets))

        # Calculate losses with custom function
        losses = vae.loss_fn(x, outputs, reconstruction_loss_fn=custom_loss_fn)

        # Verify loss is reasonable
        assert not jnp.isnan(losses["total_loss"])
        assert losses["reconstruction_loss"] >= 0.0

        # Verify using a different loss function changes the reconstruction loss value
        default_losses = vae.loss_fn(x, outputs)
        # The values should be different unless data is exactly 0 or 1
        if not jnp.all((x == 0) | (x == 1)):
            assert not jnp.isclose(
                losses["reconstruction_loss"], default_losses["reconstruction_loss"]
            )

    def test_sample(self, rngs, vae_components):
        """Test VAE sample method."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Test sample method
        n_samples = 5
        samples = vae.sample(n_samples, rngs=rngs)

        # Check shape
        assert samples.shape == (n_samples, x.shape[1])

        # Test with temperature parameter
        hot_samples = vae.sample(n_samples, temperature=2.0, rngs=rngs)
        cold_samples = vae.sample(n_samples, temperature=0.1, rngs=rngs)

        # Higher temperature should generally result in more varied samples
        assert jnp.std(hot_samples) > jnp.std(cold_samples)

    def test_reconstruct(self, rngs, vae_components):
        """Test VAE reconstruct method."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Test regular reconstruct
        reconstructed = vae.reconstruct(x, rngs=rngs)
        assert reconstructed.shape == x.shape

        # Test deterministic reconstruct
        deterministic = vae.reconstruct(x, deterministic=True)
        assert deterministic.shape == x.shape

        # Multiple deterministic reconstructions should be identical
        det1 = vae.reconstruct(x, deterministic=True)
        det2 = vae.reconstruct(x, deterministic=True)
        assert jnp.allclose(det1, det2)

        # Non-deterministic reconstructions should generally be different
        nondet1 = vae.reconstruct(x, deterministic=False, rngs=rngs)
        nondet2 = vae.reconstruct(x, deterministic=False, rngs=rngs)
        assert not jnp.allclose(nondet1, nondet2)

    def test_generate(self, rngs, vae_components):
        """Test VAE generate method from GenerativeModel base class."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Create sample RNG
        params_key = rngs["params"]()
        sample_rngs = nnx.Rngs(sample=params_key)

        n_samples = 3
        samples = vae.generate(n_samples, rngs=sample_rngs)

        # Check shape
        assert samples.shape == (n_samples, x.shape[1])

        # Test with temperature
        samples_hot = vae.generate(n_samples, temperature=2.0, rngs=sample_rngs)
        assert samples_hot.shape == (n_samples, x.shape[1])

    def test_interpolate(self, rngs, vae_components):
        """Test VAE interpolate method."""
        config = vae_components["config"]
        input_dim = vae_components["input_dim"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Create two test inputs
        x1 = jnp.ones(input_dim)
        x2 = jnp.zeros(input_dim)

        # Test interpolate method
        steps = 5
        interp = vae.interpolate(x1, x2, steps=steps)

        # Check shape
        assert interp.shape == (steps, input_dim)

        # Check first and last steps are close to reconstructions of original inputs
        recon1 = vae.reconstruct(x1[None, ...], deterministic=True)
        recon2 = vae.reconstruct(x2[None, ...], deterministic=True)

        assert jnp.allclose(interp[0], recon1[0], atol=1e-4)
        assert jnp.allclose(interp[-1], recon2[0], atol=1e-4)

    def test_latent_traversal(self, rngs, vae_components):
        """Test VAE latent traversal method."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        input_dim = vae_components["input_dim"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Create test input
        x = jnp.ones(input_dim)

        # Test traversal method
        steps = 7
        dim = 2
        traversal = vae.latent_traversal(x, dim, range_vals=(-2.0, 2.0), steps=steps)

        # Check shape
        assert traversal.shape == (steps, input_dim)

        # Test invalid dimension
        with pytest.raises(ValueError, match="Dimension .* out of range"):
            vae.latent_traversal(x, latent_dim + 5, steps=steps)

    @pytest.mark.parametrize("batch_size", [1, 2, 8])
    @pytest.mark.parametrize("input_dim", [50, 100, 200])
    @pytest.mark.parametrize("latent_dim", [5, 10, 20])
    def test_vae_shapes(self, rngs, batch_size, input_dim, latent_dim):
        """Test VAE handles different shapes correctly."""
        encoder_config = EncoderConfig(
            name="test_encoder",
            hidden_dims=(64, 32),
            activation="relu",
            input_shape=(input_dim,),
            latent_dim=latent_dim,
        )
        decoder_config = DecoderConfig(
            name="test_decoder",
            hidden_dims=(32, 64),
            activation="relu",
            output_shape=(input_dim,),
            latent_dim=latent_dim,
        )
        config = VAEConfig(
            name="test_vae",
            encoder=encoder_config,
            decoder=decoder_config,
        )

        # Create sample input
        x = jnp.ones((batch_size, input_dim))

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Forward pass
        outputs = vae(x, rngs=rngs)

        # Check shapes
        assert outputs["reconstructed"].shape == (batch_size, input_dim)
        assert outputs["mean"].shape == (batch_size, latent_dim)
        assert outputs["log_var"].shape == (batch_size, latent_dim)
        assert outputs["z"].shape == (batch_size, latent_dim)


class TestCNNVAE:
    """Test suite for CNN-based VAE architecture."""

    @pytest.fixture
    def cnn_vae_config_2layer(self):
        """Fixture for 2-layer CNN VAE config (standard for 28x28)."""
        return VAEConfig(
            name="cnn_vae_2layer",
            encoder=EncoderConfig(
                name="cnn_encoder",
                input_shape=(28, 28, 1),
                latent_dim=16,
                hidden_dims=(32, 64),
                activation="relu",
                use_batch_norm=False,
            ),
            decoder=DecoderConfig(
                name="cnn_decoder",
                latent_dim=16,
                output_shape=(28, 28, 1),
                hidden_dims=(32, 64),
                activation="relu",
                batch_norm=False,
            ),
            encoder_type="cnn",
            kl_weight=1.0,
        )

    @pytest.fixture
    def cnn_vae_config_3layer(self):
        """Fixture for 3-layer CNN VAE config (tests dimension handling)."""
        return VAEConfig(
            name="cnn_vae_3layer",
            encoder=EncoderConfig(
                name="cnn_encoder",
                input_shape=(28, 28, 1),
                latent_dim=20,
                hidden_dims=(32, 64, 128),
                activation="relu",
                use_batch_norm=False,
            ),
            decoder=DecoderConfig(
                name="cnn_decoder",
                latent_dim=20,
                output_shape=(28, 28, 1),
                hidden_dims=(32, 64, 128),
                activation="relu",
                batch_norm=False,
            ),
            encoder_type="cnn",
            kl_weight=1.0,
        )

    def test_cnn_vae_2layer_forward(self, rngs, cnn_vae_config_2layer):
        """Test 2-layer CNN VAE forward pass with 28x28 input."""
        vae = VAE(config=cnn_vae_config_2layer, rngs=rngs)
        x = jnp.ones((2, 28, 28, 1))

        outputs = vae(x, rngs=rngs)

        assert outputs["reconstructed"].shape == (2, 28, 28, 1)
        assert outputs["mean"].shape == (2, 16)
        assert outputs["log_var"].shape == (2, 16)
        assert jnp.isfinite(outputs["reconstructed"]).all()

    def test_cnn_vae_3layer_forward(self, rngs, cnn_vae_config_3layer):
        """Test 3-layer CNN VAE forward pass with 28x28 input.

        This tests the dimension handling fix for non-power-of-2 sizes.
        With 3 stride-2 layers: 28->14->7->4 (encoder), 4->8->16->32 (decoder)
        The decoder must resize output to match target 28x28.
        """
        vae = VAE(config=cnn_vae_config_3layer, rngs=rngs)
        x = jnp.ones((2, 28, 28, 1))

        outputs = vae(x, rngs=rngs)

        # Output should match input shape exactly
        assert outputs["reconstructed"].shape == (2, 28, 28, 1)
        assert outputs["mean"].shape == (2, 20)
        assert outputs["log_var"].shape == (2, 20)
        assert jnp.isfinite(outputs["reconstructed"]).all()

    def test_cnn_vae_3layer_jit(self, rngs, cnn_vae_config_3layer):
        """Test 3-layer CNN VAE is JIT compatible."""
        vae = VAE(config=cnn_vae_config_3layer, rngs=rngs)
        x = jnp.ones((2, 28, 28, 1))

        @nnx.jit
        def forward(model, x, sample_rngs):
            return model(x, rngs=sample_rngs)

        outputs = forward(vae, x, nnx.Rngs(sample=42))

        assert outputs["reconstructed"].shape == (2, 28, 28, 1)
        assert jnp.isfinite(outputs["reconstructed"]).all()

    @pytest.mark.parametrize(
        "input_shape,hidden_dims",
        [
            ((28, 28, 1), (32, 64)),  # MNIST with 2 layers
            ((28, 28, 1), (32, 64, 128)),  # MNIST with 3 layers
            ((32, 32, 1), (32, 64)),  # Power-of-2 with 2 layers
            ((32, 32, 3), (32, 64, 128)),  # RGB with 3 layers
        ],
    )
    def test_cnn_vae_various_sizes(self, rngs, input_shape, hidden_dims):
        """Test CNN VAE with various input sizes and depths."""
        config = VAEConfig(
            name="cnn_vae_test",
            encoder=EncoderConfig(
                name="encoder",
                input_shape=input_shape,
                latent_dim=16,
                hidden_dims=hidden_dims,
                activation="relu",
            ),
            decoder=DecoderConfig(
                name="decoder",
                latent_dim=16,
                output_shape=input_shape,
                hidden_dims=hidden_dims,
                activation="relu",
            ),
            encoder_type="cnn",
        )

        vae = VAE(config=config, rngs=rngs)
        x = jnp.ones((2, *input_shape))

        outputs = vae(x, rngs=rngs)

        assert outputs["reconstructed"].shape == x.shape
        assert jnp.isfinite(outputs["reconstructed"]).all()

    def test_cnn_vae_sample(self, rngs, cnn_vae_config_3layer):
        """Test sampling from 3-layer CNN VAE."""
        vae = VAE(config=cnn_vae_config_3layer, rngs=rngs)

        samples = vae.sample(n_samples=4, rngs=rngs)

        assert samples.shape == (4, 28, 28, 1)
        assert jnp.isfinite(samples).all()

    def test_cnn_vae_reconstruct(self, rngs, cnn_vae_config_3layer):
        """Test reconstruction with 3-layer CNN VAE."""
        vae = VAE(config=cnn_vae_config_3layer, rngs=rngs)
        x = jnp.ones((2, 28, 28, 1))

        reconstructed = vae.reconstruct(x, deterministic=True)

        assert reconstructed.shape == x.shape
        assert jnp.isfinite(reconstructed).all()


class TestVAEJITCompatibility:
    """Complete JIT compatibility tests for VAE."""

    def test_vae_jit_forward_pass(self, rngs, vae_components):
        """Test that VAE forward pass can be JIT compiled."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit
        def forward(model, x, sample_rngs):
            return model(x, rngs=sample_rngs)

        sample_rngs = nnx.Rngs(sample=42)
        # First call (should trigger compilation)
        output1 = forward(vae, x, sample_rngs)

        # Second call (should use cached compilation)
        forward(vae, x, sample_rngs)

        # Both outputs should have correct structure
        assert "reconstructed" in output1
        assert "mean" in output1
        assert "log_var" in output1
        assert "z" in output1

        # Check shapes
        assert output1["reconstructed"].shape == x.shape
        assert output1["mean"].shape == (x.shape[0], latent_dim)

    def test_vae_jit_encode(self, rngs, vae_components):
        """Test that VAE encode method can be JIT compiled."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit
        def encode_fn(model, x):
            return model.encode(x)

        mean, log_var = encode_fn(vae, x)

        # Check shapes
        assert mean.shape == (x.shape[0], latent_dim)
        assert log_var.shape == (x.shape[0], latent_dim)
        assert jnp.isfinite(mean).all()
        assert jnp.isfinite(log_var).all()

    def test_vae_jit_decode(self, rngs, vae_components):
        """Test that VAE decode method can be JIT compiled."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        z = jnp.ones((x.shape[0], latent_dim))

        @nnx.jit
        def decode_fn(model, z):
            return model.decode(z)

        reconstructed = decode_fn(vae, z)

        # Check shape
        assert reconstructed.shape == x.shape
        assert jnp.isfinite(reconstructed).all()

    def test_vae_jit_reparameterize(self, rngs, vae_components):
        """Test that VAE reparameterize method can be JIT compiled."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        mean = jnp.zeros((x.shape[0], latent_dim))
        log_var = jnp.zeros((x.shape[0], latent_dim))

        @nnx.jit
        def reparameterize_fn(model, mean, log_var, sample_rngs):
            return model.reparameterize(mean, log_var, rngs=sample_rngs)

        z = reparameterize_fn(vae, mean, log_var, nnx.Rngs(sample=42))

        # Check shape
        assert z.shape == (x.shape[0], latent_dim)
        assert jnp.isfinite(z).all()

    def test_vae_jit_sample(self, rngs, vae_components):
        """Test that VAE sample method can be JIT compiled."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit(static_argnums=(1,))
        def sample_fn(model, n_samples, sample_rngs):
            return model.sample(n_samples, rngs=sample_rngs)

        n_samples = 5
        samples = sample_fn(vae, n_samples, nnx.Rngs(sample=42))

        # Check shape
        assert samples.shape == (n_samples, x.shape[1])
        assert jnp.isfinite(samples).all()

    def test_vae_jit_with_different_batch_sizes(self, rngs, vae_components):
        """Test VAE JIT compilation with different batch sizes."""
        config = vae_components["config"]
        latent_dim = vae_components["latent_dim"]
        input_dim = vae_components["input_dim"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit
        def forward(model, x, sample_rngs):
            return model(x, rngs=sample_rngs)

        sample_rngs = nnx.Rngs(sample=42)
        # Test with different batch sizes (each triggers recompilation)
        for batch_size in [1, 2, 4, 8]:
            x = jnp.ones((batch_size, input_dim))
            output = forward(vae, x, sample_rngs)

            assert output["reconstructed"].shape == (batch_size, input_dim)
            assert output["mean"].shape == (batch_size, latent_dim)
            assert not jnp.isnan(output["reconstructed"]).any()

    def test_vae_jit_gradient_computation(self, rngs, vae_components):
        """Test that VAE gradient computation can be JIT compiled."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit
        def loss_fn(model, x, sample_rngs):
            outputs = model(x, rngs=sample_rngs)
            losses = model.loss_fn(x, outputs)
            return losses["total_loss"]

        # Compute gradients using nnx.grad
        grad_fn = nnx.grad(loss_fn)
        grads = grad_fn(vae, x, nnx.Rngs(sample=42))

        # Check that gradients were computed
        assert grads is not None

    def test_vae_jit_loss_function(self, rngs, vae_components):
        """Test that VAE loss function can be JIT compiled."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        # Get outputs first
        outputs = vae(x, rngs=rngs)

        @jax.jit
        def compute_loss(model, x, outputs):
            return model.loss_fn(x, outputs)

        losses = compute_loss(vae, x, outputs)

        # Check loss components
        assert "reconstruction_loss" in losses
        assert "kl_loss" in losses
        assert "total_loss" in losses
        assert "loss" not in losses
        assert jnp.isfinite(losses["total_loss"])

    def test_vae_jit_reconstruct(self, rngs, vae_components):
        """Test that VAE reconstruct method can be JIT compiled."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit
        def reconstruct_fn(model, x, sample_rngs):
            return model.reconstruct(x, rngs=sample_rngs)

        reconstructed = reconstruct_fn(vae, x, nnx.Rngs(sample=42))

        # Check shape
        assert reconstructed.shape == x.shape
        assert jnp.isfinite(reconstructed).all()

    def test_vae_jit_interpolate(self, rngs, vae_components):
        """Test that VAE interpolate method can be JIT compiled."""
        config = vae_components["config"]
        input_dim = vae_components["input_dim"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        x1 = jnp.ones(input_dim)
        x2 = jnp.zeros(input_dim)
        steps = 5

        # Mark steps as static for JIT compatibility (as documented in VAE.interpolate)
        @nnx.jit(static_argnums=(3,))
        def interpolate_fn(model, x1, x2, steps):
            return model.interpolate(x1, x2, steps=steps)

        interp = interpolate_fn(vae, x1, x2, steps)

        # Check shape
        assert interp.shape == (steps, input_dim)
        assert jnp.isfinite(interp).all()

    def test_vae_jit_end_to_end(self, rngs, vae_components):
        """Test end-to-end VAE pipeline with JIT compilation."""
        config = vae_components["config"]
        x = vae_components["x"]

        # Initialize VAE
        vae = VAE(config=config, rngs=rngs)

        @nnx.jit
        def train_step(model, x, sample_rngs):
            # Forward pass
            outputs = model(x, rngs=sample_rngs)
            # Compute loss
            losses = model.loss_fn(x, outputs)
            return losses["total_loss"], outputs

        # Run training step
        loss, outputs = train_step(vae, x, nnx.Rngs(sample=42))

        # Check outputs
        assert jnp.isfinite(loss)
        assert outputs["reconstructed"].shape == x.shape
        assert jnp.isfinite(outputs["reconstructed"]).all()

    def test_vae_transforms_and_seeded_training_trajectory(self, vae_components):
        """VAE composes under jit/vmap/grad/eval_shape/view and reproduces seeded loss."""
        config = vae_components["config"]
        x = vae_components["x"]

        abstract_model = nnx.eval_shape(lambda: VAE(config=config, rngs=nnx.Rngs(0)))
        assert not hasattr(abstract_model, "rngs")

        model = VAE(config=config, rngs=nnx.Rngs(0))
        eval_view = nnx.view(
            model, deterministic=True, use_running_average=True, raise_if_not_found=False
        )
        assert eval_view.deterministic is True
        model.eval()
        assert bool(
            jnp.array_equal(
                eval_view(x, rngs=nnx.Rngs(sample=99))["reconstructed"],
                model(x)["reconstructed"],
            )
        )

        @nnx.vmap(in_axes=(None, 0))
        def vmapped_eval(m, batch_slice):
            return m(batch_slice[None, ...])["reconstructed"][0]

        vmap_out = vmapped_eval(model, x)
        assert vmap_out.shape == x.shape
        assert jnp.all(jnp.isfinite(vmap_out))

        def run_trajectory(seed: int) -> list[jax.Array]:
            m = VAE(config=config, rngs=nnx.Rngs(0))
            m.train()
            step_rngs = nnx.Rngs(sample=seed)

            @nnx.jit
            def step(mod: VAE, inp: jax.Array, r: nnx.Rngs) -> jax.Array:
                def loss_fn(inner: VAE, call_rngs: nnx.Rngs) -> jax.Array:
                    out = inner(inp, rngs=call_rngs)
                    return inner.loss_fn(inp, out)["total_loss"]

                loss_val, grads = nnx.value_and_grad(loss_fn)(mod, r)
                params = nnx.state(mod, nnx.Param)
                nnx.update(mod, jax.tree.map(lambda p, g: p - 1e-3 * g, params, grads))
                return loss_val

            return [step(m, x, step_rngs) for _ in range(3)]

        traj_a = run_trajectory(seed=140)
        traj_b = run_trajectory(seed=140)
        for la, lb in zip(traj_a, traj_b, strict=True):
            assert bool(jnp.array_equal(la, lb))

    def test_vae_train_mode_requires_call_time_rngs_and_rejects_unknown_generate_kwargs(
        self, vae_components
    ):
        """Training forward, reconstruct, and drawing methods require nnx.Rngs and strict kwargs."""
        config = vae_components["config"]
        x = vae_components["x"]
        vae = VAE(config=config, rngs=nnx.Rngs(0))
        vae.train()

        with pytest.raises(TypeError):
            vae(x)
        with pytest.raises(TypeError):
            vae(x, rngs=jax.random.key(0))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            vae(x, rngs=nnx.Rngs(sample=0).sample)  # type: ignore[arg-type]

        out_a = vae(x, rngs=nnx.Rngs(sample=1))
        out_b = vae(x, rngs=nnx.Rngs(sample=2))
        assert not bool(jnp.array_equal(out_a["z"], out_b["z"]))

        with pytest.raises(TypeError):
            vae.reconstruct(x)
        det_recon = vae.reconstruct(x, deterministic=True)
        assert det_recon.shape == x.shape

        mean, log_var = vae.encode(x)
        for bad_rngs in (None, jax.random.key(0), nnx.Rngs(sample=0).sample):
            with pytest.raises(TypeError):
                vae.reparameterize(mean, log_var, rngs=bad_rngs)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                vae.sample(2, rngs=bad_rngs)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                vae.generate(2, rngs=bad_rngs)  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            vae.sample(2)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            vae.generate(2)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            vae.generate(num_samples=16, rngs=nnx.Rngs(sample=1))  # type: ignore[call-arg]

        assert vae.rng_collection == "sample"
