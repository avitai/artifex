"""Tests for Neural Spline Flow implementation."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    NeuralSplineConfig,
)
from artifex.generative_models.models.flow.neural_spline import (
    NeuralSplineFlow,
    SplineCouplingLayer,
)


@pytest.fixture
def rngs():
    """Create random number generators for tests."""
    return nnx.Rngs(42)


class TestSplineCouplingLayer:
    """Test coupling layer with spline transformation."""

    def test_init(self, rngs):
        """Test coupling layer initialization."""
        mask = jnp.array([1, 0, 1, 0])  # Alternating mask
        layer = SplineCouplingLayer(
            mask=mask,
            hidden_dims=[16, 16],
            num_bins=4,
            rngs=rngs,
        )

        assert jnp.array_equal(layer.mask, mask)
        assert layer.num_bins == 4
        assert layer.masked_dim == 2  # Two 1s in mask
        assert layer.unmasked_dim == 2  # Two 0s in mask

    def test_forward_pass_shape(self, rngs):
        """Test coupling layer forward pass shapes."""
        mask = jnp.array([1, 0, 1, 0])
        layer = SplineCouplingLayer(
            mask=mask,
            hidden_dims=[16, 16],
            num_bins=4,
            rngs=rngs,
        )

        batch_size = 3
        x = jnp.ones((batch_size, 4))

        y, log_det = layer.forward(x, rngs=rngs)

        assert y.shape == (batch_size, 4)
        assert log_det.shape == (batch_size,)

    def test_coupling_preserves_conditioning_dims(self, rngs):
        """Test that coupling layer preserves conditioning dimensions."""
        mask = jnp.array([1, 0, 1, 0])
        layer = SplineCouplingLayer(
            mask=mask,
            hidden_dims=[16, 16],
            num_bins=4,
            rngs=rngs,
        )

        batch_size = 3
        x = jax.random.normal(rngs.params(), (batch_size, 4))

        y, _ = layer.forward(x, rngs=rngs)

        # Conditioning dimensions (mask == 1) should be unchanged
        conditioning_mask = mask == 1
        assert jnp.allclose(x[:, conditioning_mask], y[:, conditioning_mask])


class TestNeuralSplineFlow:
    """Test Neural Spline Flow model."""

    def test_init(self, rngs):
        """Test NSF initialization."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
            base_distribution="normal",
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        assert nsf.input_dim == 4
        assert nsf.num_layers == 2
        assert len(nsf.flow_layers) == 2

    def test_init_requires_rngs(self):
        """Test that NSF initialization requires rngs."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
        )

        with pytest.raises(ValueError, match="rngs must be provided"):
            NeuralSplineFlow(config, rngs=None)

    def test_forward_pass(self, rngs):
        """Test NSF forward pass."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        batch_size = 3
        x = jax.random.normal(rngs.params(), (batch_size, 4))

        z, log_det = nsf.forward(x)

        assert z.shape == (batch_size, 4)
        assert log_det.shape == (batch_size,)
        assert jnp.isfinite(z).all()
        assert jnp.isfinite(log_det).all()

    def test_inverse_pass(self, rngs):
        """Test NSF inverse pass."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        batch_size = 3
        z = jax.random.normal(rngs.params(), (batch_size, 4))

        x, log_det = nsf.inverse(z)

        assert x.shape == (batch_size, 4)
        assert log_det.shape == (batch_size,)
        assert jnp.isfinite(x).all()
        assert jnp.isfinite(log_det).all()

    def test_nsf_log_prob(self, rngs):
        """Test NSF log probability computation."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
            base_distribution="normal",
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        batch_size = 3
        x = jax.random.normal(rngs.params(), (batch_size, 4))

        log_prob = nsf.log_prob(x)

        assert log_prob.shape == (batch_size,)
        assert jnp.isfinite(log_prob).all()

    def test_nsf_sample(self, rngs):
        """Test NSF sampling."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
            base_distribution="normal",
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        n_samples = 5
        samples = nsf.sample(n_samples, rngs=rngs)

        assert samples.shape == (n_samples, 4)
        assert jnp.isfinite(samples).all()

    def test_nsf_generate(self, rngs):
        """Test NSF generate method."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
            base_distribution="normal",
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        n_samples = 5
        samples = nsf.generate(n_samples, rngs=rngs)

        assert samples.shape == (n_samples, 4)
        assert jnp.isfinite(samples).all()

    def test_nsf_loss_fn(self, rngs):
        """NSF loss must follow the canonical flow loss contract."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
            base_distribution="normal",
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        batch_size = 3
        x = jax.random.normal(rngs.params(), (batch_size, 4))
        batch = {"x": x}

        # Get model outputs
        z, log_det = nsf.forward(x)
        model_outputs = {"z": z, "log_det": log_det}

        losses = nsf.loss_fn(batch, model_outputs)

        assert set(losses) == {"total_loss", "nll_loss", "log_prob", "avg_log_prob"}
        assert jnp.isfinite(losses["total_loss"])
        assert jnp.isfinite(losses["nll_loss"])
        assert jnp.isfinite(losses["log_prob"])
        assert jnp.isfinite(losses["avg_log_prob"])
        assert jnp.allclose(losses["total_loss"], losses["nll_loss"])
        assert jnp.allclose(losses["total_loss"], -losses["log_prob"])

    def test_nsf_loss_fn_is_jittable(self, rngs):
        """NSF loss must remain jittable at the NNX model boundary."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
        )
        nsf = NeuralSplineFlow(config, rngs=rngs)

        x = jax.random.normal(rngs.params(), (3, 4))
        batch = {"x": x}

        @nnx.jit
        def total_loss(model, loss_batch):
            return model.loss_fn(loss_batch, {}, rngs=rngs)["total_loss"]

        loss = total_loss(nsf, batch)
        assert jnp.isfinite(loss)

    def test_nsf_different_hidden_dims(self, rngs):
        """Test NSF with different hidden dimensions."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(32, 64, 32),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=6,
            latent_dim=6,
            num_layers=3,
            num_bins=8,
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        batch_size = 2
        x = jax.random.normal(rngs.params(), (batch_size, 6))

        z, log_det = nsf.forward(x)
        x_reconstructed, _ = nsf.inverse(z)

        assert z.shape == (batch_size, 6)
        assert log_det.shape == (batch_size,)
        assert jnp.allclose(x, x_reconstructed, atol=1e-3)

    def test_nsf_gradient_computation(self, rngs):
        """NSF loss must remain differentiable at the NNX model boundary."""
        coupling_network = CouplingNetworkConfig(
            name="nsf_coupling",
            hidden_dims=(16, 16),
            activation="relu",
        )
        config = NeuralSplineConfig(
            name="test_neural_spline",
            coupling_network=coupling_network,
            input_dim=4,
            latent_dim=4,
            num_layers=2,
            num_bins=4,
        )

        nsf = NeuralSplineFlow(config, rngs=rngs)

        batch_size = 3
        x = jax.random.normal(rngs.params(), (batch_size, 4))
        batch = {"x": x}

        def loss_fn(model):
            return model.loss_fn(batch, {}, rngs=rngs)["total_loss"]

        # Compute gradients
        loss, grads = nnx.value_and_grad(loss_fn)(nsf)

        assert jnp.isfinite(loss)
        # Check that gradients exist and are finite
        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert len(grad_leaves) > 0
        assert all(jnp.isfinite(leaf).all() for leaf in grad_leaves)


class TestNeuralSplineFlowIntegration:
    """Integration tests for Neural Spline Flow."""

    def test_nsf_with_different_configurations(self, rngs):
        """Test NSF with various configurations."""
        configs = [
            NeuralSplineConfig(
                name="test_neural_spline_1",
                coupling_network=CouplingNetworkConfig(
                    name="coupling1",
                    hidden_dims=(8,),
                    activation="relu",
                ),
                input_dim=2,
                latent_dim=2,
                num_layers=1,
                num_bins=4,
            ),
            NeuralSplineConfig(
                name="test_neural_spline_2",
                coupling_network=CouplingNetworkConfig(
                    name="coupling2",
                    hidden_dims=(32, 32),
                    activation="relu",
                ),
                input_dim=8,
                latent_dim=8,
                num_layers=4,
                num_bins=8,
            ),
            NeuralSplineConfig(
                name="test_neural_spline_3",
                coupling_network=CouplingNetworkConfig(
                    name="coupling3",
                    hidden_dims=(16, 32, 16),
                    activation="relu",
                ),
                input_dim=3,
                latent_dim=3,
                num_layers=2,
                num_bins=6,
            ),
        ]

        for config in configs:
            nsf = NeuralSplineFlow(config, rngs=rngs)

            batch_size = 2
            input_dim = config.input_dim
            x = jax.random.normal(rngs.params(), (batch_size, input_dim))

            # Test forward pass
            z, log_det_fwd = nsf.forward(x, rngs=rngs)
            assert z.shape == x.shape
            assert log_det_fwd.shape == (batch_size,)

            # Test inverse pass
            x_reconstructed, log_det_inv = nsf.inverse(z, rngs=rngs)
            assert x_reconstructed.shape == x.shape
            assert log_det_inv.shape == (batch_size,)

            # Test invertibility
            assert jnp.allclose(x, x_reconstructed, atol=1e-3)
            assert jnp.allclose(log_det_fwd, -log_det_inv, atol=1e-3)


def _small_flow() -> NeuralSplineFlow:
    config = NeuralSplineConfig(
        name="spline",
        coupling_network=CouplingNetworkConfig(
            name="coupling", hidden_dims=(8, 8), activation="relu"
        ),
        input_dim=4,
        latent_dim=4,
        num_layers=2,
        num_bins=4,
    )
    return NeuralSplineFlow(config, rngs=nnx.Rngs(0))


def test_sample_draws_from_the_sample_stream() -> None:
    """Sampling advances the ``sample`` stream and leaves ``params`` alone."""
    flow = _small_flow()
    rngs = nnx.Rngs(params=1, sample=2)
    flow.sample(3, rngs=rngs)
    assert int(rngs.sample.count[...]) == 1
    assert int(rngs.params.count[...]) == 0


def test_flow_splits_in_tree_mode() -> None:
    """No two submodules hold the same ``Rngs``, so the flow is a tree."""
    graphdef, state = nnx.split(_small_flow(), graph=False)
    assert jax.tree.leaves(state)
    assert graphdef is not None
