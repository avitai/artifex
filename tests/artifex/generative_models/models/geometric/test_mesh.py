"""Tests for the MeshModel."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration.geometric_config import (
    MeshConfig,
    MeshNetworkConfig,
)
from artifex.generative_models.models.geometric import MeshModel


@pytest.fixture
def mesh_config():
    """Create a configuration for testing MeshModel."""
    network = MeshNetworkConfig(
        name="test_mesh_network",
        hidden_dims=(128, 64),
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        edge_features_dim=32,
        activation="gelu",
    )
    return MeshConfig(
        name="test_mesh",
        network=network,
        subdivision_level=2,
        vertex_dim=3,
    )


@pytest.fixture
def mesh_model(mesh_config):
    """Create a MeshModel instance for testing."""
    rngs = nnx.Rngs(params=jax.random.key(0), dropout=jax.random.key(1))
    return MeshModel(mesh_config, rngs=rngs)


class TestMeshModel:
    """Tests for the MeshModel class."""

    def test_init(self, mesh_model, mesh_config):
        """Test that a MeshModel can be initialized."""
        assert isinstance(mesh_model, MeshModel)
        assert mesh_model.embed_dim == mesh_config.network.embed_dim
        assert mesh_model.num_vertices == mesh_config.num_vertices

    def test_call(self, mesh_model):
        """Test the forward pass of a MeshModel."""
        batch_size = 2
        input_dim = 3  # 3D vertex coordinates

        # Create input mesh vertices
        vertices = jnp.ones((batch_size, mesh_model.num_vertices, input_dim))

        # Create a simple mesh representation
        mesh_input = vertices

        # Run forward pass
        outputs = mesh_model(mesh_input)

        # Check output shape matches input shape for vertex coordinates
        assert "vertices" in outputs
        assert outputs["vertices"].shape == vertices.shape
        assert "latent" in outputs
        assert "faces" in outputs

    def test_generation_shapes(self, mesh_model):
        """Test shapes of generation outputs."""
        batch_size = 3

        # Call model's generation method
        generated = mesh_model.sample(n_samples=batch_size, rngs=nnx.Rngs(sample=jax.random.key(2)))

        # Check output shape
        assert generated.shape == (batch_size, mesh_model.num_vertices, 3)

    def test_with_deterministic(self, mesh_model):
        """Test model in eval mode."""
        batch_size = 2
        input_dim = 3

        # Create input mesh
        vertices = jnp.ones((batch_size, mesh_model.num_vertices, input_dim))

        # Run in eval mode (for inference)
        mesh_model.eval()
        outputs1 = mesh_model(vertices)
        outputs2 = mesh_model(vertices)

        # Check output shape matches input shape
        assert outputs1["vertices"].shape == vertices.shape

        # Deterministic runs should be identical
        assert jnp.allclose(outputs1["vertices"], outputs2["vertices"])

    def test_with_custom_template(self):
        """Test model with a custom icosphere subdivision level."""
        level = 1
        expected_vertices = 10 * (4**level) + 2

        custom_network = MeshNetworkConfig(
            name="custom_mesh_network",
            hidden_dims=(128, 64),
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            edge_features_dim=32,
            activation="gelu",
        )
        custom_config = MeshConfig(
            name="test_mesh_custom",
            network=custom_network,
            subdivision_level=level,
            vertex_dim=3,
        )

        rngs = nnx.Rngs(params=jax.random.key(3))
        custom_model = MeshModel(custom_config, rngs=rngs)

        assert custom_model.subdivision_level == level
        assert custom_model.num_vertices == expected_vertices

        batch_size = 2
        generated = custom_model.sample(
            n_samples=batch_size, rngs=nnx.Rngs(sample=jax.random.key(4))
        )
        assert generated.shape == (batch_size, expected_vertices, 3)

    def test_face_topology_tracks_subdivision_level(self):
        """Icosphere topology derives vertex and face counts from subdivision_level."""
        network = MeshNetworkConfig(
            name="mesh_network",
            hidden_dims=(128, 64),
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            edge_features_dim=32,
            activation="gelu",
        )
        coarse = MeshModel(
            MeshConfig(name="coarse_mesh", network=network, subdivision_level=1, vertex_dim=3),
            rngs=nnx.Rngs(params=jax.random.key(5)),
        )
        fine = MeshModel(
            MeshConfig(name="fine_mesh", network=network, subdivision_level=2, vertex_dim=3),
            rngs=nnx.Rngs(params=jax.random.key(6)),
        )

        assert coarse.num_vertices == 42
        assert coarse.faces.shape == (80, 3)
        assert fine.num_vertices == 162
        assert fine.faces.shape == (320, 3)

    def test_invalid_subdivision_level_and_integer_types_are_rejected(self):
        """MeshConfig rejects negative subdivision_level and bool/non-int integer fields."""
        network = MeshNetworkConfig(
            name="mesh_network",
            hidden_dims=(128, 64),
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            edge_features_dim=32,
            activation="gelu",
        )

        with pytest.raises(ValueError, match="subdivision_level"):
            MeshConfig(
                name="invalid_mesh",
                network=network,
                subdivision_level=-1,
                vertex_dim=3,
            )
        with pytest.raises(TypeError, match="subdivision_level"):
            MeshConfig(
                name="invalid_mesh",
                network=network,
                subdivision_level=True,
                vertex_dim=3,
            )
        with pytest.raises(TypeError, match="subdivision_level"):
            MeshConfig(
                name="invalid_mesh",
                network=network,
                subdivision_level=1.5,  # type: ignore[arg-type]
                vertex_dim=3,
            )
        with pytest.raises(TypeError, match="vertex_dim"):
            MeshConfig(
                name="invalid_mesh",
                network=network,
                subdivision_level=1,
                vertex_dim=True,
            )

    @pytest.mark.parametrize("level", [0, 1, 2, 3])
    def test_icosphere_template_is_unit_closed_manifold(self, level: int) -> None:
        """Template has unit vertices, no duplicates, full coverage, positive area, closed edges."""
        network = MeshNetworkConfig(
            name="mesh_network",
            hidden_dims=(32,),
            embed_dim=16,
            num_heads=4,
            num_layers=1,
            edge_features_dim=8,
            activation="gelu",
        )
        config = MeshConfig(name=f"ico_{level}", network=network, subdivision_level=level)
        model = MeshModel(config, rngs=nnx.Rngs(params=jax.random.key(level)))

        expected_v = 10 * (4**level) + 2
        expected_f = 20 * (4**level)
        expected_e = 30 * (4**level)
        verts = np.asarray(model.template_vertices, dtype=np.float64)
        faces = np.asarray(model.faces, dtype=np.int64)

        assert verts.shape == (expected_v, 3)
        assert faces.shape == (expected_f, 3)

        # 1. Every vertex has unit norm (condition number of ||v||_2 is 1).
        norms = jnp.linalg.norm(model.template_vertices, axis=-1)
        assert_forward_error(
            norms, np.ones(expected_v, dtype=np.float64), condition=1.0, what="icosphere norms"
        )

        # 2. No two vertices coincide.
        dists = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        assert float(np.min(dists)) > 0.0

        # 3. Every vertex appears in faces.
        assert np.array_equal(np.unique(faces), np.arange(expected_v))

        # 4. Every face has strictly positive area and outward orientation.
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=-1)
        assert float(np.min(areas)) > 0.0
        centroids = (v0 + v1 + v2) / 3.0
        assert bool(np.all(np.sum(cross * centroids, axis=-1) > 0.0))

        # 5. Closed manifold: each undirected edge is shared by exactly two faces, V - E + F = 2.
        edge_counts: Counter[tuple[int, int]] = Counter()
        for a, b, c in faces:
            for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                edge_counts[(u, w) if u < w else (w, u)] += 1
        assert len(edge_counts) == expected_e
        assert all(count == 2 for count in edge_counts.values())
        assert expected_v - expected_e + expected_f == 2

    def test_icosphere_mesh_model_nnx_transforms(self) -> None:
        """MeshModel composes with nnx.eval_shape, nnx.jit, jax.vmap, and nnx.grad."""
        network = MeshNetworkConfig(
            name="mesh_network",
            hidden_dims=(32,),
            embed_dim=16,
            num_heads=4,
            num_layers=1,
            edge_features_dim=8,
            activation="gelu",
        )
        config = MeshConfig(name="ico_transforms", network=network, subdivision_level=1)

        abstract_model = nnx.eval_shape(lambda: MeshModel(config, rngs=nnx.Rngs(params=0)))
        assert abstract_model.template_vertices.shape == (42, 3)
        assert abstract_model.faces.shape == (80, 3)

        model = MeshModel(config, rngs=nnx.Rngs(params=jax.random.key(11)))
        latents = jax.random.normal(jax.random.key(12), (3, 16), dtype=jnp.float32)

        @nnx.jit
        def _forward(mod: MeshModel, z: jax.Array) -> dict[str, jax.Array]:
            return mod(z)

        out = _forward(model, latents)
        assert out["vertices"].shape == (3, 42, 3)
        assert out["faces"].shape == (3, 80, 3)

        vmapped_verts = jax.vmap(lambda z: model(z[None, :])["vertices"][0])(latents)
        for idx in range(latents.shape[0]):
            cond = float(
                mixed_condition_number(lambda z: model(z[None, :])["vertices"][0], latents[idx])
            )
            assert_forward_error(
                vmapped_verts[idx],
                out["vertices"][idx],
                condition=max(cond, 1.0),
                what=f"MeshModel vmap row {idx}",
            )

        grads = nnx.grad(lambda mod: jnp.mean(mod(latents)["vertices"] ** 2))(model)
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grads))

    def test_get_loss_fn_uses_typed_vertex_reconstruction_contract(self, mesh_model):
        """Mesh runtime loss should work with typed configs and return total_loss."""
        batch_size = 2
        target_vertices = jnp.zeros((batch_size, mesh_model.num_vertices, 3))
        mesh_model.eval()
        outputs = mesh_model(target_vertices)

        losses = mesh_model.get_loss_fn()({"vertices": target_vertices}, outputs)

        assert set(losses) == {"total_loss", "vertex_mse_loss"}
        assert jnp.isfinite(losses["total_loss"])
        assert jnp.isfinite(losses["vertex_mse_loss"])
        assert jnp.allclose(losses["total_loss"], losses["vertex_mse_loss"])
