"""Sphere-template mesh generative model."""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from artifex.generative_models.core.configuration.geometric_config import (
    MeshConfig,
)
from artifex.generative_models.models.geometric.base import GeometricModel


def _create_icosphere(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a unit subdivided icosphere ``(vertices, faces)`` in NumPy.

    Follows the standard regular-icosahedron midpoint subdivision (as in
    ``pytorch3d.utils.ico_sphere``): ``10 * 4**level + 2`` unit-norm vertices and
    ``20 * 4**level`` outward-oriented triangular faces forming a closed manifold.
    """
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    base_verts = np.array(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    base_verts /= np.linalg.norm(base_verts, axis=-1, keepdims=True)
    verts_list: list[np.ndarray] = [v for v in base_verts]
    faces: list[tuple[int, int, int]] = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]

    for _ in range(level):
        midpoint_cache: dict[tuple[int, int], int] = {}

        def _midpoint(i: int, j: int, cache: dict[tuple[int, int], int] = midpoint_cache) -> int:
            edge = (i, j) if i < j else (j, i)
            idx = cache.get(edge)
            if idx is None:
                mid = verts_list[edge[0]] + verts_list[edge[1]]
                mid = mid / np.linalg.norm(mid)
                idx = len(verts_list)
                verts_list.append(mid)
                cache[edge] = idx
            return idx

        next_faces: list[tuple[int, int, int]] = []
        for a, b, c in faces:
            ab = _midpoint(a, b)
            bc = _midpoint(b, c)
            ca = _midpoint(c, a)
            next_faces.append((a, ab, ca))
            next_faces.append((b, bc, ab))
            next_faces.append((c, ca, bc))
            next_faces.append((ab, bc, ca))
        faces = next_faces

    vertices_arr = np.asarray(verts_list, dtype=np.float32)
    faces_arr = np.asarray(faces, dtype=np.int32)
    return vertices_arr, faces_arr


class SiLU(nnx.Module):
    """SiLU activation function module."""

    def __init__(self):
        """Initialize SiLU activation module."""
        super().__init__()

    def __call__(self, x):
        """Apply the SiLU activation function.

        Args:
            x: Input tensor

        Returns:
            Tensor with SiLU activation applied
        """
        return nnx.silu(x)


class MeshModel(GeometricModel):
    """Sphere-template model for generating 3D meshes.

    Meshes consist of vertices (3D points) and faces (triangles) that
    connect the vertices. The retained public contract deforms one built-in
    sphere template and derives face topology from the configured vertex
    budget.
    """

    def __init__(self, config: MeshConfig, *, rngs: nnx.Rngs):
        """Initialize the mesh model.

        Args:
            config: MeshConfig dataclass with model parameters.
            rngs: Random number generator keys.

        Raises:
            TypeError: If config is not a MeshConfig
        """
        super().__init__(config, rngs=rngs)

        # Model parameters from dataclass config
        network = config.network
        self.embed_dim = network.embed_dim
        self.subdivision_level = config.subdivision_level
        self.num_vertices = config.num_vertices
        hidden_dims = list(network.hidden_dims)

        # Create latent embedding - use embed_dim as latent_dim
        self.latent_dim = network.embed_dim

        # MLP for vertex deformation
        layers: list[nnx.Module] = []
        in_dim = self.latent_dim
        for dim in hidden_dims:
            layers.append(nnx.Linear(in_features=in_dim, out_features=dim, rngs=rngs))
            # Use custom activation module
            layers.append(SiLU())
            in_dim = dim

        # Output layer for vertices
        layers.append(
            nnx.Linear(
                in_features=in_dim,
                out_features=self.num_vertices * 3,  # x,y,z for each vertex
                rngs=rngs,
            )
        )

        self.vertex_mlp = nnx.Sequential(*layers)

        # Build the unit icosphere template in NumPy at construction and store as constants
        template_vertices, template_faces = _create_icosphere(self.subdivision_level)
        self.template_vertices = jnp.asarray(template_vertices)
        self.faces = jnp.asarray(template_faces)

    def __call__(
        self,
        x: jax.Array | dict[str, Any] | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        """Process input and generate a mesh.

        Args:
            x: Input data, either latent vector or dictionary with 'z' key
            rngs: Optional RNG keys for stochastic operations

        Returns:
            dictionary containing 'vertices' and 'faces' for the generated mesh
        """
        # Generate random latent if not provided
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.PRNGKey(0))
        assert rngs is not None

        # Handle dictionary input format
        batch_size = 1
        faces = self.faces

        if isinstance(x, dict):
            # Extract vertices from dictionary
            vertices_input = x.get("vertices")
            # Store faces for later if provided
            if "faces" in x:
                faces = x["faces"]

            # Set batch size based on faces if vertices are None
            if vertices_input is None and faces is not None:
                batch_size = faces.shape[0]
            elif vertices_input is not None:
                batch_size = vertices_input.shape[0]
        else:
            # Direct array input
            vertices_input = x
            if vertices_input is not None:
                batch_size = vertices_input.shape[0]

        # If input is None, we need to generate latent vectors
        if vertices_input is None:
            # Use the provided rngs for random number generation
            key = rngs.params()
            latent = jax.random.normal(key, shape=(batch_size, self.latent_dim))
        else:
            # Use input vertices as latent directly
            if vertices_input.shape[-1] != self.latent_dim:
                # Reshape if needed - just flatten and take the first latent_dim values
                latent = vertices_input.reshape(batch_size, -1)
                latent = latent[:, : self.latent_dim]
            else:
                latent = vertices_input

        # Generate vertex deformations
        deformations = self.vertex_mlp(latent)
        deformations = deformations.reshape(batch_size, self.num_vertices, 3)

        # Apply deformations to template
        # Expand template to batch size
        template = jnp.tile(self.template_vertices[None], (batch_size, 1, 1))
        vertices = template + deformations
        batched_faces = self._batch_faces(faces, batch_size)

        return {"vertices": vertices, "latent": latent, "faces": batched_faces}

    @staticmethod
    def _batch_faces(faces: jax.Array, batch_size: int) -> jax.Array:
        """Broadcast template ``(F, 3)`` faces to ``(batch_size, F, 3)``."""
        if faces.ndim == 2:
            return jnp.broadcast_to(faces[None], (batch_size, *faces.shape))
        return faces

    def sample(self, n_samples: int, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Generate mesh samples.

        Args:
            n_samples: Number of samples to generate.
            rngs: Optional random number generator keys.

        Returns:
            Generated vertex positions with shape [n_samples, num_vertices, 3]
        """
        # Use the provided rngs or create a default one
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.PRNGKey(0))
        assert rngs is not None

        # Get the params key for random number generation
        key = rngs.params()

        # Generate latent vectors
        latents = jax.random.normal(key, shape=(n_samples, self.latent_dim))

        # Forward pass for all samples at once (batched)
        outputs = self(latents)
        return outputs["vertices"]

    def generate(self, n_samples: int = 1, *, rngs: nnx.Rngs | None = None, **kwargs) -> jax.Array:
        """Generate a batch of meshes. Alias for sample.

        Args:
            n_samples: Number of samples to generate
            rngs: Optional random number generator keys
            **kwargs: Additional keyword arguments passed to sample

        Returns:
            Array of vertex coordinates
        """
        # Call sample with the appropriate parameters
        return self.sample(n_samples=n_samples, rngs=rngs)

    def get_loss_fn(self, auxiliary: dict[str, Any] | None = None) -> Any:
        """Get the mesh runtime loss function.

        Args:
            auxiliary: Optional auxiliary outputs to use in the loss

        Returns:
            Loss function returning the generic total-loss contract
        """
        del auxiliary

        def loss_fn(batch: dict[str, jax.Array], outputs: dict[str, jax.Array], **kwargs):
            """Compute the typed mesh reconstruction loss.

            The mesh model runtime only reconstructs vertex positions directly.
            Specialized mesh primitives remain standalone helpers under
            ``artifex.generative_models.core.losses.geometric``.
            """
            del kwargs

            target_vertices = batch.get("vertices")
            if target_vertices is None:
                target_vertices = batch.get("target")
            if target_vertices is None:
                raise ValueError("MeshModel loss_fn requires batch['vertices'] or batch['target'].")

            pred_vertices = outputs["vertices"]
            vertex_mse_loss = jnp.mean((pred_vertices - target_vertices) ** 2)
            return {
                "total_loss": vertex_mse_loss,
                "vertex_mse_loss": vertex_mse_loss,
            }

        return loss_fn
