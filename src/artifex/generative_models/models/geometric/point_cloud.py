"""Point cloud model implementation."""

import logging
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx


logger = logging.getLogger(__name__)

from artifex.generative_models.core.configuration.geometric_config import (
    PointCloudConfig,
)
from artifex.generative_models.core.layers.transformers import (
    TransformerEncoderBlock,
)
from artifex.generative_models.extensions.base import Extension
from artifex.generative_models.models.geometric.base import GeometricModel


class PointCloudModel(GeometricModel):
    """Model for generating point cloud data.

    This model can be used for generating arbitrary point cloud data,
    including protein structures when extended with protein-specific
    extensions.
    """

    def __init__(
        self,
        config: PointCloudConfig,
        *,
        extensions: Mapping[str, Extension] | None = None,
        rngs: nnx.Rngs,
    ):
        """Initialize the point cloud model.

        Args:
            config: PointCloudConfig dataclass with model parameters.
            extensions: Optional dictionary of extension modules.
            rngs: Random number generator keys.

        Raises:
            TypeError: If config is not a PointCloudConfig
        """
        super().__init__(config, extensions=extensions, rngs=rngs)

        network = config.network

        # Extract configuration parameters from dataclass config
        self.embed_dim = network.embed_dim
        self.num_points = config.num_points
        self.num_layers = network.num_layers
        self.num_heads = network.num_heads
        self.dropout = config.dropout_rate

        # Initialize transformer blocks using nnx.List for proper pytree handling
        self.transformer_blocks = nnx.List(
            [
                TransformerEncoderBlock(
                    hidden_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    dropout_rate=self.dropout,
                    rngs=rngs,
                )
                for _ in range(self.num_layers)
            ]
        )

        # Initialize coordinate projection
        self.coord_proj = nnx.Linear(
            in_features=self.embed_dim, out_features=3, rngs=rngs
        )  # project to 3D coordinates

        # Initialize embeddings
        self.pos_embedding = nnx.Embed(
            num_embeddings=self.num_points,
            features=self.embed_dim,
            rngs=rngs,
        )

    def _normalize_inputs(
        self,
        x: jax.Array | dict[str, jax.Array] | None,
    ) -> tuple[dict[str, Any], int, tuple[int, int, int, int] | None]:
        """Copy caller inputs into a normalized dict and flatten protein shapes."""
        if x is None:
            return {}, 1, None
        normalized: dict[str, Any] = {"positions": x} if isinstance(x, jax.Array) else dict(x)

        batch_size = 1
        for key in ("positions", "features"):
            if normalized.get(key) is not None:
                batch_size = normalized[key].shape[0]
                break

        protein_atom_positions_shape: tuple[int, int, int, int] | None = None
        if "atom_positions" in normalized and len(normalized["atom_positions"].shape) == 4:
            batch_size, num_residues, num_atoms, _ = normalized["atom_positions"].shape
            protein_atom_positions_shape = (batch_size, num_residues, num_atoms, 3)
            normalized["positions"] = normalized["atom_positions"].reshape(
                batch_size, num_residues * num_atoms, 3
            )

        if (
            "atom_mask" in normalized
            and "mask" not in normalized
            and len(normalized["atom_mask"].shape) == 3
        ):
            mask = normalized["atom_mask"]
            batch_size, num_residues, num_atoms = mask.shape
            normalized["mask"] = mask.reshape(batch_size, num_residues * num_atoms)

        return normalized, batch_size, protein_atom_positions_shape

    def _align_point_axis(self, array: jax.Array, *, constant_values: int = 0) -> jax.Array:
        """Pad or truncate axis 1 of a batched point tensor to ``self.num_points``."""
        length = array.shape[1]
        if length == self.num_points:
            return array
        if length < self.num_points:
            padding = [(0, 0), (0, self.num_points - length)] + [(0, 0)] * (array.ndim - 2)
            return jnp.pad(array, padding, constant_values=constant_values)
        return array[:, : self.num_points, ...]

    def _build_attention_mask(self, normalized_x: dict[str, Any]) -> jax.Array | None:
        """Build a ``[batch, 1, 1, num_points]`` boolean attention mask when present."""
        mask = normalized_x.get("mask")
        if mask is None:
            return None
        aligned_mask = self._align_point_axis(mask, constant_values=0)
        return (aligned_mask > 0)[:, None, None, :]

    def _forward_point_cloud_core(
        self,
        x: jax.Array | dict[str, jax.Array] | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], tuple[int, int, int, int] | None]:
        """Run the point-cloud backbone without applying extensions."""
        normalized_x, batch_size, protein_atom_positions_shape = self._normalize_inputs(x)

        pos_indices = jnp.arange(self.num_points)
        embeddings = self.pos_embedding(pos_indices)[None, :, :].repeat(batch_size, axis=0)

        if "features" in normalized_x:
            embeddings = embeddings + self._align_point_axis(normalized_x["features"])

        attention_mask = self._build_attention_mask(normalized_x)
        for block in self.transformer_blocks:
            embeddings = block(embeddings, mask=attention_mask, rngs=rngs)

        coords = self.coord_proj(embeddings)
        outputs: dict[str, Any] = {"positions": coords, "embeddings": embeddings}
        return normalized_x, outputs, protein_atom_positions_shape

    def _sync_after_projection(self, previous: Any, updated: Any) -> Any:
        """Rebuild derived ``atom_positions`` from projected ``positions``."""
        if not (isinstance(previous, dict) and isinstance(updated, dict)):
            return updated
        if "atom_positions" not in previous or "positions" not in updated:
            return updated

        atom_shape = previous["atom_positions"].shape
        pos_changed = updated.get("positions") is not previous.get("positions")
        atom_changed = updated.get("atom_positions") is not previous.get("atom_positions")
        if atom_changed and "atom_positions" in updated:
            raise ValueError(
                "Point-cloud projections must target 'positions'; "
                "'atom_positions' is a derived view"
            )
        if pos_changed:
            return {**updated, "atom_positions": updated["positions"].reshape(atom_shape)}
        return updated

    def __call__(
        self,
        x: jax.Array | dict[str, jax.Array] | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, Any]:
        """Forward pass through the model.

        Args:
            x: Optional input array or dict.
            rngs: Random number generator keys for stochastic operations.

        Returns:
            dictionary with model outputs.
        """
        normalized_x, outputs, protein_atom_positions_shape = self._forward_point_cloud_core(
            x, rngs=rngs
        )
        if protein_atom_positions_shape is not None:
            outputs["atom_positions"] = outputs["positions"].reshape(protein_atom_positions_shape)

        processed_outputs, extension_outputs = self.apply_extensions(normalized_x, outputs)
        return {**processed_outputs, "extension_outputs": extension_outputs}

    def sample(self, n_samples: int, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Generate point cloud samples.

        Args:
            n_samples: Number of samples to generate.
            rngs: Optional random number generator keys.

        Returns:
            Generated point clouds with shape [n_samples, num_points, 3]
        """
        # Use the provided rngs or create a default one
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.PRNGKey(0))

        # Get the params key for random number generation
        key = rngs.params()

        # Create random normal vectors
        shape = (n_samples, self.num_points, self.embed_dim)
        random_vectors = jax.random.normal(key, shape=shape)

        # Process all samples as a batch through transformer blocks
        embedded = random_vectors
        for block in self.transformer_blocks:
            embedded = block(embedded)

        # Project to 3D coordinates
        return self.coord_proj(embedded)

    def generate(self, n_samples: int = 1, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Generate point cloud samples. Alias for sample.

        Args:
            n_samples: Number of samples to generate
            rngs: Optional random number generator keys

        Returns:
            Generated point clouds with shape [n_samples, num_points, 3]
        """
        # Call sample with the appropriate parameters
        return self.sample(n_samples=n_samples, rngs=rngs)

    def get_loss_fn(self, auxiliary: dict[str, Any] | None = None) -> Any:
        """Get the loss function for the model.

        Args:
            auxiliary: Optional auxiliary outputs to use in the loss.

        Returns:
            Point cloud loss function.
        """

        def loss_fn(
            batch: dict[str, jax.Array],
            outputs: Any,
            *,
            step: jax.Array | int | None = None,
        ) -> dict[str, jax.Array]:
            # Get target point cloud
            target = None

            # Try to get target from various possible keys
            if "positions" in batch:
                target = batch["positions"]
            elif "target" in batch:
                target = batch["target"]
            elif "atom_positions" in batch:
                # Protein-specific format
                target = batch["atom_positions"]
                # Handle reshaping if needed
                if len(target.shape) == 4:  # [batch, residue, atoms, 3]
                    batch_size, num_residues, num_atoms, _ = target.shape
                    target = target.reshape(batch_size, num_residues * num_atoms, 3)

            if target is None:
                raise ValueError(
                    "Batch must contain 'positions', 'atom_positions', "
                    "or 'target' for loss calculation"
                )

            # Get predicted point cloud
            if isinstance(outputs, dict):
                predicted = outputs.get("positions", outputs)
            else:
                predicted = outputs

            # Check if shapes match, reshape if needed
            if predicted.shape != target.shape:
                if len(predicted.shape) == 4 and len(target.shape) == 3:
                    # Predicted is [batch, residues, atoms, 3], target is [batch, num_points, 3]
                    batch_size = predicted.shape[0]
                    num_residues = predicted.shape[1]
                    num_atoms = predicted.shape[2]
                    # Reshape predicted to match target
                    predicted = predicted.reshape(batch_size, num_residues * num_atoms, 3)
                elif len(predicted.shape) == 3 and len(target.shape) == 4:
                    # Predicted is [batch, num_points, 3], target is [batch, residues, atoms, 3]
                    batch_size = target.shape[0]
                    num_residues = target.shape[1]
                    num_atoms = target.shape[2]
                    # Reshape target to match predicted
                    target = target.reshape(batch_size, num_residues * num_atoms, 3)

            # Apply mask if available
            mask = batch.get("mask", None)
            if mask is None and "atom_mask" in batch:
                # Try to use atom_mask if available
                atom_mask = batch["atom_mask"]
                if len(atom_mask.shape) == 3:  # [batch, residues, atoms]
                    batch_size = atom_mask.shape[0]
                    num_residues = atom_mask.shape[1]
                    num_atoms = atom_mask.shape[2]
                    mask = atom_mask.reshape(batch_size, num_residues * num_atoms)

            # Adapt mask shape if needed
            if mask is not None and len(mask.shape) < len(target.shape):
                # Expand mask for coordinate dimensions
                if len(mask.shape) == 2 and len(target.shape) == 3:
                    # [B, N] -> [B, N, 1]
                    expanded_mask = mask[:, :, None]
                else:
                    # This will raise an error, but we'll handle it properly
                    expanded_mask = mask

                # Calculate masked MSE loss
                try:
                    sq_diff = jnp.square(predicted - target) * expanded_mask
                    mse_loss = jnp.sum(sq_diff) / (jnp.sum(mask) * 3 + 1e-8)
                except (ValueError, TypeError) as e:
                    # If broadcasting fails, log useful debug info and re-raise
                    logger.error(
                        "Error during loss calculation: %s | "
                        "predicted shape: %s, target shape: %s | "
                        "mask shape: %s, expanded_mask shape: %s",
                        e,
                        predicted.shape,
                        target.shape,
                        mask.shape,
                        expanded_mask.shape,
                    )
                    raise
            else:
                # Calculate simple MSE loss
                mse_loss = jnp.mean(jnp.square(predicted - target))

            extension_losses = self.get_extension_losses(batch, outputs, step=step)

            # Combine losses
            total_loss = mse_loss
            for name, loss in extension_losses.items():
                total_loss = total_loss + loss

            # Return loss dict
            return {
                "total_loss": total_loss,
                "mse_loss": mse_loss,
                **extension_losses,
            }

        return loss_fn
