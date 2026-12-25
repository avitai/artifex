"""Protein geometric constraints.

This module defines constraints specific to protein structure generation.
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import masked_mean, safe_atan2, safe_divide, safe_norm, safe_sqrt

from artifex.generative_models.core.configuration import (
    ProteinDihedralConfig,
    ProteinExtensionConfig,
)
from artifex.generative_models.extensions.base import ConstraintExtension


# Bond length constants (in Angstroms)
# Standard peptide bond lengths
BOND_LENGTHS = {
    "N-CA": 1.458,  # N to CA bond
    "CA-C": 1.523,  # CA to C bond
    "C-N": 1.329,  # C to N (peptide bond)
    "C-O": 1.231,  # C to O bond
}

# Bond angle constants (in degrees, converted to radians)
# Standard peptide bond angles
BOND_ANGLES = {
    "N-CA-C": math.radians(111.2),  # N-CA-C angle
    "CA-C-N": math.radians(116.2),  # CA-C-N angle
    "C-N-CA": math.radians(121.7),  # C-N-CA angle
}

# Dihedral angle constants
# Ramachandran preferences for different secondary structures
DIHEDRAL_ANGLES = {
    "alpha_helix": {
        "phi": math.radians(-57.8),  # Phi for alpha helix
        "psi": math.radians(-47.0),  # Psi for alpha helix
    },
    "beta_sheet": {
        "phi": math.radians(-139.0),  # Phi for beta sheet
        "psi": math.radians(135.0),  # Psi for beta sheet
    },
}


def _extract_protein_coordinates(
    outputs: dict[str, Any] | jax.Array,
    *,
    error_label: str,
) -> jax.Array:
    """Extract protein coordinates from model outputs.

    Protein-specific dict outputs must expose `atom_positions` when the tensor has
    a batch dimension. Generic `positions`/`coordinates` keys are accepted only
    when they already carry an explicit residue axis, which avoids silently
    treating flattened point clouds as protein structures.
    """
    source = "direct"
    if isinstance(outputs, dict):
        if "atom_positions" in outputs:
            coords = outputs["atom_positions"]
            source = "atom_positions"
        elif "positions" in outputs:
            coords = outputs["positions"]
            source = "positions"
        elif "coordinates" in outputs:
            coords = outputs["coordinates"]
            source = "coordinates"
        elif "predicted_coordinates" in outputs:
            coords = outputs["predicted_coordinates"]
            source = "predicted_coordinates"
        else:
            raise ValueError("No coordinates found in model outputs")
    else:
        coords = outputs

    if coords.ndim < 3 or coords.shape[-1] != 3 or coords.shape[-2] < 4:
        raise ValueError(
            f"{error_label} must have shape [..., num_residues, num_atoms, 3] "
            "with at least 4 atoms per residue"
        )

    if isinstance(outputs, dict) and source != "atom_positions" and coords.ndim == 3:
        raise ValueError(
            f"{error_label} require explicit 'atom_positions' for dict-based protein outputs; "
            "generic flattened point-cloud positions are ambiguous"
        )

    return coords


class ProteinBackboneConstraint(ConstraintExtension):
    """Enforces backbone constraints for protein models."""

    extension_type: str = "protein_backbone"

    def __init__(
        self,
        config: ProteinExtensionConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the backbone constraint.

        Args:
            config: Protein extension configuration.
            rngs: Random number generator keys.

        Raises:
            TypeError: If config is not a ProteinExtensionConfig
        """
        if not isinstance(config, ProteinExtensionConfig):
            raise TypeError(f"config must be a ProteinExtensionConfig, got {type(config).__name__}")

        super().__init__(config, rngs=rngs)

        # Extract constraint parameters from ProteinExtensionConfig fields
        # self.weight is inherited from parent class Extension
        self.bond_weight = config.bond_length_weight
        self.angle_weight = config.bond_angle_weight
        self.backbone_atoms = config.backbone_atoms
        # Convert backbone atoms tuple to indices (N=0, CA=1, C=2, O=3)
        atom_to_idx = {"N": 0, "CA": 1, "C": 2, "O": 3}
        self.backbone_indices = [
            atom_to_idx.get(atom, i) for i, atom in enumerate(config.backbone_atoms)
        ]

        # Set default bond parameters
        self.ideal_bond_lengths = {
            "N-CA": BOND_LENGTHS["N-CA"],
            "CA-C": BOND_LENGTHS["CA-C"],
            "C-N": BOND_LENGTHS["C-N"],
            "C-O": BOND_LENGTHS["C-O"],
        }
        # Update with any custom values from config
        if config.ideal_bond_lengths:
            self.ideal_bond_lengths.update(config.ideal_bond_lengths)

        # Set default angle parameters
        self.ideal_angles = {
            "N-CA-C": BOND_ANGLES["N-CA-C"],
            "CA-C-N": BOND_ANGLES["CA-C-N"],
            "C-N-CA": BOND_ANGLES["C-N-CA"],
        }
        # Update with any custom values from config
        if config.ideal_bond_angles:
            self.ideal_angles.update(config.ideal_bond_angles)

    def __call__(
        self, inputs: dict[str, Any], model_outputs: dict[str, Any], **kwargs
    ) -> dict[str, Any]:
        """Process model inputs/outputs to apply constraints.

        Args:
            inputs: Original inputs to the model.
            model_outputs: Outputs from the model.
            **kwargs: Additional keyword arguments.

        Returns:
            dictionary with protein backbone geometric metrics.
        """
        # Extract coordinates and mask
        coords = self._extract_coordinates(model_outputs)
        mask = self._extract_mask(inputs)

        bond_metrics = self._calculate_bond_metrics(coords, mask)
        angle_metrics = self._calculate_angle_metrics(coords, mask)
        valid_mask = _validate_atom_mask(coords, mask)
        bond_masks = _optional_bond_masks(valid_mask)
        angle_masks = _optional_angle_masks(valid_mask)

        n_ca_length_mean = masked_mean(bond_metrics["distances"]["N-CA"], bond_masks["N-CA"])
        ca_c_length_mean = masked_mean(bond_metrics["distances"]["CA-C"], bond_masks["CA-C"])
        c_n_length_mean = masked_mean(bond_metrics["distances"]["C-N"], bond_masks["C-N"])
        n_ca_c_angle_mean = masked_mean(
            angle_metrics["bond_angles"]["N-CA-C"], angle_masks["N-CA-C"]
        )
        ca_c_n_angle_mean = masked_mean(
            angle_metrics["bond_angles"]["CA-C-N"], angle_masks["CA-C-N"]
        )

        return {
            "distances": bond_metrics["distances"],
            "ideal_lengths": bond_metrics["ideal_lengths"],
            "deviations": bond_metrics["deviations"],
            "mean_deviations": bond_metrics["mean_deviations"],
            "deviation_sum": bond_metrics["deviation_sum"],
            "bond_angles": angle_metrics["bond_angles"],
            "angle_violations": angle_metrics["angle_violations"],
            "n_ca_length_mean": n_ca_length_mean,
            "ca_c_length_mean": ca_c_length_mean,
            "c_n_length_mean": c_n_length_mean,
            "n_ca_c_angle_mean": n_ca_c_angle_mean,
            "ca_c_n_angle_mean": ca_c_n_angle_mean,
            "bond_lengths": bond_metrics["distances"],
            "bond_violations": bond_metrics["deviations"],
        }

    def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, Any]) -> jax.Array:
        """Calculate constraint loss.

        Args:
            batch: Batch of data.
            model_outputs: Outputs from the model.

        Returns:
            Constraint loss.
        """
        # Extract coordinates
        coords = self._extract_coordinates(model_outputs)
        mask = self._extract_mask(batch)

        # Calculate bond length loss
        bond_loss = self._calculate_bond_loss(coords, mask)

        # Calculate bond angle loss
        angle_loss = self._calculate_angle_loss(coords, mask)

        # Combine losses with weights
        total_loss = self.bond_weight * bond_loss + self.angle_weight * angle_loss

        return total_loss

    def _extract_coordinates(self, outputs: dict[str, Any]) -> jax.Array:
        """Extract coordinates from model outputs.

        Args:
            outputs: Model outputs.

        Returns:
            Coordinates array with shape [..., num_residues, num_atoms, 3].
        """
        return _extract_protein_coordinates(outputs, error_label="Protein backbone coordinates")

    def _extract_mask(self, inputs: dict[str, Any]) -> jax.Array | None:
        """Extract mask from inputs.

        Args:
            inputs: Model inputs.

        Returns:
            Mask array or None if not available.
        """
        if "atom_mask" in inputs:
            return inputs["atom_mask"]
        elif "mask" in inputs:
            return inputs["mask"]
        return None

    def _calculate_bond_metrics(
        self, coords: jax.Array, mask: jax.Array | None = None
    ) -> dict[str, Any]:
        """Calculate bond metric values.

        Args:
            coords: Coordinates
            mask: Optional mask

        Returns:
            dictionary with bond metrics
        """
        valid_mask = _validate_atom_mask(coords, mask)
        distances = calculate_bond_lengths(coords, valid_mask)
        bond_masks = _optional_bond_masks(valid_mask)

        # Calculate ideal values as JAX scalars matching coords.dtype
        ideal_lengths = {
            "N-CA": jnp.asarray(self.ideal_bond_lengths["N-CA"], dtype=coords.dtype),
            "CA-C": jnp.asarray(self.ideal_bond_lengths["CA-C"], dtype=coords.dtype),
            "C-N": jnp.asarray(self.ideal_bond_lengths["C-N"], dtype=coords.dtype),
        }

        deviations = {
            bond_type: jnp.abs(values - ideal_lengths[bond_type])
            for bond_type, values in distances.items()
        }
        mean_deviations = {
            bond_type: masked_mean(values, bond_masks[bond_type])
            for bond_type, values in deviations.items()
        }
        deviation_sum = sum(mean_deviations.values())

        return {
            "distances": distances,
            "ideal_lengths": ideal_lengths,
            "deviations": deviations,
            "mean_deviations": mean_deviations,
            "deviation_sum": deviation_sum,
        }

    def _calculate_angle_metrics(
        self, coords: jax.Array, mask: jax.Array | None = None
    ) -> dict[str, Any]:
        """Calculate angle metrics.

        Args:
            coords: Coordinates
            mask: Optional mask

        Returns:
            dictionary with angle metrics
        """
        valid_mask = _validate_atom_mask(coords, mask)
        angles = calculate_bond_angles(coords, valid_mask)
        angle_masks = _optional_angle_masks(valid_mask)

        ideal_angles = {
            "N-CA-C": self.ideal_angles["N-CA-C"],
            "CA-C-N": self.ideal_angles["CA-C-N"],
        }
        violations = {
            angle_type: jnp.abs(values - ideal_angles[angle_type])
            for angle_type, values in angles.items()
        }
        mean_violations = {
            angle_type: masked_mean(values, angle_masks[angle_type])
            for angle_type, values in violations.items()
        }
        violation_sum = sum(mean_violations.values())

        return {
            "bond_angles": angles,
            "ideal_angles": ideal_angles,
            "angle_violations": violations,
            "mean_violations": mean_violations,
            "violation_sum": violation_sum,
        }

    def _calculate_bond_loss(self, coords: jax.Array, mask: jax.Array | None = None) -> jax.Array:
        """Calculate bond length loss.

        Args:
            coords: Protein coordinates with shape [..., num_residues, num_atoms, 3].
            mask: Optional mask with shape [..., num_residues, num_atoms].

        Returns:
            Bond length loss.
        """
        valid_mask = _validate_atom_mask(coords, mask)
        distances = calculate_bond_lengths(coords, valid_mask)
        bond_masks = _optional_bond_masks(valid_mask)

        total_error = jnp.zeros((), dtype=coords.dtype)
        valid_count = jnp.zeros((), dtype=coords.dtype)

        for bond_type, dist in distances.items():
            if bond_type not in self.ideal_bond_lengths:
                continue
            ideal = jnp.asarray(self.ideal_bond_lengths[bond_type], dtype=coords.dtype)
            error = jnp.square(dist - ideal)
            weights = bond_masks[bond_type]
            if weights is None:
                total_error = total_error + jnp.sum(error)
                valid_count = valid_count + jnp.asarray(error.size, dtype=coords.dtype)
            else:
                w = jnp.asarray(weights, dtype=coords.dtype)
                total_error = total_error + jnp.sum(error * w)
                valid_count = valid_count + jnp.sum(w)

        return safe_divide(total_error, valid_count)

    def _calculate_angle_loss(self, coords: jax.Array, mask: jax.Array | None = None) -> jax.Array:
        """Calculate bond angle loss.

        Args:
            coords: Protein coordinates with shape [..., num_residues, num_atoms, 3].
            mask: Optional mask with shape [..., num_residues, num_atoms].

        Returns:
            Bond angle loss.
        """
        valid_mask = _validate_atom_mask(coords, mask)
        angles = calculate_bond_angles(coords, valid_mask)
        angle_masks = _optional_angle_masks(valid_mask)

        total_error = jnp.zeros((), dtype=coords.dtype)
        valid_count = jnp.zeros((), dtype=coords.dtype)

        for angle_type, angle in angles.items():
            if angle_type not in self.ideal_angles:
                continue
            ideal = jnp.asarray(self.ideal_angles[angle_type], dtype=coords.dtype)
            error = jnp.square(angle - ideal)
            weights = angle_masks[angle_type]
            if weights is None:
                total_error = total_error + jnp.sum(error)
                valid_count = valid_count + jnp.asarray(error.size, dtype=coords.dtype)
            else:
                w = jnp.asarray(weights, dtype=coords.dtype)
                total_error = total_error + jnp.sum(error * w)
                valid_count = valid_count + jnp.sum(w)

        return safe_divide(total_error, valid_count)

    def _calculate_angles(self, v1: jax.Array, v2: jax.Array) -> jax.Array:
        """Calculate angles between two sets of vectors.

        Args:
            v1: First vectors with shape [..., 3]
            v2: Second vectors with shape [..., 3]

        Returns:
            Angles between vectors in radians
        """
        # Normalize vectors
        v1_norm = v1 / jnp.sqrt(jnp.sum(v1**2, axis=-1, keepdims=True) + 1e-8)
        v2_norm = v2 / jnp.sqrt(jnp.sum(v2**2, axis=-1, keepdims=True) + 1e-8)

        # Calculate dot product
        dot_product = jnp.sum(v1_norm * v2_norm, axis=-1)

        # Clip dot product to valid range for arccos
        dot_product = jnp.clip(dot_product, -1.0, 1.0)

        # Calculate angles
        angles = jnp.arccos(dot_product)

        return angles

    def _bond_length_loss(self, coords: jax.Array, mask: jax.Array | None = None) -> jax.Array:
        """Calculate bond length loss directly.

        Args:
            coords: Protein coordinates with shape [..., num_residues, num_atoms, 3].
            mask: Optional mask with shape [..., num_residues, num_atoms].

        Returns:
            Bond length loss.
        """
        return self._calculate_bond_loss(coords, mask)

    def _bond_angle_loss(self, coords: jax.Array, mask: jax.Array | None = None) -> jax.Array:
        """Calculate bond angle loss directly.

        Args:
            coords: Protein coordinates with shape [..., num_residues, num_atoms, 3].
            mask: Optional mask with shape [..., num_residues, num_atoms].

        Returns:
            Bond angle loss.
        """
        return self._calculate_angle_loss(coords, mask)

    def validate(self, outputs: dict[str, Any]) -> dict[str, Any]:
        """Validate a protein structure against geometric constraints.

        Args:
            outputs: Model outputs containing coordinates.

        Returns:
            dictionary with validation metrics.
        """
        # Extract coordinates
        coords = self._extract_coordinates(outputs)

        # Calculate bond metrics
        bond_metrics = self._calculate_bond_metrics(coords)
        # Calculate angle metrics
        angle_metrics = self._calculate_angle_metrics(coords)

        # Compute summary statistics over valid bonds and angles
        bond_masks = _optional_bond_masks(None)
        angle_masks = _optional_angle_masks(None)
        n_ca = bond_metrics["distances"]["N-CA"]
        ca_c = bond_metrics["distances"]["CA-C"]
        c_n = bond_metrics["distances"]["C-N"]
        n_ca_c = angle_metrics["bond_angles"]["N-CA-C"]
        ca_c_n = angle_metrics["bond_angles"]["CA-C-N"]

        n_ca_mean = masked_mean(n_ca, bond_masks["N-CA"])
        ca_c_mean = masked_mean(ca_c, bond_masks["CA-C"])
        c_n_mean = masked_mean(c_n, bond_masks["C-N"])
        n_ca_c_mean = masked_mean(n_ca_c, angle_masks["N-CA-C"])
        ca_c_n_mean = masked_mean(ca_c_n, angle_masks["CA-C-N"])

        metrics = {
            "n_ca_length_mean": n_ca_mean,
            "ca_c_length_mean": ca_c_mean,
            "c_n_length_mean": c_n_mean,
            "n_ca_length_std": safe_sqrt(masked_mean((n_ca - n_ca_mean) ** 2, bond_masks["N-CA"])),
            "ca_c_length_std": safe_sqrt(masked_mean((ca_c - ca_c_mean) ** 2, bond_masks["CA-C"])),
            "c_n_length_std": safe_sqrt(masked_mean((c_n - c_n_mean) ** 2, bond_masks["C-N"])),
            "n_ca_c_angle_mean": n_ca_c_mean,
            "ca_c_n_angle_mean": ca_c_n_mean,
            "n_ca_c_angle_std": safe_sqrt(
                masked_mean((n_ca_c - n_ca_c_mean) ** 2, angle_masks["N-CA-C"])
            ),
            "ca_c_n_angle_std": safe_sqrt(
                masked_mean((ca_c_n - ca_c_n_mean) ** 2, angle_masks["CA-C-N"])
            ),
        }

        return metrics


def _validate_atom_mask(coords: jax.Array, atom_mask: jax.Array | None) -> jax.Array | None:
    """Validate and broadcast ``atom_mask`` to ``coords.shape[:-1]``.

    Args:
        coords: Atomic coordinates with shape ``[..., num_residues, num_atoms, 3]``.
        atom_mask: Optional mask with shape ``[..., num_residues, num_atoms]`` (or
            ``[..., num_residues, 1]`` to broadcast a residue mask over atoms).

    Returns:
        Mask broadcast to ``[..., num_residues, num_atoms]``, or ``None``.

    Raises:
        ValueError: If ``atom_mask`` does not match ``[..., num_residues, num_atoms]``.
    """
    if atom_mask is None:
        return None
    expected = coords.shape[:-1]
    if (
        atom_mask.ndim != len(expected)
        or atom_mask.shape[:-1] != expected[:-1]
        or atom_mask.shape[-1] not in (1, expected[-1])
    ):
        raise ValueError(
            f"atom_mask must have shape [..., num_residues, num_atoms] matching {expected} "
            f"(pass mask[..., None] for a residue mask), got {atom_mask.shape}"
        )
    return jnp.broadcast_to(atom_mask, expected)


def _bond_masks(atom_mask: jax.Array) -> dict[str, jax.Array]:
    """Build per-bond validity masks matching :func:`calculate_bond_lengths` shapes."""
    n_mask = atom_mask[..., 0]
    ca_mask = atom_mask[..., 1]
    c_mask = atom_mask[..., 2]
    return {
        "N-CA": n_mask * ca_mask,
        "CA-C": ca_mask * c_mask,
        "C-N": c_mask[..., :-1] * n_mask[..., 1:],
    }


def _optional_bond_masks(atom_mask: jax.Array | None) -> dict[str, jax.Array | None]:
    """Return per-bond masks or ``None`` entries when no atom mask is provided."""
    if atom_mask is None:
        return {"N-CA": None, "CA-C": None, "C-N": None}
    return dict(_bond_masks(atom_mask))


def _angle_masks(atom_mask: jax.Array) -> dict[str, jax.Array]:
    """Build per-angle validity masks matching :func:`calculate_bond_angles` shapes."""
    n_mask = atom_mask[..., 0]
    ca_mask = atom_mask[..., 1]
    c_mask = atom_mask[..., 2]
    return {
        "N-CA-C": n_mask * ca_mask * c_mask,
        "CA-C-N": ca_mask[..., :-1] * c_mask[..., :-1] * n_mask[..., 1:],
    }


def _optional_angle_masks(atom_mask: jax.Array | None) -> dict[str, jax.Array | None]:
    """Return per-angle masks or ``None`` entries when no atom mask is provided."""
    if atom_mask is None:
        return {"N-CA-C": None, "CA-C-N": None}
    return dict(_angle_masks(atom_mask))


def calculate_bond_lengths(
    coords: jax.Array, atom_mask: jax.Array | None = None
) -> dict[str, jax.Array]:
    """Calculate bond lengths in a protein structure.

    ``N-CA`` and ``CA-C`` have shape ``[..., num_residues]``; inter-residue ``C-N``
    peptide bonds have shape ``[..., max(num_residues - 1, 0)]`` with no trailing
    placeholder entry.

    Args:
        coords: Atomic coordinates with shape ``[..., num_residues, num_atoms, 3]``.
        atom_mask: Optional mask for atoms with shape ``[..., num_residues, num_atoms]``.

    Returns:
        Dictionary of bond lengths for ``"N-CA"``, ``"CA-C"``, and ``"C-N"``.
    """
    n_pos = coords[..., 0, :]
    ca_pos = coords[..., 1, :]
    c_pos = coords[..., 2, :]

    n_ca_lengths = safe_norm(n_pos - ca_pos, axis=-1)
    ca_c_lengths = safe_norm(ca_pos - c_pos, axis=-1)
    c_n_lengths = safe_norm(c_pos[..., :-1, :] - n_pos[..., 1:, :], axis=-1)

    valid_mask = _validate_atom_mask(coords, atom_mask)
    if valid_mask is not None:
        masks = _bond_masks(valid_mask)
        n_ca_lengths = n_ca_lengths * masks["N-CA"]
        ca_c_lengths = ca_c_lengths * masks["CA-C"]
        c_n_lengths = c_n_lengths * masks["C-N"]

    return {
        "N-CA": n_ca_lengths,
        "CA-C": ca_c_lengths,
        "C-N": c_n_lengths,
    }


def calculate_bond_angles(
    coords: jax.Array, atom_mask: jax.Array | None = None
) -> dict[str, jax.Array]:
    """Calculate bond angles in a protein structure.

    ``N-CA-C`` has shape ``[..., num_residues]``; inter-residue ``CA-C-N`` angles
    have shape ``[..., max(num_residues - 1, 0)]`` with no trailing placeholder entry.

    Args:
        coords: Atomic coordinates with shape ``[..., num_residues, num_atoms, 3]``.
        atom_mask: Optional mask for atoms with shape ``[..., num_residues, num_atoms]``.

    Returns:
        Dictionary of bond angles for ``"N-CA-C"`` and ``"CA-C-N"``.
    """
    n_pos = coords[..., 0, :]
    ca_pos = coords[..., 1, :]
    c_pos = coords[..., 2, :]

    n_ca_c_angles = _calculate_angle(n_pos - ca_pos, c_pos - ca_pos)
    ca_c_n_angles = _calculate_angle(
        ca_pos[..., :-1, :] - c_pos[..., :-1, :],
        n_pos[..., 1:, :] - c_pos[..., :-1, :],
    )

    valid_mask = _validate_atom_mask(coords, atom_mask)
    if valid_mask is not None:
        masks = _angle_masks(valid_mask)
        n_ca_c_angles = n_ca_c_angles * masks["N-CA-C"]
        ca_c_n_angles = ca_c_n_angles * masks["CA-C-N"]

    return {
        "N-CA-C": n_ca_c_angles,
        "CA-C-N": ca_c_n_angles,
    }


def _calculate_angle(v1: jax.Array, v2: jax.Array) -> jax.Array:
    """Calculate angle between two vectors.

    Args:
        v1: First vector
        v2: Second vector

    Returns:
        Angle in radians
    """
    # Normalize vectors
    v1_norm = v1 / jnp.sqrt(jnp.sum(v1**2, axis=-1, keepdims=True) + 1e-7)
    v2_norm = v2 / jnp.sqrt(jnp.sum(v2**2, axis=-1, keepdims=True) + 1e-7)

    # Calculate dot product
    dot_product = jnp.sum(v1_norm * v2_norm, axis=-1)

    # Clamp dot product to valid range for arccos
    dot_product = jnp.clip(dot_product, -1.0, 1.0)

    # Calculate angle
    angle = jnp.arccos(dot_product)

    return angle


class ProteinDihedralConstraint(ConstraintExtension):
    """Enforces dihedral angle constraints for protein backbones."""

    extension_type: str = "protein_dihedral"

    def __init__(
        self,
        config: ProteinDihedralConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the dihedral constraint.

        Args:
            config: Protein dihedral configuration.
            rngs: Random number generator keys.

        Raises:
            TypeError: If config is not ProteinDihedralConfig.
        """
        if not isinstance(config, ProteinDihedralConfig):
            raise TypeError(f"config must be ProteinDihedralConfig, got {type(config).__name__}")

        super().__init__(config, rngs=rngs)

        # Extract constraint parameters from ProteinDihedralConfig fields
        # self.weight is inherited from parent class Extension
        self.phi_weight = config.phi_weight
        self.psi_weight = config.psi_weight
        self.omega_weight = config.omega_weight
        # Default backbone indices for N, CA, C, O atoms
        self.backbone_indices = [0, 1, 2, 3]

        # Set target dihedral angles based on secondary structure
        target_ss = config.target_secondary_structure
        if target_ss in DIHEDRAL_ANGLES:
            default_phi = DIHEDRAL_ANGLES[target_ss]["phi"]
            default_psi = DIHEDRAL_ANGLES[target_ss]["psi"]
        else:
            # Default to alpha helix if not specified
            default_phi = DIHEDRAL_ANGLES["alpha_helix"]["phi"]
            default_psi = DIHEDRAL_ANGLES["alpha_helix"]["psi"]

        # Use custom target values if provided, otherwise use defaults
        self.target_phi = config.ideal_phi if config.ideal_phi is not None else default_phi
        self.target_psi = config.ideal_psi if config.ideal_psi is not None else default_psi
        self.target_omega = config.ideal_omega

        # For compatibility with tests
        self.ideal_phi = self.target_phi
        self.ideal_psi = self.target_psi
        self.ideal_omega = self.target_omega

    def __call__(
        self, inputs: dict[str, Any], model_outputs: dict[str, Any], **kwargs
    ) -> dict[str, Any]:
        """Process model inputs/outputs to apply constraints.

        Args:
            inputs: Original inputs to the model.
            model_outputs: Outputs from the model.
            **kwargs: Additional keyword arguments.

        Returns:
            dictionary with dihedral angle metrics.
        """
        coords = self._extract_coordinates(model_outputs)
        mask = self._extract_mask(inputs)

        dihedrals = calculate_dihedral_angles(coords, mask)
        omega_angles = self._calculate_omega_angles(coords)

        violations = {
            "phi": jnp.abs(dihedrals["phi"] - self.target_phi),
            "psi": jnp.abs(dihedrals["psi"] - self.target_psi),
            "omega": jnp.abs(omega_angles - self.target_omega),
        }

        phi_mean = jnp.mean(dihedrals["phi"])
        phi_std = jnp.std(dihedrals["phi"])
        psi_mean = jnp.mean(dihedrals["psi"])
        psi_std = jnp.std(dihedrals["psi"])
        omega_mean = jnp.mean(omega_angles)
        omega_std = jnp.std(omega_angles)

        return {
            "dihedrals": dihedrals,
            "omega_angles": omega_angles,
            "dihedral_violations": violations,
            "phi_mean": phi_mean,
            "phi_std": phi_std,
            "psi_mean": psi_mean,
            "psi_std": psi_std,
            "omega_mean": omega_mean,
            "omega_std": omega_std,
        }

    def _extract_coordinates(self, outputs: dict[str, Any]) -> jax.Array:
        """Extract coordinates from model outputs.

        Args:
            outputs: Model outputs.

        Returns:
            Coordinates array with shape [..., num_residues, num_atoms, 3].
        """
        return _extract_protein_coordinates(outputs, error_label="Protein dihedral coordinates")

    def _extract_mask(self, inputs: dict[str, Any]) -> jax.Array | None:
        """Extract mask from inputs.

        Args:
            inputs: Model inputs.

        Returns:
            Mask array or None if not available.
        """
        if "atom_mask" in inputs:
            return inputs["atom_mask"]
        elif "mask" in inputs:
            return inputs["mask"]
        return None

    def _calculate_omega_angles(self, coords):
        """Calculate omega angles in a protein structure.

        Args:
            coords: Protein coordinates

        Returns:
            Omega angles array
        """
        # Extract atom positions
        n_pos = coords[..., 0, :]  # N atoms
        ca_pos = coords[..., 1, :]  # CA atoms
        c_pos = coords[..., 2, :]  # C atoms

        # Initialize output array with zeros
        omega = jnp.zeros(coords.shape[:-2])

        # Calculate omega angles (CA_i, C_i, N_{i+1}, CA_{i+1})
        if coords.shape[-2] > 1:
            ca_i = ca_pos[..., :-1, :]  # CA of residue i
            c_i = c_pos[..., :-1, :]  # C of residue i
            n_i_plus_1 = n_pos[..., 1:, :]  # N of residue i+1
            ca_i_plus_1 = ca_pos[..., 1:, :]  # CA of residue i+1

            omega_angles = _calculate_dihedral(ca_i, c_i, n_i_plus_1, ca_i_plus_1)

            # Only update if we have residues and to avoid shape issues
            num_residues = coords.shape[-2] - 1
            if num_residues > 0:
                # Update only the indices we computed to avoid shape mismatch
                omega = omega.at[..., : omega_angles.shape[-1]].set(omega_angles)

        return omega

    def validate(self, outputs: dict[str, Any]) -> dict[str, Any]:
        """Validate a protein structure against dihedral constraints.

        Args:
            outputs: Model outputs with coordinates.

        Returns:
            dictionary with validation metrics.
        """
        # Extract coordinates
        coords = self._extract_coordinates(outputs)

        # Calculate dihedral angles
        dihedrals = calculate_dihedral_angles(coords)
        omega_angles = self._calculate_omega_angles(coords)

        # Calculate statistics
        metrics = {
            "phi_mean": jnp.mean(dihedrals["phi"]),
            "phi_std": jnp.std(dihedrals["phi"]),
            "psi_mean": jnp.mean(dihedrals["psi"]),
            "psi_std": jnp.std(dihedrals["psi"]),
            "omega_mean": jnp.mean(omega_angles),
            "omega_std": jnp.std(omega_angles),
            "phi_target_diff": jnp.mean(jnp.abs(dihedrals["phi"] - self.target_phi)),
            "psi_target_diff": jnp.mean(jnp.abs(dihedrals["psi"] - self.target_psi)),
            "omega_target_diff": jnp.mean(jnp.abs(omega_angles - self.target_omega)),
        }

        return metrics

    def _calculate_dihedral(self, p1, p2, p3, p4):
        """Calculate dihedral angle between four points.

        Args:
            p1: First point coordinates
            p2: Second point coordinates
            p3: Third point coordinates
            p4: Fourth point coordinates

        Returns:
            Dihedral angle in radians
        """
        return _calculate_dihedral(p1, p2, p3, p4)

    def loss_fn(self, batch: dict[str, Any], model_outputs: dict[str, Any]) -> jax.Array:
        """Calculate dihedral angle loss.

        Args:
            batch: Batch of data.
            model_outputs: Outputs from the model.

        Returns:
            Dihedral angle constraint loss.
        """
        # Extract coordinates
        coords = self._extract_coordinates(model_outputs)
        # We extract the mask but don't use it in this implementation
        # It could be used in a more advanced implementation
        # mask = self._extract_mask(batch)

        # Calculate individual losses
        phi_loss = self._phi_angle_loss(coords)
        psi_loss = self._psi_angle_loss(coords)
        omega_loss = self._omega_angle_loss(coords)

        # Combine losses with weights
        total_loss = (
            self.phi_weight * phi_loss + self.psi_weight * psi_loss + self.omega_weight * omega_loss
        )

        return total_loss

    def _calculate_phi_angles(self, coords):
        """Calculate phi angles in a protein structure.

        Args:
            coords: Protein coordinates

        Returns:
            Phi angles array
        """
        dihedrals = calculate_dihedral_angles(coords)
        return dihedrals["phi"]

    def _calculate_psi_angles(self, coords):
        """Calculate psi angles in a protein structure.

        Args:
            coords: Protein coordinates

        Returns:
            Psi angles array
        """
        dihedrals = calculate_dihedral_angles(coords)
        return dihedrals["psi"]

    def _phi_angle_loss(self, coords):
        """Calculate phi angle loss.

        Args:
            coords: Protein coordinates

        Returns:
            Phi angle loss
        """
        phi_angles = self._calculate_phi_angles(coords)
        return jnp.mean(jnp.square(phi_angles - self.target_phi))

    def _psi_angle_loss(self, coords):
        """Calculate psi angle loss.

        Args:
            coords: Protein coordinates

        Returns:
            Psi angle loss
        """
        psi_angles = self._calculate_psi_angles(coords)
        return jnp.mean(jnp.square(psi_angles - self.target_psi))

    def _omega_angle_loss(self, coords):
        """Calculate omega angle loss.

        Args:
            coords: Protein coordinates

        Returns:
            Omega angle loss
        """
        omega_angles = self._calculate_omega_angles(coords)
        return jnp.mean(jnp.square(omega_angles - self.target_omega))


def calculate_dihedral_angles(
    coords: jax.Array, atom_mask: jax.Array | None = None
) -> dict[str, jax.Array]:
    """Calculate backbone dihedral angles (phi, psi).

    Args:
        coords: Atomic coordinates with shape [..., num_residues, num_atoms, 3]
        atom_mask: Optional mask for atoms with shape [..., num_residues, num_atoms]

    Returns:
        dictionary with phi and psi angles
    """
    # Extract backbone atom positions
    n_pos = coords[..., 0, :]  # N atoms
    ca_pos = coords[..., 1, :]  # CA atoms
    c_pos = coords[..., 2, :]  # C atoms

    # Initialize output arrays with zeros
    phi = jnp.zeros(coords.shape[:-2])  # Remove atom and coordinate dims
    psi = jnp.zeros(coords.shape[:-2])

    # Calculate phi angles (C_{i-1}, N_i, CA_i, C_i)
    if coords.shape[-2] > 1:  # More than one residue
        c_prev = c_pos[..., :-1, :]  # C of previous residue
        n_curr = n_pos[..., 1:, :]  # N of current residue
        ca_curr = ca_pos[..., 1:, :]  # CA of current residue
        c_curr = c_pos[..., 1:, :]  # C of current residue

        phi_angles = _calculate_dihedral(c_prev, n_curr, ca_curr, c_curr)

        # Only update if we have residues and to avoid shape issues
        num_residues = coords.shape[-2] - 1
        if num_residues > 0:
            # Update using 1: slice to match position of phi angles (which start at 2nd residue)
            # But ensure we don't exceed our computed angles size
            phi = phi.at[..., 1 : 1 + phi_angles.shape[-1]].set(phi_angles)

    # Calculate psi angles (N_i, CA_i, C_i, N_{i+1})
    if coords.shape[-2] > 2:  # More than two residues
        n_curr = n_pos[..., :-1, :]  # N of current residue
        ca_curr = ca_pos[..., :-1, :]  # CA of current residue
        c_curr = c_pos[..., :-1, :]  # C of current residue
        n_next = n_pos[..., 1:, :]  # N of next residue

        psi_angles = _calculate_dihedral(n_curr, ca_curr, c_curr, n_next)

        # Only update if we have enough residues
        num_residues = coords.shape[-2] - 1
        if num_residues > 0:
            # Update only the indices we computed to avoid shape mismatch
            psi = psi.at[..., : psi_angles.shape[-1]].set(psi_angles)

    # Check if masking is appropriate before applying
    use_mask = True
    if atom_mask is not None:
        # Check if mask and coords have compatible dimensions for calculations
        coord_shape = coords.shape[:-1]  # Ignore the coordinate dimension
        mask_shape = atom_mask.shape

        if len(coord_shape) != len(mask_shape) or coord_shape[:-1] != mask_shape[:-1]:
            # Shapes don't match as expected, so skip masking
            use_mask = False

    # Apply atom mask if provided and compatible
    if atom_mask is not None and use_mask:
        n_mask = atom_mask[..., 0]
        ca_mask = atom_mask[..., 1]
        c_mask = atom_mask[..., 2]

        # For phi angles, need C_{i-1}, N_i, CA_i, C_i
        phi_mask = jnp.zeros_like(phi)
        if coords.shape[-2] > 1:
            # Calculate the mask for valid phi angles
            phi_valid = c_mask[..., :-1] * n_mask[..., 1:] * ca_mask[..., 1:] * c_mask[..., 1:]

            # Only update if we have residues to mask
            num_residues = coords.shape[-2] - 1
            if num_residues > 0:
                # Create a properly sized mask and update
                temp_mask = jnp.zeros_like(phi[..., 1:])
                temp_mask = temp_mask + phi_valid  # Simple addition to ensure shape compatibility
                phi_mask = phi_mask.at[..., 1:].set(temp_mask)

        # For psi angles, need N_i, CA_i, C_i, N_{i+1}
        psi_mask = jnp.zeros_like(psi)
        if coords.shape[-2] > 2:
            # Calculate the mask for valid psi angles
            psi_valid = n_mask[..., :-1] * ca_mask[..., :-1] * c_mask[..., :-1] * n_mask[..., 1:]

            # Only update if we have residues to mask
            num_residues = coords.shape[-2] - 1
            if num_residues > 0:
                # Create a properly sized mask and update
                temp_mask = jnp.zeros_like(psi[..., :-1])
                temp_mask = temp_mask + psi_valid  # Simple addition to ensure shape compatibility
                psi_mask = psi_mask.at[..., :-1].set(temp_mask)

        # Apply masks
        phi = phi * phi_mask
        psi = psi * psi_mask

    return {"phi": phi, "psi": psi}


def _calculate_dihedral(p1: jax.Array, p2: jax.Array, p3: jax.Array, p4: jax.Array) -> jax.Array:
    """Calculate right-handed IUPAC dihedral angle between four points.

    Uses the Blondel-Karplus formulation backed by autograd-safe norm and
    atan2 primitives so gradients remain finite at collinear or zero-length
    configurations without epsilon bias.

    Args:
        p1: First point coordinates.
        p2: Second point coordinates.
        p3: Third point coordinates.
        p4: Fourth point coordinates.

    Returns:
        Dihedral angle in radians on ``[-pi, pi]``.
    """
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3
    n1 = jnp.cross(b1, b2)
    n2 = jnp.cross(b2, b3)
    y = safe_norm(b2, axis=-1) * jnp.sum(b1 * n2, axis=-1)
    x = jnp.sum(n1 * n2, axis=-1)
    return safe_atan2(y, x)
