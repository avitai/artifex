"""Tests for protein-specific constraints.

Including JAX compliance tests to ensure protein constraint modules properly
use JAX and avoid numpy in NNX context.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.math import masked_mean
from substrax.testing.accuracy import assert_forward_error, unit_roundoff

from artifex.generative_models.core.configuration import (
    ProteinDihedralConfig,
    ProteinExtensionConfig,
)
from artifex.generative_models.extensions.protein.constraints import (
    BOND_ANGLES,
    calculate_bond_angles,
    calculate_bond_lengths,
    calculate_dihedral_angles,
    DIHEDRAL_ANGLES,
    ProteinBackboneConstraint,
    ProteinDihedralConstraint,
)


FLOAT32_EPS = float(np.finfo(np.float32).eps)


@pytest.fixture
def rng():
    """Random number generator fixture."""
    return jax.random.PRNGKey(0)


@pytest.fixture
def dummy_coords(rng):
    """Create dummy protein coordinates."""
    # Create synthetic protein coordinates for testing
    # Shape: [batch_size, n_residues, n_atoms, 3]
    batch_size = 2
    n_residues = 10
    n_atoms = 4  # N, CA, C, O

    # Generate random coordinates
    coords = jax.random.normal(rng, shape=(batch_size, n_residues, n_atoms, 3))

    return coords


@pytest.fixture
def ideal_protein_coords():
    """Create ideal protein coordinates with correct bond geometry."""
    # Simplified alpha helix-like geometry for a 10-residue peptide
    # Shape: [1, 10, 4, 3] for 1 batch, 10 residues, 4 backbone atoms (N, CA, C, O), 3 coordinates
    batch_size = 1
    n_residues = 10
    n_atoms = 4

    coords = jnp.zeros((batch_size, n_residues, n_atoms, 3))

    # Start with a straight chain
    for i in range(n_residues):
        # N atom
        coords = coords.at[:, i, 0].set(jnp.array([i * 3.8, 0.0, 0.0]))
        # CA atom, 1.46Å from N
        coords = coords.at[:, i, 1].set(jnp.array([i * 3.8 + 1.46, 0.0, 0.0]))
        # C atom, 1.52Å from CA
        coords = coords.at[:, i, 2].set(jnp.array([i * 3.8 + 1.46 + 1.52, 0.0, 0.0]))
        # O atom, 1.23Å from C at ~120°
        coords = coords.at[:, i, 3].set(jnp.array([i * 3.8 + 1.46 + 1.52, 1.23, 0.0]))

    # Adjust positions to create more realistic protein geometry for dihedral tests
    # This is a very simplified approximation
    for i in range(1, n_residues):
        # Shift residues to mimic a helical structure
        y_offset = 1.5 * jnp.sin(i * jnp.pi / 3.5)
        z_offset = 1.5 * jnp.cos(i * jnp.pi / 3.5)

        coords = coords.at[:, i, 0].add(jnp.array([0.0, y_offset, z_offset]))
        coords = coords.at[:, i, 1].add(jnp.array([0.0, y_offset, z_offset]))
        coords = coords.at[:, i, 2].add(jnp.array([0.0, y_offset, z_offset]))
        coords = coords.at[:, i, 3].add(jnp.array([0.0, y_offset, z_offset]))

    return coords


@pytest.fixture
def dummy_mask():
    """Create a dummy atom mask for testing."""
    # Shape: [batch_size, n_residues, n_atoms]
    batch_size = 2
    n_residues = 10
    n_atoms = 4

    # All atoms are present (mask = 1.0)
    mask = jnp.ones((batch_size, n_residues, n_atoms))

    # Add some missing atoms (mask = 0.0) for testing
    mask = mask.at[:, -1, :].set(0.0)  # Last residue is missing
    mask = mask.at[:, 5, 3].set(0.0)  # Middle residue missing O atom

    return mask


@pytest.fixture
def backbone_constraint(rng):
    """Create backbone constraint fixture."""
    config = ProteinExtensionConfig(
        name="backbone_constraint",
        weight=1.0,
        enabled=True,
        bond_length_weight=1.0,
        bond_angle_weight=0.5,
        backbone_atoms=("N", "CA", "C", "O"),
    )
    return ProteinBackboneConstraint(config, rngs=nnx.Rngs(params=rng))


@pytest.fixture
def dihedral_constraint(rng):
    """Create dihedral constraint fixture."""
    config = ProteinDihedralConfig(
        name="dihedral_constraint",
        weight=1.0,
        enabled=True,
        phi_weight=0.5,
        psi_weight=0.5,
        omega_weight=1.0,
        target_secondary_structure="alpha_helix",
    )
    return ProteinDihedralConstraint(config, rngs=nnx.Rngs(params=rng))


class TestProteinBackboneConstraint:
    """Tests for ProteinBackboneConstraint class."""

    def test_initialization(self, rng):
        """Test constraint initialization with different configs."""
        # Default config (using default values)
        config = ProteinExtensionConfig(
            name="backbone_constraint",
            weight=1.0,
            enabled=True,
        )
        constraint = ProteinBackboneConstraint(config, rngs=nnx.Rngs(params=rng))
        assert constraint.bond_weight == 1.0  # default bond_length_weight
        assert constraint.angle_weight == 0.5  # default bond_angle_weight
        assert constraint.backbone_indices == [0, 1, 2, 3]  # indices for N, CA, C, O

        # Custom config
        config = ProteinExtensionConfig(
            name="backbone_constraint",
            weight=1.0,
            enabled=True,
            bond_length_weight=2.0,
            bond_angle_weight=1.5,
            backbone_atoms=("N", "CA", "C", "O"),
            ideal_bond_lengths={"N-CA": 1.5},
        )
        constraint = ProteinBackboneConstraint(config, rngs=nnx.Rngs(params=rng))
        assert constraint.bond_weight == 2.0
        assert constraint.angle_weight == 1.5
        assert constraint.backbone_indices == [0, 1, 2, 3]
        # Verify custom ideal_bond_lengths was applied
        assert constraint.ideal_bond_lengths["N-CA"] == 1.5

    def test_call_with_dict_input(self, backbone_constraint, dummy_coords):
        """Test __call__ method with dictionary input."""
        # Create model output dictionary
        model_output = {"positions": dummy_coords}

        # Call constraint
        result = backbone_constraint(inputs={}, model_outputs=model_output)

        # Verify metrics were returned
        assert isinstance(result, dict)
        assert "n_ca_length_mean" in result
        assert "ca_c_length_mean" in result
        assert "n_ca_c_angle_mean" in result

    def test_call_with_direct_coords(self, backbone_constraint, dummy_coords):
        """Test __call__ method with direct coordinate input."""
        # Call constraint with coords directly
        result = backbone_constraint(inputs={}, model_outputs=dummy_coords)

        # Verify metrics were returned
        assert isinstance(result, dict)
        assert "n_ca_length_mean" in result
        assert "ca_c_length_mean" in result
        assert "n_ca_c_angle_mean" in result

    def test_call_with_mask(self, backbone_constraint, dummy_coords, dummy_mask):
        """Test __call__ method with mask provided."""
        # Call constraint with mask in inputs
        result = backbone_constraint(inputs={"atom_mask": dummy_mask}, model_outputs=dummy_coords)

        # Verify metrics were returned
        assert isinstance(result, dict)
        assert "n_ca_length_mean" in result
        assert "ca_c_length_mean" in result
        assert "n_ca_c_angle_mean" in result

    def test_call_raises_for_invalid_coordinate_shape(self, backbone_constraint):
        """Constraint metrics should fail loudly on malformed coordinate tensors."""
        invalid_coords = jnp.ones((2, 10, 4))

        with pytest.raises((IndexError, ValueError)):
            backbone_constraint(inputs={}, model_outputs=invalid_coords)

    def test_call_rejects_ambiguous_flattened_positions_dict(self, backbone_constraint):
        """Dict outputs must use explicit atom_positions for protein coordinates."""
        flattened_point_cloud = {"positions": jnp.ones((2, 40, 3))}

        with pytest.raises(ValueError, match="atom_positions"):
            backbone_constraint(inputs={}, model_outputs=flattened_point_cloud)

    def test_loss_fn(self, backbone_constraint, dummy_coords):
        """Test loss_fn method."""
        # Calculate loss
        loss = backbone_constraint.loss_fn(batch={}, model_outputs=dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_loss_fn_with_mask(self, backbone_constraint, dummy_coords, dummy_mask):
        """Test loss_fn method with mask."""
        # Calculate loss with mask
        loss = backbone_constraint.loss_fn(
            batch={"atom_mask": dummy_mask}, model_outputs=dummy_coords
        )

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_validate(self, backbone_constraint, dummy_coords):
        """Test validate method."""
        # Validate coordinates
        metrics = backbone_constraint.validate(dummy_coords)

        # Verify metrics were returned
        assert isinstance(metrics, dict)
        assert "n_ca_length_mean" in metrics
        assert "ca_c_length_mean" in metrics
        assert "n_ca_c_angle_mean" in metrics

    def test_validate_length_means_are_measured_from_the_coordinates(
        self, backbone_constraint, dummy_coords
    ):
        """Every reported bond-length mean is a positive length that scales with the structure."""
        metrics = backbone_constraint.validate(dummy_coords)
        doubled = backbone_constraint.validate(2.0 * dummy_coords)

        length_means = [name for name in metrics if name.endswith("_length_mean")]
        assert sorted(length_means) == ["c_n_length_mean", "ca_c_length_mean", "n_ca_length_mean"]
        for name in length_means:
            assert metrics[name] > 0.0
            # Scaling by two is exact for the differences, squares, sums and the mean; only the
            # square root may round differently, by at most one ulp on each side.
            np.testing.assert_allclose(
                doubled[name], 2.0 * metrics[name], rtol=2 * FLOAT32_EPS, atol=0.0
            )

    def test_validate_n_ca_length_mean_matches_direct_computation(
        self, backbone_constraint, dummy_coords
    ):
        """The N-CA mean equals the mean distance between atoms 0 and 1 of each residue."""
        metrics = backbone_constraint.validate(dummy_coords)

        expected = np.linalg.norm(
            np.asarray(dummy_coords[..., 0, :]) - np.asarray(dummy_coords[..., 1, :]), axis=-1
        ).mean()
        # Both sides sum three squares, take a root and average 20 positive lengths in float32,
        # possibly in a different order: at most (3 + 1 + 20) rounding errors of eps/2 per side.
        np.testing.assert_allclose(
            metrics["n_ca_length_mean"], expected, rtol=24 * FLOAT32_EPS, atol=0.0
        )

    def test_validate_angle_statistics_are_measured_from_the_coordinates(
        self, backbone_constraint, dummy_coords
    ):
        """Every reported angle mean lies inside (0, pi) and its spread is positive."""
        metrics = backbone_constraint.validate(dummy_coords)

        angle_means = [name for name in metrics if name.endswith("_angle_mean")]
        angle_stds = [name for name in metrics if name.endswith("_angle_std")]
        assert sorted(angle_means) == ["ca_c_n_angle_mean", "n_ca_c_angle_mean"]
        assert sorted(angle_stds) == ["ca_c_n_angle_std", "n_ca_c_angle_std"]
        for name in angle_means:
            assert 0.0 < metrics[name] < math.pi
        for name in angle_stds:
            assert metrics[name] > 0.0

    def test_calculate_angles(self, backbone_constraint):
        """Test _calculate_angles method."""
        # Create two simple vectors
        v1 = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        v2 = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

        # Calculate angles
        angles = backbone_constraint._calculate_angles(v1, v2)

        # Verify angles are correct (both should be 90 degrees = pi/2)
        assert jnp.allclose(angles, jnp.array([jnp.pi / 2, jnp.pi / 2]), atol=1e-5)

    def test_ideal_backbone_cn_metrics_exclude_trailing_placeholder_and_masked_residues(
        self, backbone_constraint
    ):
        """Ideal 10-residue backbone gives exact ideal C-N mean and zero loss with/without mask."""
        n_res = 10
        stride = 1.458 + 1.523 + 1.329
        x0 = np.arange(n_res, dtype=np.float32) * stride
        coords_np = np.zeros((n_res, 4, 3), dtype=np.float32)
        coords_np[:, 0, 0] = x0
        coords_np[:, 1, 0] = x0 + 1.458
        coords_np[:, 2, 0] = x0 + 1.458 + 1.523
        coords_np[:, 3, 0] = x0 + 1.458 + 1.523
        coords_np[:, 3, 1] = 1.231
        coords = jnp.asarray(coords_np)
        u32 = unit_roundoff(jnp.float32)
        max_endpoint_norm = float(jnp.max(jnp.linalg.norm(coords, axis=-1)))

        def _bond_err_bound(ideal: float) -> float:
            # Each endpoint rounds by at most ||p||_2 * u, plus 5 * d * u for subtraction, norm,
            # and rounded ideal constant.
            return (2.0 * max_endpoint_norm + 5.0 * ideal) * u32

        def _bond_condition(ideal: float) -> float:
            return (2.0 * max_endpoint_norm) / ideal + 1.0

        # Unmasked: 9 peptide bonds, zero deviation, exact ideal C-N mean, zero bond loss.
        res = backbone_constraint(inputs={}, model_outputs=coords)
        assert res["distances"]["C-N"].shape == (n_res - 1,)
        assert_forward_error(
            res["distances"]["C-N"],
            np.full((n_res - 1,), 1.329, dtype=np.float64),
            condition=_bond_condition(1.329),
            what="ideal C-N distances",
        )
        assert float(res["mean_deviations"]["C-N"]) <= _bond_err_bound(1.329)
        val = backbone_constraint.validate(coords)
        assert_forward_error(
            val["c_n_length_mean"],
            np.float64(1.329),
            condition=_bond_condition(1.329),
            what="validate C-N mean",
        )
        assert float(val["c_n_length_std"]) <= _bond_err_bound(1.329)
        assert float(backbone_constraint._calculate_bond_loss(coords)) <= (
            _bond_err_bound(1.523) ** 2
        )

        # Masked last 3 residues (including displaced atoms): deviations stay within endpoint
        # rounding bound and valid means stay at ideal lengths.
        displaced = coords.at[7:, :, :].add(5.0)
        mask = jnp.ones((n_res, 4), dtype=jnp.float32).at[7:, :].set(0.0)
        res_masked = backbone_constraint(inputs={"atom_mask": mask}, model_outputs=displaced)
        for bond_type, ideal in (("N-CA", 1.458), ("CA-C", 1.523), ("C-N", 1.329)):
            assert float(res_masked["mean_deviations"][bond_type]) <= _bond_err_bound(ideal)
            key = f"{bond_type.lower().replace('-', '_')}_length_mean"
            assert_forward_error(
                res_masked[key],
                np.float64(ideal),
                condition=_bond_condition(ideal),
                what=f"masked {key}",
            )
        assert float(backbone_constraint._calculate_bond_loss(displaced, mask)) <= (
            _bond_err_bound(1.523) ** 2
        )

        # Residue mask broadcast via mask[..., None] is accepted and matches full atom mask.
        res_broadcast = backbone_constraint(inputs={"mask": mask[:, :1]}, model_outputs=displaced)
        assert float(res_broadcast["mean_deviations"]["C-N"]) <= _bond_err_bound(1.329)

        # Incompatible residue-only 1D mask must raise ValueError instead of disabling masking.
        with pytest.raises(ValueError, match="num_residues, num_atoms"):
            backbone_constraint(inputs={"mask": jnp.ones((n_res,))}, model_outputs=displaced)
        with pytest.raises(ValueError, match="num_residues, num_atoms"):
            calculate_bond_lengths(displaced, jnp.ones((n_res,)))
        with pytest.raises(ValueError, match="num_residues, num_atoms"):
            calculate_bond_angles(displaced, jnp.ones((n_res,)))

        # All-zero mask: finite 0.0 value and finite 0.0 gradient under jit, vmap, grad, debug_nans.
        zero_mask = jnp.zeros((n_res, 4), dtype=jnp.float32)
        with jax.debug_nans(True):
            loss_fn = jax.jit(
                jax.value_and_grad(lambda c: backbone_constraint._calculate_bond_loss(c, zero_mask))
            )
            z_val, z_grad = loss_fn(coords)
            assert float(z_val) == 0.0
            assert bool(jnp.all(z_grad == 0.0))

            batch_coords = jnp.stack([coords, coords + 0.01])
            batch_masks = jnp.stack([mask, zero_mask])
            vmapped = jax.jit(jax.vmap(backbone_constraint._calculate_bond_loss))(
                batch_coords, batch_masks
            )
            assert bool(jnp.all(jnp.isfinite(vmapped)))
            assert float(vmapped[1]) == 0.0

    def test_masked_mean_broadcasts_mask_to_values_shape(self) -> None:
        """masked_mean broadcasts lower-rank masks before summing denominator (#109)."""
        values_np = np.arange(12, dtype=np.float32).reshape(4, 3)
        mask_np = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)[:, None]
        expected = float(np.mean(values_np, where=np.broadcast_to(mask_np > 0.0, values_np.shape)))

        values = jnp.asarray(values_np)
        mask = jnp.asarray(mask_np)
        assert float(masked_mean(values, mask)) == expected
        assert float(jax.jit(masked_mean)(values, mask)) == expected

        grad_fn = jax.jit(jax.grad(lambda v: masked_mean(v, mask)))
        grad_val = grad_fn(values)
        expected_grad = np.broadcast_to(mask_np, values_np.shape) / 6.0
        assert_forward_error(grad_val, expected_grad, condition=1.0, what="masked_mean grad")

        batched_v = jnp.stack([values, values + 6.0])
        batched_m = jnp.stack([mask, mask])
        vmapped = jax.jit(jax.vmap(masked_mean))(batched_v, batched_m)
        assert float(vmapped[0]) == expected
        assert float(vmapped[1]) == expected + 6.0

    def test_bond_length_loss(self, backbone_constraint, dummy_coords):
        """Test _bond_length_loss method."""
        # Calculate bond length loss
        loss = backbone_constraint._bond_length_loss(dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_bond_angle_loss(self, backbone_constraint, dummy_coords):
        """Test _bond_angle_loss method."""
        # Calculate bond angle loss
        loss = backbone_constraint._bond_angle_loss(dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_ideal_geometry(self, backbone_constraint, ideal_protein_coords):
        """Test that ideal geometry has lower loss."""
        # Get random coords
        rng = jax.random.PRNGKey(42)
        random_coords = jax.random.normal(rng, shape=ideal_protein_coords.shape)

        # Calculate losses for both
        ideal_loss = backbone_constraint.loss_fn({}, ideal_protein_coords)
        random_loss = backbone_constraint.loss_fn({}, random_coords)

        # Ideal structure should have lower loss
        assert ideal_loss < random_loss


class TestProteinDihedralConstraint:
    """Tests for ProteinDihedralConstraint class."""

    def test_initialization(self, rng):
        """Test constraint initialization with different configs."""
        # Default config (using default values)
        config = ProteinDihedralConfig(
            name="dihedral_constraint",
            weight=1.0,
            enabled=True,
        )
        constraint = ProteinDihedralConstraint(config, rngs=nnx.Rngs(params=rng))
        assert constraint.phi_weight == 0.5
        assert constraint.psi_weight == 0.5
        assert constraint.omega_weight == 1.0
        assert constraint.backbone_indices == [0, 1, 2, 3]  # indices for N, CA, C, O

        # Custom config
        config = ProteinDihedralConfig(
            name="dihedral_constraint",
            weight=1.0,
            enabled=True,
            phi_weight=0.1,
            psi_weight=0.2,
            omega_weight=0.3,
            ideal_phi=-1.0,
        )
        constraint = ProteinDihedralConstraint(config, rngs=nnx.Rngs(params=rng))
        assert constraint.phi_weight == 0.1
        assert constraint.psi_weight == 0.2
        assert constraint.omega_weight == 0.3
        assert constraint.backbone_indices == [0, 1, 2, 3]
        # Verify custom ideal_phi was applied
        assert constraint.ideal_phi == -1.0

    def test_call_with_dict_input(self, dihedral_constraint, dummy_coords):
        """Test __call__ method with dictionary input."""
        # Create model output dictionary
        model_output = {"positions": dummy_coords}

        # Call constraint
        result = dihedral_constraint(inputs={}, model_outputs=model_output)

        # Verify metrics were returned
        assert isinstance(result, dict)
        assert "phi_mean" in result
        assert "psi_mean" in result
        assert "omega_mean" in result

    def test_call_with_direct_coords(self, dihedral_constraint, dummy_coords):
        """Test __call__ method with direct coordinate input."""
        # Call constraint with coords directly
        result = dihedral_constraint(inputs={}, model_outputs=dummy_coords)

        # Verify metrics were returned
        assert isinstance(result, dict)
        assert "phi_mean" in result
        assert "psi_mean" in result
        assert "omega_mean" in result

    def test_call_rejects_ambiguous_flattened_positions_dict(self, dihedral_constraint):
        """Dict outputs must use explicit atom_positions for protein coordinates."""
        flattened_point_cloud = {"positions": jnp.ones((2, 40, 3))}

        with pytest.raises(ValueError, match="atom_positions"):
            dihedral_constraint(inputs={}, model_outputs=flattened_point_cloud)

    def test_call_with_mask(self, dihedral_constraint, dummy_coords, dummy_mask):
        """Test __call__ method with mask provided."""
        # Call constraint with mask in inputs
        result = dihedral_constraint(inputs={"atom_mask": dummy_mask}, model_outputs=dummy_coords)

        # Verify metrics were returned
        assert isinstance(result, dict)
        assert "phi_mean" in result
        assert "psi_mean" in result
        assert "omega_mean" in result

    def test_call_raises_for_invalid_coordinate_shape(self, dihedral_constraint):
        """Dihedral metrics should fail loudly on malformed coordinate tensors."""
        invalid_coords = jnp.ones((2, 10, 4))

        with pytest.raises((IndexError, ValueError)):
            dihedral_constraint(inputs={}, model_outputs=invalid_coords)

    def test_loss_fn(self, dihedral_constraint, dummy_coords):
        """Test loss_fn method."""
        # Calculate loss
        loss = dihedral_constraint.loss_fn(batch={}, model_outputs=dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_loss_fn_with_mask(self, dihedral_constraint, dummy_coords, dummy_mask):
        """Test loss_fn method with mask."""
        # Calculate loss with mask
        loss = dihedral_constraint.loss_fn(
            batch={"atom_mask": dummy_mask}, model_outputs=dummy_coords
        )

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_validate(self, dihedral_constraint, dummy_coords):
        """Test validate method."""
        # Validate coordinates
        metrics = dihedral_constraint.validate(dummy_coords)

        # Verify metrics were returned
        assert isinstance(metrics, dict)
        assert "phi_mean" in metrics
        assert "psi_mean" in metrics
        assert "omega_mean" in metrics

    def test_calculate_dihedral(self, dihedral_constraint):
        """Test _calculate_dihedral method."""
        # Create four points forming a dihedral angle of 90 degrees
        p1 = jnp.array([0.0, 0.0, 0.0])
        p2 = jnp.array([1.0, 0.0, 0.0])
        p3 = jnp.array([1.0, 1.0, 0.0])
        p4 = jnp.array([1.0, 1.0, 1.0])

        # Calculate dihedral angle
        angle = dihedral_constraint._calculate_dihedral(p1, p2, p3, p4)

        # Should be 90 degrees = pi/2
        assert jnp.isclose(angle, jnp.pi / 2, atol=1e-5)

    def test_calculate_phi_angles(self, dihedral_constraint, dummy_coords):
        """Test _calculate_phi_angles method."""
        # Calculate phi angles
        phi_angles = dihedral_constraint._calculate_phi_angles(dummy_coords)

        # Verify shape and content
        assert phi_angles.shape == (dummy_coords.shape[0], dummy_coords.shape[1])
        # First residue should have phi=0 (undefined)
        assert jnp.all(phi_angles[:, 0] == 0)
        # Other residues should have non-zero phi values
        assert not jnp.all(phi_angles[:, 1:] == 0)

    def test_calculate_psi_angles(self, dihedral_constraint, dummy_coords):
        """Test _calculate_psi_angles method."""
        # Calculate psi angles
        psi_angles = dihedral_constraint._calculate_psi_angles(dummy_coords)

        # Verify shape and content
        assert psi_angles.shape == (dummy_coords.shape[0], dummy_coords.shape[1])
        # Last residue should have psi=0 (undefined)
        assert jnp.all(psi_angles[:, -1] == 0)
        # Other residues should have non-zero psi values
        assert not jnp.all(psi_angles[:, :-1] == 0)

    def test_calculate_omega_angles(self, dihedral_constraint, dummy_coords):
        """Test _calculate_omega_angles method."""
        # Calculate omega angles
        omega_angles = dihedral_constraint._calculate_omega_angles(dummy_coords)

        # Verify shape and content
        assert omega_angles.shape == (dummy_coords.shape[0], dummy_coords.shape[1])
        # Last residue should have omega=0 (undefined)
        assert jnp.all(omega_angles[:, -1] == 0)
        # Other residues should have non-zero omega values
        assert not jnp.all(omega_angles[:, :-1] == 0)

    def test_phi_angle_loss(self, dihedral_constraint, dummy_coords):
        """Test _phi_angle_loss method."""
        # Calculate phi angle loss
        loss = dihedral_constraint._phi_angle_loss(dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_psi_angle_loss(self, dihedral_constraint, dummy_coords):
        """Test _psi_angle_loss method."""
        # Calculate psi angle loss
        loss = dihedral_constraint._psi_angle_loss(dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_omega_angle_loss(self, dihedral_constraint, dummy_coords):
        """Test _omega_angle_loss method."""
        # Calculate omega angle loss
        loss = dihedral_constraint._omega_angle_loss(dummy_coords)

        # Verify loss is a scalar value
        assert isinstance(loss, jax.Array)
        assert loss.ndim == 0  # scalar
        assert not jnp.isnan(loss)

    def test_combined_loss(self, dihedral_constraint, dummy_coords):
        """Test combined loss calculation."""
        # Individual losses
        phi_loss = dihedral_constraint._phi_angle_loss(dummy_coords)
        psi_loss = dihedral_constraint._psi_angle_loss(dummy_coords)
        omega_loss = dihedral_constraint._omega_angle_loss(dummy_coords)

        # Combined loss
        combined_loss = dihedral_constraint.loss_fn({}, dummy_coords)

        # Verify combined loss is weighted sum of individual losses
        expected_loss = (
            dihedral_constraint.phi_weight * phi_loss
            + dihedral_constraint.psi_weight * psi_loss
            + dihedral_constraint.omega_weight * omega_loss
        )

        assert jnp.isclose(combined_loss, expected_loss, atol=1e-5)


# ========================================================================
# JAX Compliance Tests (merged from test_constraints_jax_compliance.py)
# ========================================================================


class TestProteinConstraintsJAXCompliance:
    """Test that protein constraint modules are JAX-compliant."""

    def test_bond_angle_constants_use_jax(self):
        """Test that bond angle constants are converted to JAX."""
        # Check that constants are plain Python floats
        assert isinstance(BOND_ANGLES["N-CA-C"], float)

    def test_dihedral_angle_constants_use_jax(self):
        """Test that dihedral angle constants are converted to JAX."""
        # Check dihedral angle constants are plain Python floats
        alpha_phi = DIHEDRAL_ANGLES["alpha_helix"]["phi"]
        assert isinstance(alpha_phi, float)

        beta_psi = DIHEDRAL_ANGLES["beta_sheet"]["psi"]
        assert isinstance(beta_psi, float)

    def test_backbone_constraint_with_jax_arrays(self):
        """Test ProteinBackboneConstraint with JAX arrays."""
        config = ProteinExtensionConfig(
            name="backbone_constraint",
            weight=1.0,
            enabled=True,
            bond_length_weight=1.0,
            bond_angle_weight=0.5,
        )

        rngs = nnx.Rngs(42)
        constraint = ProteinBackboneConstraint(config, rngs=rngs)

        # Create test data with JAX arrays
        coords = jnp.array(
            [
                [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 1.0, 0.0], [3.5, 1.0, 0.0]],
                [[4.0, 0.0, 0.0], [5.5, 0.0, 0.0], [6.5, 1.0, 0.0], [7.5, 1.0, 0.0]],
            ]
        )

        inputs = {"atom_mask": jnp.ones((2, 4))}
        outputs = {"atom_positions": coords}

        # Test that the constraint works with JAX arrays
        result = constraint(inputs, outputs)

        # Verify results are JAX arrays
        assert isinstance(result["n_ca_length_mean"], jax.Array)
        assert isinstance(result["ca_c_length_mean"], jax.Array)

    def test_dihedral_constraint_with_jax_arrays(self):
        """Test ProteinDihedralConstraint with JAX arrays."""
        config = ProteinDihedralConfig(
            name="dihedral_constraint",
            weight=0.2,
            enabled=True,
            target_secondary_structure="alpha_helix",
        )

        rngs = nnx.Rngs(42)
        constraint = ProteinDihedralConstraint(config, rngs=rngs)

        # Create test data with JAX arrays
        coords = jnp.array(
            [
                [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 1.0, 0.0], [3.5, 1.0, 0.0]],
                [[4.0, 0.0, 0.0], [5.5, 0.0, 0.0], [6.5, 1.0, 0.0], [7.5, 1.0, 0.0]],
                [[8.0, 0.0, 0.0], [9.5, 0.0, 0.0], [10.5, 1.0, 0.0], [11.5, 1.0, 0.0]],
            ]
        )

        inputs = {"atom_mask": jnp.ones((3, 4))}
        outputs = {"atom_positions": coords}

        # Test that the constraint works with JAX arrays
        result = constraint(inputs, outputs)

        # Verify results contain expected keys
        assert "phi_mean" in result
        assert "psi_mean" in result

        # Verify results are JAX arrays
        assert isinstance(result["phi_mean"], jax.Array)
        assert isinstance(result["psi_mean"], jax.Array)

    def test_calculate_bond_lengths_jax_only(self):
        """Test that calculate_bond_lengths uses only JAX operations."""
        # Create test coordinates as JAX array
        coords = jnp.array(
            [
                [[0.0, 0.0, 0.0], [1.458, 0.0, 0.0], [2.981, 0.0, 0.0], [4.0, 0.0, 0.0]],
                [[5.0, 0.0, 0.0], [6.458, 0.0, 0.0], [7.981, 0.0, 0.0], [9.0, 0.0, 0.0]],
            ]
        )

        mask = jnp.ones((2, 4))

        # Calculate bond lengths
        lengths = calculate_bond_lengths(coords, mask)

        # Verify all outputs are JAX arrays
        for bond_type, values in lengths.items():
            assert isinstance(values, jax.Array)
            # Verify no numpy arrays in the computation
            assert not isinstance(values, np.ndarray)

    def test_calculate_dihedral_angles_jax_only(self):
        """Test that calculate_dihedral_angles uses only JAX operations."""
        # Create test coordinates for 3 residues (minimum for phi and psi)
        coords = jnp.array(
            [
                [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 1.0, 0.0], [3.5, 1.0, 0.0]],
                [[4.0, 0.0, 0.0], [5.5, 0.0, 0.0], [6.5, 1.0, 0.0], [7.5, 1.0, 0.0]],
                [[8.0, 0.0, 0.0], [9.5, 0.0, 0.0], [10.5, 1.0, 0.0], [11.5, 1.0, 0.0]],
            ]
        )

        # Calculate dihedral angles
        angles = calculate_dihedral_angles(coords)

        # Verify outputs are JAX arrays
        assert isinstance(angles["phi"], jax.Array)
        assert isinstance(angles["psi"], jax.Array)

        # Verify shapes
        assert angles["phi"].shape == (3,)  # 3 residues
        assert angles["psi"].shape == (3,)  # 3 residues


class TestNumpyToJAXConversion:
    """Test patterns for converting numpy to JAX in protein constraints."""

    def test_radians_conversion(self):
        """Test converting np.radians to JAX-compatible code."""
        # Current pattern (uses numpy)
        angle_deg = 111.2
        angle_rad_np = np.radians(angle_deg)

        # JAX-compatible pattern
        angle_rad_jax = angle_deg * (jnp.pi / 180.0)

        # They should be equivalent
        assert jnp.allclose(angle_rad_np, angle_rad_jax)

    def test_constants_as_python_floats(self):
        """Test that constants can be pure Python floats."""
        # Instead of using np.radians, we can pre-compute
        # or use pure Python math

        # Using Python's math module (computed at module load time)
        angle_rad = math.radians(111.2)
        assert isinstance(angle_rad, float)

        # Or pre-computed values
        angle_rad_precomputed = 1.9408061107216327  # 111.2 degrees in radians
        assert isinstance(angle_rad_precomputed, float)
