"""Tests for ProteinPointCloudModel."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from jax.test_util import check_grads
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    ProteinDihedralConfig,
    ProteinExtensionConfig,
    ProteinExtensionsConfig,
    ProteinPointCloudConfig,
)
from artifex.generative_models.core.configuration.geometric_config import (
    PointCloudNetworkConfig,
)
from artifex.generative_models.extensions.base import BoxConstraintExtension, Extension
from artifex.generative_models.modalities.protein.losses import (
    create_protein_structure_loss,
)
from artifex.generative_models.models.geometric.protein_point_cloud import (
    ProteinPointCloudModel,
)


@pytest.fixture
def model_config():
    """Fixture for model configuration."""
    network = PointCloudNetworkConfig(
        name="protein_pc_network",
        hidden_dims=(32,),
        embed_dim=32,  # Must be divisible by num_heads
        num_heads=4,
        num_layers=2,
        use_positional_encoding=True,
        activation="relu",
        dropout_rate=0.1,
    )
    extensions = ProteinExtensionsConfig(
        name="protein_extensions",
        backbone=ProteinExtensionConfig(
            name="backbone",
            weight=1.0,
            bond_length_weight=1.0,
            bond_angle_weight=0.5,
        ),
        dihedral=ProteinDihedralConfig(
            name="dihedral",
            weight=0.3,
        ),
    )
    return ProteinPointCloudConfig(
        name="protein_point_cloud",
        network=network,
        num_points=32,  # 8 residues * 4 atoms
        point_dim=3,
        num_residues=8,
        num_atoms_per_residue=4,
        backbone_indices=(0, 1, 2, 3),
        extensions=extensions,
    )


@pytest.fixture
def protein_data():
    """Fixture for synthetic protein data."""
    batch_size = 2
    num_residues = 8
    num_atoms = 4

    # Use jax random for consistency
    key = jax.random.PRNGKey(42)
    pos_key, mask_key, aa_key = jax.random.split(key, 3)

    # Generate random positions
    shape = (batch_size, num_residues, num_atoms, 3)
    positions = jax.random.normal(pos_key, shape=shape)

    # All atoms are valid
    atom_mask = jnp.ones((batch_size, num_residues, num_atoms))

    # Random amino acid types (0-19 for 20 standard amino acids)
    aatype = jax.random.randint(aa_key, shape=(batch_size, num_residues), minval=0, maxval=20)

    return {
        "atom_positions": positions,
        "atom_mask": atom_mask,
        "aatype": aatype,
    }


def test_protein_point_cloud_init(model_config):
    """Test model initialization."""
    # Create RNG keys for initialization
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    # Initialize model
    model = ProteinPointCloudModel(model_config, rngs=rngs)

    # Verify attributes were set correctly
    assert model.num_residues == model_config.num_residues
    assert model.num_atoms == model_config.num_atoms_per_residue
    assert tuple(model.backbone_indices) == model_config.backbone_indices

    # Verify the num_points was set to match the protein dimensions
    expected_points = model_config.num_residues * model_config.num_atoms_per_residue
    assert model.num_points == expected_points

    # Check that constraints were created
    assert set(model.extensions) == {"backbone", "dihedral"}
    assert not nnx.find_duplicates(model, only=Extension)


def test_protein_point_cloud_config_rejects_non_bundle_extensions():
    """Protein point-cloud models should use the canonical protein extension bundle."""
    network = PointCloudNetworkConfig(
        name="protein_pc_network",
        hidden_dims=(32,),
        embed_dim=32,
        num_heads=4,
        num_layers=2,
        use_positional_encoding=True,
        activation="relu",
        dropout_rate=0.1,
    )

    with pytest.raises(TypeError, match="ProteinExtensionsConfig"):
        ProteinPointCloudConfig(
            name="protein_point_cloud",
            network=network,
            num_points=32,
            point_dim=3,
            num_residues=8,
            num_atoms_per_residue=4,
            backbone_indices=(0, 1, 2, 3),
            extensions="invalid",
        )


def test_protein_point_cloud_call(model_config, protein_data):
    """Test forward pass through the model."""
    # Create RNG keys
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    # Initialize model
    model = ProteinPointCloudModel(model_config, rngs=rngs)

    # Run forward pass in eval mode to avoid dropout
    model.eval()
    outputs = model(protein_data)

    # Check that outputs have the expected structure
    assert "positions" in outputs
    assert "atom_positions" in outputs
    assert "embeddings" in outputs

    # Check shapes
    batch_size = protein_data["atom_positions"].shape[0]
    expected_shape = (batch_size, model.num_residues, model.num_atoms, 3)
    assert outputs["positions"].shape == expected_shape
    assert outputs["atom_positions"].shape == expected_shape
    assert jnp.allclose(outputs["positions"], outputs["atom_positions"])

    # Check that extension outputs are included
    assert "extension_outputs" in outputs


def test_protein_point_cloud_sample(model_config):
    """Test sampling from the model."""
    # Create RNG keys
    key = jax.random.PRNGKey(0)
    key, dropout_key, sample_key = jax.random.split(key, 3)
    # Include params and sample keys for complete RNG setup
    rngs = nnx.Rngs(params=key, dropout=dropout_key, sample=sample_key)

    # Initialize model
    model = ProteinPointCloudModel(model_config, rngs=rngs)

    # Test sample method
    n_samples = 3
    samples = model.sample(n_samples=n_samples, rngs=rngs)

    # Check shape
    assert samples.shape == (n_samples, model.num_residues, model.num_atoms, 3)

    # Test with a different RNG key to ensure it's used
    new_key = jax.random.PRNGKey(42)
    # Include both params and sample in the new RNG
    new_rngs = nnx.Rngs(params=new_key, sample=new_key)

    # Sample again with new RNG
    new_samples = model.sample(n_samples=n_samples, rngs=new_rngs)

    # Verify different samples are generated with different keys
    assert not jnp.allclose(samples, new_samples)


def test_protein_point_cloud_generate(model_config):
    """Test the generate method, which should be an alias for sample."""
    # Create RNG keys
    key = jax.random.PRNGKey(0)
    key, dropout_key, generate_key = jax.random.split(key, 3)
    # Include params key for the model to use
    rngs = nnx.Rngs(params=key, dropout=dropout_key, sample=generate_key)

    # Initialize model
    model = ProteinPointCloudModel(model_config, rngs=rngs)

    # Test generate method
    batch_size = 4
    generated = model.generate(batch_size=batch_size, rngs=rngs)

    # Check shape
    assert generated.shape == (batch_size, model.num_residues, model.num_atoms, 3)

    # Verify generate method's output shape matches sample method's output shape
    # with the same batch size
    gen_batch_size = 2
    gen_output = model.generate(batch_size=gen_batch_size, rngs=rngs)
    sample_output = model.sample(n_samples=gen_batch_size, rngs=rngs)

    # Verify both outputs have the same shape
    assert gen_output.shape == sample_output.shape

    # Verify shape matches expectations
    expected_shape = (gen_batch_size, model.num_residues, model.num_atoms, 3)
    assert gen_output.shape == expected_shape
    assert sample_output.shape == expected_shape


def test_amino_acid_encoding(model_config):
    """Test the amino acid encoding functionality."""
    # Create RNG keys
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    # Initialize model
    model = ProteinPointCloudModel(model_config, rngs=rngs)

    # Create mock amino acid data
    batch_size = 2
    aatype = jax.random.randint(key, shape=(batch_size, model.num_residues), minval=0, maxval=20)

    # Encode amino acids
    encoded = model._encode_aatype(aatype)

    # Check shape
    assert encoded.shape == (batch_size, model.num_residues, model.embed_dim)

    # Feed amino acid data through the model
    inputs = {"aatype": aatype}
    model.eval()
    outputs = model(inputs)

    # Verify output structure includes positions
    assert "positions" in outputs
    # Get actual batch size from outputs
    actual_batch_size = outputs["positions"].shape[0]
    shape = (actual_batch_size, model.num_residues, model.num_atoms, 3)
    assert outputs["positions"].shape == shape
    assert outputs["atom_positions"].shape == shape


def test_loss_function(model_config, protein_data):
    """Test the loss function."""
    # Create RNG keys
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    # Initialize model
    model = ProteinPointCloudModel(model_config, rngs=rngs)

    # Get outputs
    model.eval()
    outputs = model(protein_data)
    loss_dict = model.loss_fn(protein_data, outputs)

    # Verify loss structure
    assert "mse_loss" in loss_dict
    assert "total_loss" in loss_dict

    # Check if constraints are included in the loss
    assert "backbone" in loss_dict
    assert "dihedral" in loss_dict


def test_structure_loss_accepts_protein_point_cloud_outputs(model_config, protein_data):
    """Protein structure losses should work directly with model outputs."""
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    model = ProteinPointCloudModel(model_config, rngs=rngs)
    model.eval()
    outputs = model(protein_data)

    loss_fn = create_protein_structure_loss(
        rmsd_weight=1.0,
        backbone_weight=0.5,
        dihedral_weight=0.3,
    )

    losses = loss_fn(protein_data, outputs)

    assert set(losses) == {"total_loss", "rmsd_loss", "backbone_loss", "dihedral_loss"}
    for value in losses.values():
        assert jnp.isfinite(value)


def test_loss_function_does_not_swallow_extension_errors(model_config, protein_data, monkeypatch):
    """Extension failures should fail the loss calculation instead of fabricating zeros."""
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    model = ProteinPointCloudModel(model_config, rngs=rngs)
    model.eval()
    outputs = model(protein_data)

    def fail_loss_fn(*args, **kwargs):
        raise RuntimeError("extension failure")

    monkeypatch.setattr(model.extensions["backbone"], "loss_fn", fail_loss_fn)

    with pytest.raises(RuntimeError, match="extension failure"):
        model.loss_fn(protein_data, outputs)


def test_loss_function_passes_protein_shaped_tensors_to_extensions(
    model_config, protein_data, monkeypatch
):
    """Protein extensions must receive residue/atom-shaped coordinates, not flattened clouds."""
    key = jax.random.PRNGKey(0)
    key, dropout_key = jax.random.split(key)
    rngs = nnx.Rngs(params=key, dropout=dropout_key)

    model = ProteinPointCloudModel(model_config, rngs=rngs)
    model.eval()
    outputs = model(protein_data)

    def assert_shape(batch, model_outputs, **kwargs):
        del kwargs
        assert batch["atom_positions"].ndim == 4
        assert model_outputs["atom_positions"].ndim == 4
        return jnp.array(0.0)

    monkeypatch.setattr(model.extensions["backbone"], "loss_fn", assert_shape)

    loss_dict = model.loss_fn(protein_data, outputs)
    assert jnp.isfinite(loss_dict["total_loss"])


def test_the_forward_pass_leaves_its_input_alone(model_config, protein_data):
    """The flattened positions, mask and features stay inside the model."""
    model = ProteinPointCloudModel(model_config, rngs=nnx.Rngs(params=0, dropout=1))
    model.eval()
    batch = dict(protein_data)

    model(batch)

    assert batch.keys() == protein_data.keys()
    assert all(batch[name] is protein_data[name] for name in batch)


def test_amino_acid_only_forward_preserves_batch_conditioning_and_protein_extensions(model_config):
    """Forward calls without ``atom_positions`` condition on ``aatype`` and pass 4D coordinates."""
    model = ProteinPointCloudModel(model_config, rngs=nnx.Rngs(params=0, dropout=1))
    model.eval()
    aa_zeros = jnp.zeros((2, model.num_residues), dtype=jnp.int32)
    aa_fives = jnp.full((2, model.num_residues), 5, dtype=jnp.int32)

    out_zeros = model({"aatype": aa_zeros})
    out_fives = model({"aatype": aa_fives})

    expected_shape = (2, model.num_residues, model.num_atoms, 3)
    assert out_zeros["positions"].shape == expected_shape
    assert out_zeros["atom_positions"].shape == expected_shape
    assert jnp.array_equal(out_zeros["positions"], out_zeros["atom_positions"])
    assert not jnp.allclose(out_zeros["positions"], out_fives["positions"])
    assert out_zeros["extension_outputs"]["backbone"]["distances"]["N-CA"].shape == (
        2,
        model.num_residues,
    )
    assert out_zeros["extension_outputs"]["dihedral"]["dihedrals"]["phi"].shape == (
        2,
        model.num_residues,
    )

    out_none = model(None)
    assert out_none["atom_positions"].shape == (1, model.num_residues, model.num_atoms, 3)
    assert out_none["extension_outputs"]["backbone"]["distances"]["N-CA"].shape == (
        1,
        model.num_residues,
    )

    out_flat = model(jnp.ones((3, model.num_points, 3)))
    assert out_flat["atom_positions"].shape == (3, model.num_residues, model.num_atoms, 3)
    assert out_flat["extension_outputs"]["backbone"]["distances"]["N-CA"].shape == (
        3,
        model.num_residues,
    )

    # Verify forward- and reverse-mode gradients of aa_proj, coord_proj, and
    # transformer_blocks through aatype-only forward + loss_fn against float64
    # central finite differences (excluding pos_embedding, a pre-existing XFAIL).
    with jax.enable_x64(True):
        smooth_network = PointCloudNetworkConfig(
            name="smooth_protein_pc_network",
            hidden_dims=(16,),
            embed_dim=16,
            num_heads=2,
            num_layers=1,
            use_positional_encoding=True,
            activation="gelu",
            dropout_rate=0.0,
        )
        smooth_config = ProteinPointCloudConfig(
            name="smooth_protein_pc",
            network=smooth_network,
            num_points=model_config.num_points,
            point_dim=3,
            num_residues=model_config.num_residues,
            num_atoms_per_residue=model_config.num_atoms_per_residue,
            backbone_indices=model_config.backbone_indices,
            extensions=model_config.extensions,
            dropout_rate=0.0,
        )
        smooth_model = ProteinPointCloudModel(smooth_config, rngs=nnx.Rngs(params=0, dropout=1))
        smooth_model.eval()
        aa_input = jax.random.randint(jax.random.PRNGKey(3), (2, smooth_model.num_residues), 0, 20)
        _ = smooth_model({"aatype": aa_input})
        graphdef, params, rest = nnx.split(smooth_model, nnx.Param, ..., graph=False)
        params64 = jax.tree.map(lambda a: a.astype(jnp.float64), params)
        rest64 = jax.tree.map(
            lambda a: (
                a.astype(jnp.float64)
                if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating)
                else a
            ),
            rest,
        )
        target64 = jax.random.normal(
            jax.random.PRNGKey(4),
            (2, smooth_model.num_residues, smooth_model.num_atoms, 3),
            dtype=jnp.float64,
        )
        loss_batch = {
            "atom_positions": target64,
            "atom_mask": jnp.ones(
                (2, smooth_model.num_residues, smooth_model.num_atoms), dtype=jnp.float64
            ),
        }

        def total_loss(p):
            mod = nnx.merge(graphdef, p, rest64)
            return mod.loss_fn(loss_batch, mod({"aatype": aa_input}))["total_loss"]

        grads = jax.grad(total_loss)(params64)
        assert float(jnp.linalg.norm(grads["aa_proj"]["kernel"][...])) > 0.0
        assert float(jnp.linalg.norm(grads["aa_proj"]["bias"][...])) > 0.0
        assert float(jnp.linalg.norm(grads["coord_proj"]["kernel"][...])) > 0.0
        tb_grad_norm = float(
            jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(grads["transformer_blocks"])))
        )
        assert tb_grad_norm > 0.0

        present_aa = {int(v) for v in aa_input.ravel()}
        absent_aa = sorted(set(range(20)) - present_aa)
        assert absent_aa
        aa_kernel_grad = grads["aa_proj"]["kernel"][...]
        for idx in absent_aa:
            assert bool(jnp.all(aa_kernel_grad[idx] == 0.0))

        for group, seed in (("aa_proj", 11), ("coord_proj", 13), ("transformer_blocks", 17)):
            group_leaves = jax.tree.leaves(params64[group])
            keys = jax.random.split(jax.random.PRNGKey(seed), len(group_leaves))
            raw_dir = [
                jax.random.normal(k, leaf.shape, dtype=jnp.float64)
                for k, leaf in zip(keys, group_leaves)
            ]
            dir_norm = jnp.sqrt(sum(jnp.sum(x * x) for x in raw_dir))
            direction = jax.tree.map(jnp.zeros_like, params64)
            direction[group] = jax.tree.unflatten(
                jax.tree.structure(params64[group]),
                [x / dir_norm for x in raw_dir],
            )
            dir_deriv = float(
                sum(
                    jnp.sum(g * d)
                    for g, d in zip(jax.tree.leaves(grads), jax.tree.leaves(direction))
                )
            )
            assert abs(dir_deriv) > 1e-2
            check_grads(
                jax.jit(
                    lambda step, d=direction: total_loss(
                        jax.tree.map(lambda p, u: p + step * u, params64, d)
                    )
                ),
                (jnp.zeros((), jnp.float64),),
                order=1,
                modes=("fwd", "rev"),
                eps=1e-6,
                rtol=1e-7,
                atol=1e-7,
            )


def test_protein_point_cloud_projecting_extension_syncs_4d_positions_and_atom_positions(
    model_config, rngs
):
    """Projecting ``positions`` on ProteinPointCloudModel syncs 4D views for downstream extensions."""
    bound = 0.5
    model = ProteinPointCloudModel(model_config, rngs=rngs)
    model.eval()
    box = BoxConstraintExtension(
        BoxConstraintConfig(
            name="box",
            value_key="positions",
            projection_enabled=True,
            lower=-bound,
            upper=bound,
        ),
        rngs=rngs,
    )
    # Place the projecting box constraint ahead of protein extensions.
    model.extensions = nnx.Dict({"box": box, **dict(model.extensions.items())})

    aa = jax.random.randint(jax.random.PRNGKey(5), (2, model.num_residues), 0, 20)
    outputs = model({"aatype": aa})

    raw_coords = model.coord_proj(outputs["embeddings"])
    assert int(jnp.sum(jnp.abs(raw_coords) > bound)) > 0

    expected_shape = (2, model.num_residues, model.num_atoms, 3)
    assert outputs["atom_positions"].shape == expected_shape
    assert outputs["positions"].shape == expected_shape
    # Pure assignment (results["positions"] = results["atom_positions"]), zero arithmetic.
    assert jnp.array_equal(outputs["positions"], outputs["atom_positions"])
    assert float(jnp.max(jnp.abs(outputs["atom_positions"]))) <= bound

    # Downstream backbone distances match the projected 4D atom_positions (not unprojected coords).
    def pair_distance(pair: jax.Array) -> jax.Array:
        return jnp.linalg.norm(pair[..., 1, :] - pair[..., 0, :], axis=-1)

    actual_n_ca = outputs["extension_outputs"]["backbone"]["distances"]["N-CA"]
    with jax.enable_x64(True):
        n_ca_pairs64 = outputs["atom_positions"][:, :, :2, :].astype(jnp.float64)
        expected_n_ca = pair_distance(n_ca_pairs64)
        # Box projection can clamp both N and CA to the same corner (zero distance,
        # where Euclidean norm has an undefined Jacobian); check exact zero there and
        # the conditioned forward error on all non-coincident pairs.
        nonzero = expected_n_ca > 0
        assert int(jnp.sum(nonzero)) > 0
        dist_condition = mixed_condition_number(pair_distance, n_ca_pairs64[nonzero])

    if bool(jnp.any(~nonzero)):
        assert jnp.all(actual_n_ca[~nonzero] == 0.0)
    assert_forward_error(
        actual_n_ca[nonzero],
        expected_n_ca[nonzero],
        condition=dist_condition,
        what="downstream backbone N-CA distances from projected 4D atom_positions",
    )
