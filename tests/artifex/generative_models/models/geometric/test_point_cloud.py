"""Tests for the PointCloudModel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    ExtensionConfig,
    PointCloudConfig,
    PointCloudNetworkConfig,
)
from artifex.generative_models.extensions.base import (
    BoxConstraintExtension,
    ConstraintExtension,
    Extension,
    ModelExtension,
)
from artifex.generative_models.models.geometric import PointCloudModel


@pytest.fixture
def point_cloud_config():
    """Create a configuration for testing PointCloudModel."""
    network_config = PointCloudNetworkConfig(
        name="test_point_cloud_network",
        hidden_dims=(64, 64),
        activation="relu",
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        dropout_rate=0.1,
    )
    return PointCloudConfig(
        name="test_point_cloud",
        num_points=128,
        network=network_config,
    )


@pytest.fixture
def point_cloud_model(point_cloud_config):
    """Create a PointCloudModel instance for testing."""
    rngs = nnx.Rngs(params=jax.random.key(0), dropout=jax.random.key(1))
    return PointCloudModel(point_cloud_config, rngs=rngs)


class TestPointCloudModel:
    """Tests for the PointCloudModel class."""

    def test_init(self, point_cloud_model, point_cloud_config):
        """Test that a PointCloudModel can be initialized."""
        assert isinstance(point_cloud_model, PointCloudModel)
        assert point_cloud_model.embed_dim == point_cloud_config.network.embed_dim
        assert point_cloud_model.num_points == point_cloud_config.num_points

    def test_call(self, point_cloud_model):
        """Test the forward pass of a PointCloudModel."""
        batch_size = 2
        input_dim = 3  # 3D coordinates

        # Create input point cloud
        x = jnp.ones((batch_size, point_cloud_model.num_points, input_dim))

        # Run forward pass
        outputs = point_cloud_model(x)

        # Check output shape matches input shape for coordinates
        assert outputs["positions"].shape == x.shape
        assert "embeddings" in outputs
        assert "extension_outputs" in outputs

    def test_generation_shapes(self, point_cloud_model):
        """Test shapes of generation outputs."""
        batch_size = 3

        # Call model's generation method
        generated = point_cloud_model.sample(
            n_samples=batch_size, rngs=nnx.Rngs(sample=jax.random.key(2))
        )

        # Check shape
        assert generated.shape[0] == batch_size
        assert generated.shape[1] == point_cloud_model.num_points
        assert generated.shape[2] == 3  # 3D coordinates

    def test_with_deterministic(self, point_cloud_model):
        """Test model in eval mode."""
        batch_size = 2
        input_dim = 3

        # Create input point cloud
        x = jnp.ones((batch_size, point_cloud_model.num_points, input_dim))

        # Run in eval mode (for inference)
        point_cloud_model.eval()
        outputs1 = point_cloud_model(x)
        outputs2 = point_cloud_model(x)

        # Check shape
        assert outputs1["positions"].shape == x.shape

        # Deterministic runs should be identical
        assert jnp.allclose(outputs1["positions"], outputs2["positions"])

    def test_with_rngs(self, point_cloud_model):
        """Test model with explicit RNGs."""
        batch_size = 2
        input_dim = 3

        # Create input point cloud
        x = jnp.ones((batch_size, point_cloud_model.num_points, input_dim))

        # Run without rngs parameter (removed in refactoring)
        outputs = point_cloud_model(x)

        # Check shape
        assert outputs["positions"].shape == x.shape

    def test_generate_rejects_dead_temperature_knob(self, point_cloud_model):
        """The retained point-cloud surface should reject unsupported generation kwargs."""
        with pytest.raises(TypeError):
            point_cloud_model.generate(
                n_samples=2,
                rngs=nnx.Rngs(sample=jax.random.key(3)),
                temperature=0.8,
            )

    def test_get_loss_fn_uses_generic_total_loss_contract(self, point_cloud_model):
        """Point-cloud runtime loss should stay on the generic reconstruction contract."""
        batch_size = 2
        target = jnp.zeros((batch_size, point_cloud_model.num_points, 3))
        point_cloud_model.eval()
        outputs = point_cloud_model(jnp.ones_like(target))

        losses = point_cloud_model.get_loss_fn()({"target": target}, outputs)

        assert set(losses) == {"total_loss", "mse_loss"}
        assert jnp.isfinite(losses["total_loss"])
        assert jnp.isfinite(losses["mse_loss"])
        assert jnp.allclose(losses["total_loss"], losses["mse_loss"])

    def test_only_model_extensions_run_in_the_forward_pass(self, point_cloud_config):
        """The model holds every extension and calls the model extensions."""

        class Called(ModelExtension):
            def __call__(self, *args, **kwargs):
                return {"called": jnp.array(True)}

        class Uncalled(Extension):
            def __call__(self, *args, **kwargs):
                raise AssertionError("not a model extension")

        model = PointCloudModel(
            point_cloud_config,
            extensions={
                "called": Called(ExtensionConfig(name="called")),
                "uncalled": Uncalled(ExtensionConfig(name="uncalled")),
            },
            rngs=nnx.Rngs(params=0, dropout=1),
        )

        outputs = model(jnp.ones((2, point_cloud_config.num_points, 3)))

        assert set(model.extensions) == {"called", "uncalled"}
        assert set(outputs["extension_outputs"]) == {"called"}

    @staticmethod
    def _small_protein_point_cloud_config() -> PointCloudConfig:
        network = PointCloudNetworkConfig(
            name="small_pc_network",
            hidden_dims=(16,),
            activation="relu",
            embed_dim=16,
            num_heads=2,
            num_layers=1,
            dropout_rate=0.0,
        )
        return PointCloudConfig(
            name="small_pc",
            num_points=8,
            network=network,
            dropout_rate=0.0,
        )

    def test_a_constraint_reads_the_same_outputs_in_the_forward_pass_and_the_loss(
        self, point_cloud_config
    ):
        """A constraint on ``positions`` projects the model's output and adds its loss."""
        bounds = {"lower": -0.1, "upper": 0.1}
        box = BoxConstraintConfig(
            name="box", value_key="positions", projection_enabled=True, **bounds
        )
        rngs = {"params": 0, "dropout": 1}
        plain = PointCloudModel(point_cloud_config, rngs=nnx.Rngs(**rngs))
        constrained = PointCloudModel(
            point_cloud_config,
            extensions={"box": BoxConstraintExtension(box)},
            rngs=nnx.Rngs(**rngs),
        )
        plain.eval()
        constrained.eval()
        points = jnp.ones((2, point_cloud_config.num_points, 3))

        free = plain(points)
        outputs = constrained(points)

        assert outputs["extension_outputs"]["box"]["violation_rate"] > 0
        assert jnp.array_equal(outputs["positions"], jnp.clip(free["positions"], -0.1, 0.1))
        loss_fn = constrained.get_loss_fn()
        assert loss_fn({"positions": points}, outputs)["box"] == 0
        assert loss_fn({"positions": points}, free)["box"] > 0

    def test_extensions_receive_output_dict_in_forward_and_loss(self, point_cloud_config):
        """Point-cloud extensions receive the output dict in both forward and loss calls."""

        class DictKeyExtension(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, kwargs
                assert isinstance(model_outputs, dict)
                return {
                    "positions_shape": jnp.array(model_outputs["positions"].shape),
                    "embeddings_shape": jnp.array(model_outputs["embeddings"].shape),
                }

            def loss_fn(self, batch, model_outputs, **kwargs):
                del batch, kwargs
                assert isinstance(model_outputs, dict)
                return jnp.mean(jnp.square(model_outputs["positions"]))

        model = PointCloudModel(
            point_cloud_config,
            extensions={"dict_ext": DictKeyExtension(ExtensionConfig(name="dict_ext"))},
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        model.eval()
        points = jnp.ones((2, point_cloud_config.num_points, 3))

        outputs = model(points)
        losses = model.get_loss_fn()({"positions": points}, outputs)

        assert jnp.array_equal(
            outputs["extension_outputs"]["dict_ext"]["positions_shape"],
            jnp.array(outputs["positions"].shape),
        )
        assert jnp.array_equal(
            outputs["extension_outputs"]["dict_ext"]["embeddings_shape"],
            jnp.array(outputs["embeddings"].shape),
        )
        assert jnp.isfinite(losses["dict_ext"])

    def test_position_projection_keeps_atom_positions_in_sync_for_chained_extensions(self):
        """Projecting ``positions`` updates ``atom_positions`` before the next extension runs."""

        class AtomPositionsReader(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, kwargs
                return {"max_abs_atom": jnp.max(jnp.abs(model_outputs["atom_positions"]))}

        config = self._small_protein_point_cloud_config()
        bound = 0.5
        box = BoxConstraintConfig(
            name="box",
            value_key="positions",
            projection_enabled=True,
            lower=-bound,
            upper=bound,
        )
        model = PointCloudModel(
            config,
            extensions={
                "box": BoxConstraintExtension(box),
                "reader": AtomPositionsReader(ExtensionConfig(name="reader")),
            },
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        model.eval()
        batch = {"atom_positions": jnp.ones((2, 2, 4, 3))}

        outputs = model(batch)
        raw_coords = model.coord_proj(outputs["embeddings"])
        assert int(jnp.sum(jnp.abs(raw_coords) > bound)) > 0
        assert int(jnp.sum(jnp.abs(raw_coords) < bound)) > 0

        assert float(jnp.max(jnp.abs(outputs["positions"]))) <= bound
        assert float(jnp.max(jnp.abs(outputs["atom_positions"]))) <= bound
        assert jnp.array_equal(
            outputs["positions"],
            outputs["atom_positions"].reshape(2, 8, 3),
        )
        assert float(outputs["extension_outputs"]["reader"]["max_abs_atom"]) <= bound

        counter = TraceCounter()

        @nnx.jit
        @counter.wrap
        def forward(module, inputs):
            return module(inputs)

        jit_outputs = forward(model, batch)
        assert counter.count == 1
        forward(model, batch)
        assert counter.count == 1

        # Check both eager and nnx.jit outputs against a float64 reference using the
        # full forward pass's Gohberg-Koltracht mixed condition number.
        with jax.enable_x64(True):
            graphdef, params, rest = nnx.split(model, nnx.Param, ..., graph=False)
            params64 = jax.tree.map(lambda a: a.astype(jnp.float64), params)
            rest64 = jax.tree.map(
                lambda a: (
                    a.astype(jnp.float64)
                    if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating)
                    else a
                ),
                rest,
            )
            atoms64 = batch["atom_positions"].astype(jnp.float64)

            def forward64(p, b_atoms):
                mod = nnx.merge(graphdef, p, rest64)
                return mod({"atom_positions": b_atoms})["atom_positions"]

            ref_atom_positions = forward64(params64, atoms64)
            fwd_condition = mixed_condition_number(forward64, params64, atoms64)

        assert_forward_error(
            outputs["atom_positions"],
            ref_atom_positions,
            condition=fwd_condition,
            what="eager projected atom_positions against float64 reference",
        )
        assert_forward_error(
            jit_outputs["atom_positions"],
            ref_atom_positions,
            condition=fwd_condition,
            what="nnx.jit projected atom_positions against float64 reference",
        )
        assert float(jit_outputs["extension_outputs"]["reader"]["max_abs_atom"]) <= bound

        # Verify gradients through projected atom_positions match both the positions
        # view and the closed-form analytical derivative of coord_proj.
        def loss_atom(module):
            return 0.5 * jnp.sum(jnp.square(module(batch)["atom_positions"]))

        def loss_pos(module):
            return 0.5 * jnp.sum(jnp.square(module(batch)["positions"]))

        loss_value, grads_atom = nnx.value_and_grad(loss_atom)(model)
        grads_pos = nnx.grad(loss_pos)(model)
        assert jnp.isfinite(loss_value)
        for g_atom, g_pos in zip(jax.tree.leaves(grads_atom), jax.tree.leaves(grads_pos)):
            if bool(jnp.all(g_pos == 0.0)):
                assert bool(jnp.all(g_atom == 0.0))
            else:
                # atom_positions is a pure reshape of positions (isometric view, condition=1.0).
                assert_forward_error(
                    g_atom,
                    g_pos,
                    condition=1.0,
                    what="projected atom_positions gradient against positions gradient",
                )

        def ref_coord_proj_grads(
            embeddings: jax.Array, raw: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            d_raw = jnp.where((raw > -bound) & (raw < bound), raw, 0.0)
            return jnp.einsum("bni,bnj->ij", embeddings, d_raw), jnp.sum(d_raw, axis=(0, 1))

        with jax.enable_x64(True):
            emb64 = outputs["embeddings"].astype(jnp.float64)
            raw64 = raw_coords.astype(jnp.float64)
            expected_kernel_grad, expected_bias_grad = ref_coord_proj_grads(emb64, raw64)
            kernel_condition, bias_condition = mixed_condition_number(
                ref_coord_proj_grads, emb64, raw64
            )
            assert float(jnp.linalg.norm(expected_kernel_grad)) > 0.0
            assert float(jnp.linalg.norm(expected_bias_grad)) > 0.0
            expected_kernel_grad_np = np.asarray(expected_kernel_grad, dtype=np.float64)
            expected_bias_grad_np = np.asarray(expected_bias_grad, dtype=np.float64)

        assert_forward_error(
            grads_atom["coord_proj"]["kernel"][...],
            expected_kernel_grad_np,
            condition=kernel_condition,
            what="projected atom_positions coord_proj kernel gradient",
        )
        assert_forward_error(
            grads_atom["coord_proj"]["bias"][...],
            expected_bias_grad_np,
            condition=bias_condition,
            what="projected atom_positions coord_proj bias gradient",
        )

    def test_projecting_atom_positions_directly_raises_value_error(self):
        """Projecting the derived ``atom_positions`` key directly fails fast."""
        config = self._small_protein_point_cloud_config()
        box = BoxConstraintConfig(
            name="box",
            value_key="atom_positions",
            projection_enabled=True,
            lower=-0.01,
            upper=0.01,
        )
        model = PointCloudModel(
            config,
            extensions={"box": BoxConstraintExtension(box)},
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        model.eval()

        with pytest.raises(ValueError, match="positions"):
            model({"atom_positions": jnp.ones((2, 2, 4, 3))})

    def test_in_place_projection_syncs_positions_and_rejects_atom_positions(self):
        """In-place dict mutation in ``project`` still syncs ``positions`` and rejects ``atom_positions``."""

        class InPlacePositionsProjector(ConstraintExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, model_outputs, kwargs
                return {}

            def project(self, outputs):
                outputs["positions"] = jnp.clip(outputs["positions"], -0.01, 0.01)
                return outputs

        class InPlaceAtomPositionsProjector(ConstraintExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, model_outputs, kwargs
                return {}

            def project(self, outputs):
                outputs["atom_positions"] = jnp.clip(outputs["atom_positions"], -0.01, 0.01)
                return outputs

        config = self._small_protein_point_cloud_config()
        batch = {"atom_positions": jnp.ones((2, 2, 4, 3))}

        model = PointCloudModel(
            config,
            extensions={"proj": InPlacePositionsProjector(ExtensionConfig(name="proj"))},
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        model.eval()
        outputs = model(batch)
        assert float(jnp.max(jnp.abs(outputs["positions"]))) <= 0.01
        assert float(jnp.max(jnp.abs(outputs["atom_positions"]))) <= 0.01
        assert jnp.array_equal(outputs["positions"], outputs["atom_positions"].reshape(2, 8, 3))

        bad_model = PointCloudModel(
            config,
            extensions={"proj": InPlaceAtomPositionsProjector(ExtensionConfig(name="proj"))},
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        bad_model.eval()
        with pytest.raises(ValueError, match="positions"):
            bad_model(batch)

    def test_projection_changing_both_positions_and_atom_positions_raises_value_error(self):
        """A projection that returns new arrays for both coordinate keys raises ``ValueError``."""

        class DualKeyProjector(ConstraintExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, model_outputs, kwargs
                return {}

            def project(self, outputs):
                return {
                    **outputs,
                    "positions": jnp.clip(outputs["positions"], -0.01, 0.01),
                    "atom_positions": jnp.zeros_like(outputs["atom_positions"]),
                }

        config = self._small_protein_point_cloud_config()
        model = PointCloudModel(
            config,
            extensions={"dual": DualKeyProjector(ExtensionConfig(name="dual"))},
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        model.eval()

        with pytest.raises(ValueError, match="positions"):
            model({"atom_positions": jnp.ones((2, 2, 4, 3))})

    def test_partial_dict_projection_preserves_embeddings_for_chained_extensions(self):
        """Returning only ``{'positions': ...}`` from ``project`` keeps ``embeddings`` intact."""

        class PositionsOnlyProjector(ConstraintExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, model_outputs, kwargs
                return {}

            def project(self, outputs):
                return {"positions": jnp.clip(outputs["positions"], -0.01, 0.01)}

        class EmbeddingsAndAtomsReader(ModelExtension):
            def __call__(self, inputs, model_outputs, **kwargs):
                del inputs, kwargs
                return {
                    "has_embeddings": jnp.array("embeddings" in model_outputs),
                    "max_abs_atom": jnp.max(jnp.abs(model_outputs["atom_positions"])),
                }

        config = self._small_protein_point_cloud_config()
        model = PointCloudModel(
            config,
            extensions={
                "proj": PositionsOnlyProjector(ExtensionConfig(name="proj")),
                "reader": EmbeddingsAndAtomsReader(ExtensionConfig(name="reader")),
            },
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        model.eval()

        outputs = model({"atom_positions": jnp.ones((2, 2, 4, 3))})

        assert "embeddings" in outputs
        assert bool(outputs["extension_outputs"]["reader"]["has_embeddings"])
        assert float(outputs["extension_outputs"]["reader"]["max_abs_atom"]) <= 0.01
        assert jnp.array_equal(outputs["positions"], outputs["atom_positions"].reshape(2, 8, 3))
