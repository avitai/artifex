"""Tests for domain-agnostic constraint and potential-guidance extensions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.configs import (
    BoxConstraintConfig,
    FlatBottomConstraintConfig,
    PotentialGuidanceConfig,
)
from artifex.generative_models.extensions import (
    box_project,
    BoxConstraintExtension,
    flat_bottom_excess,
    flat_bottom_penalty,
    FlatBottomConstraintExtension,
    PotentialGuidanceExtension,
)


class TestFunctionalPrimitives:
    """Tests for pure-JAX flat_bottom_excess, flat_bottom_penalty, and box_project."""

    def test_flat_bottom_zero_inside_deadband(self) -> None:
        """Values inside [lower - tol, upper + tol] have zero excess, penalty, and grad."""
        values = jnp.array([-1.05, -1.0, 0.0, 1.0, 1.05])
        excess = flat_bottom_excess(values, lower=-1.0, upper=1.0, tolerance=0.1)
        penalty = flat_bottom_penalty(values, lower=-1.0, upper=1.0, tolerance=0.1, power=2.0)
        grads = jax.grad(
            lambda x: jnp.sum(flat_bottom_penalty(x, lower=-1.0, upper=1.0, tolerance=0.1))
        )(values)

        assert jnp.all(excess == 0.0)
        assert jnp.all(penalty == 0.0)
        assert jnp.all(grads == 0.0)

    def test_flat_bottom_outside_bounds_and_grad(self) -> None:
        """Quadratic penalty and its analytical derivative match outside the deadband."""
        values = jnp.array([-2.5, 0.2, 3.0])
        penalty = flat_bottom_penalty(values, lower=-1.0, upper=1.0, tolerance=0.5, power=2.0)
        expected = jnp.array([1.0**2, 0.0, 1.5**2])
        assert jnp.allclose(penalty, expected, atol=1e-6)

        grads = jax.grad(
            lambda x: jnp.sum(flat_bottom_penalty(x, lower=-1.0, upper=1.0, tolerance=0.5))
        )(values)
        expected_grads = jnp.array([-2.0, 0.0, 3.0])
        assert jnp.allclose(grads, expected_grads, atol=1e-6)

    @pytest.mark.parametrize("power", [0.5, 1.0, 1.5, 3.0])
    def test_flat_bottom_general_powers_finite_grad_at_zero_excess(self, power: float) -> None:
        """All positive powers keep finite gradients at zero excess (no 0**(p-1) NaN)."""
        values = jnp.array([-2.0, 0.0, 2.0])
        grads = jax.grad(
            lambda x: jnp.sum(flat_bottom_penalty(x, lower=-1.0, upper=1.0, power=power))
        )(values)
        assert jnp.all(jnp.isfinite(grads))
        assert grads[1] == 0.0
        assert grads[0] < 0.0
        assert grads[2] > 0.0

    def test_flat_bottom_one_sided_bounds(self) -> None:
        """One-sided lower-only and upper-only bounds work independently."""
        values = jnp.array([-3.0, 0.0, 3.0])
        lower_only = flat_bottom_penalty(values, lower=-1.0, power=2.0)
        upper_only = flat_bottom_penalty(values, upper=1.0, power=2.0)
        assert jnp.allclose(lower_only, jnp.array([4.0, 0.0, 0.0]))
        assert jnp.allclose(upper_only, jnp.array([0.0, 0.0, 4.0]))

    def test_flat_bottom_invalid_power_raises(self) -> None:
        """Non-positive exponent raises ValueError."""
        with pytest.raises(ValueError, match="power must be positive"):
            flat_bottom_penalty(jnp.array([1.0]), lower=0.0, power=0.0)

    def test_box_project_bounds(self) -> None:
        """box_project clips against two-sided and one-sided bounds."""
        values = jnp.array([-2.0, 0.5, 3.0])
        assert jnp.allclose(box_project(values, lower=-1.0, upper=1.0), jnp.array([-1.0, 0.5, 1.0]))
        assert jnp.allclose(box_project(values, lower=0.0), jnp.array([0.0, 0.5, 3.0]))
        assert jnp.allclose(box_project(values, upper=1.0), jnp.array([-2.0, 0.5, 1.0]))


class TestFlatBottomConstraintExtension:
    """Tests for FlatBottomConstraintExtension in Tree Mode, JIT, vmap, and grad."""

    def test_rngs_optional_and_tree_mode_compatible(self) -> None:
        """Extension constructs without rngs and runs under nnx.jit(..., graph=False)."""
        config = FlatBottomConstraintConfig(
            name="bond_band",
            lower=1.2,
            upper=1.6,
            tolerance=0.05,
            weight=2.0,
        )
        ext = FlatBottomConstraintExtension(config)
        values = jnp.array([[1.0, 1.4, 1.8], [1.3, 1.5, 1.55]])

        @nnx.jit(graph=False)
        def run_fn(module: FlatBottomConstraintExtension, x: jax.Array) -> tuple[jax.Array, dict]:
            return module.loss_fn({}, x), module({}, x)

        loss, metrics = run_fn(ext, values)
        assert jnp.isclose(loss, ext.loss_fn({}, values), atol=1e-6)
        assert jnp.all(jnp.isfinite(loss))
        assert set(metrics) == {
            "loss",
            "max_violation",
            "mean_violation",
            "violation_rate",
            "is_feasible",
        }
        assert all(isinstance(v, jax.Array) for v in metrics.values())
        assert metrics["is_feasible"] == 0.0

    def test_disabled_extension_is_noop(self) -> None:
        """Disabled extension returns zero loss and leaves outputs unprojected."""
        config = FlatBottomConstraintConfig(
            name="disabled_band",
            lower=0.0,
            upper=1.0,
            enabled=False,
        )
        ext = FlatBottomConstraintExtension(config)
        values = jnp.array([-5.0, 5.0])
        assert ext.loss_fn({}, values) == 0.0
        assert jnp.allclose(ext.project(values), values)
        assert ext.validate(values)["is_feasible"] == 1.0

    def test_invalid_config_type_raises(self) -> None:
        """Passing wrong config dataclass raises TypeError."""
        with pytest.raises(TypeError, match="FlatBottomConstraintConfig"):
            FlatBottomConstraintExtension(BoxConstraintConfig(name="wrong"))  # type: ignore[arg-type]


class TestBoxConstraintExtension:
    """Tests for BoxConstraintExtension."""

    def test_loss_validate_project_and_grad(self) -> None:
        """Box constraint penalizes, validates, projects, and differentiates cleanly."""
        config = BoxConstraintConfig(name="unit_box", lower=-1.0, upper=1.0, weight=0.5)
        ext = BoxConstraintExtension(config)
        values = jnp.array([-2.0, 0.5, 3.0])

        loss = ext.loss_fn({}, values)
        # loss_fn is the raw penalty; the objective applies the weight
        expected_loss = jnp.mean(jnp.array([1.0**2, 0.0, 2.0**2]))
        assert jnp.isclose(loss, expected_loss, atol=1e-6)

        projected = ext.project(values)
        assert jnp.allclose(projected, jnp.array([-1.0, 0.5, 1.0]))
        assert ext.validate(projected)["is_feasible"] == 1.0

        grads = jax.grad(lambda x: ext.loss_fn({}, x))(values)
        assert jnp.all(jnp.isfinite(grads))
        assert grads[0] < 0.0
        assert grads[1] == 0.0
        assert grads[2] > 0.0

    def test_invalid_config_type_raises(self) -> None:
        """Passing wrong config dataclass raises TypeError."""
        with pytest.raises(TypeError, match="BoxConstraintConfig"):
            BoxConstraintExtension(FlatBottomConstraintConfig(name="wrong"))  # type: ignore[arg-type]


class TestIntervalConstraints:
    """What the box and the flat-bottom constraint share."""

    @pytest.mark.parametrize(
        ("extension_class", "config_class"),
        [
            (BoxConstraintExtension, BoxConstraintConfig),
            (FlatBottomConstraintExtension, FlatBottomConstraintConfig),
        ],
    )
    def test_mask_of_the_batch_and_value_of_the_outputs(self, extension_class, config_class):
        """The loss and the metrics skip the entries ``mask_key`` marks as padding."""
        config = config_class(
            name="masked", lower=0.0, upper=1.0, tolerance=0.0, value_key="x", mask_key="valid"
        )
        extension = extension_class(config)
        outputs = {"x": jnp.array([0.5, 3.0, 10.0]), "other": jnp.array([1.0])}
        batch = {"valid": jnp.array([1.0, 1.0, 0.0])}

        metrics = extension(batch, outputs)

        # the excesses are 0 and 2; the third entry is padding
        assert float(extension.loss_fn(batch, outputs)) == 2.0
        assert float(metrics["loss"]) == 2.0
        assert float(metrics["max_violation"]) == 2.0
        assert float(metrics["violation_rate"]) == 0.5
        projected = extension.project(outputs)
        assert jnp.array_equal(projected["x"], jnp.array([0.5, 1.0, 1.0]))
        assert jnp.array_equal(projected["other"], outputs["other"])

    def test_only_the_flat_bottom_projection_keeps_the_tolerance(self) -> None:
        """A box projects onto its bounds, a flat bottom onto the interval it does not penalise."""
        bounds = {"lower": 0.0, "upper": 1.0, "tolerance": 0.25}
        box = BoxConstraintExtension(BoxConstraintConfig(name="box", **bounds))
        flat = FlatBottomConstraintExtension(FlatBottomConstraintConfig(name="flat", **bounds))
        values = jnp.array([-2.0, 2.0])

        assert jnp.array_equal(box.project(values), jnp.array([0.0, 1.0]))
        assert jnp.array_equal(flat.project(values), jnp.array([-0.25, 1.25]))


class TestPotentialGuidanceExtension:
    """Tests for PotentialGuidanceExtension in Tree Mode, JIT, and grad."""

    def test_modify_score_post_process_and_filter(self) -> None:
        """Score guidance, gradient clipping, post-processing, and filtering work under JIT."""

        def quadratic_potential(x: jax.Array, context: dict) -> jax.Array:
            target = context.get("target", jnp.zeros_like(x))
            return -0.5 * jnp.sum(jnp.square(x - target))

        config = PotentialGuidanceConfig(
            name="target_guidance",
            guidance_scale=2.0,
            gradient_clip=1.0,
            step_scale=0.1,
        )
        ext = PotentialGuidanceExtension(config, potential_fn=quadratic_potential)

        score = jnp.zeros((2, 3))
        sample = jnp.array([[3.0, 4.0, 0.0], [0.3, 0.4, 0.0]])
        t = jnp.array([0.5, 0.5])
        ctx = {"sample": sample, "target": jnp.zeros((2, 3)), "min_potential": -1.0}

        @nnx.jit(graph=False)
        def step(module: PotentialGuidanceExtension, s: jax.Array, x: jax.Array) -> tuple:
            guided = module.modify_score(s, t, {"sample": x, "target": ctx["target"]})
            post = module.post_process_sample(x, {"target": ctx["target"]})
            return guided, post

        guided, post = step(ext, score, sample)
        # First row grad is [-3, -4, 0] (norm 5) -> clipped to [-0.6, -0.8, 0] * scale 2.0
        assert jnp.allclose(guided[0], jnp.array([-1.2, -1.6, 0.0]), atol=1e-6)
        # Second row grad is [-0.3, -0.4, 0] (norm 0.5 <= 1.0) -> unclipped * scale 2.0
        assert jnp.allclose(guided[1], jnp.array([-0.6, -0.8, 0.0]), atol=1e-6)
        # Post-processing moves samples toward target (0)
        assert jnp.linalg.norm(post[0]) < jnp.linalg.norm(sample[0])
        assert jnp.linalg.norm(post[1]) < jnp.linalg.norm(sample[1])

        _, mask = ext.filter_samples(sample, ctx)
        assert jnp.allclose(mask, jnp.array([0.0, 1.0]))

    def test_modify_score_needs_the_sample(self) -> None:
        """The potential is a function of the sample, so a context without one raises."""
        ext = PotentialGuidanceExtension(
            PotentialGuidanceConfig(name="guidance"), potential_fn=lambda x, _: jnp.sum(x)
        )

        with pytest.raises(KeyError, match="sample"):
            ext.modify_score(jnp.zeros(3), jnp.array(0.5), {})

    def test_gradient_through_clipping_at_zero_is_finite_and_exact(self) -> None:
        """Second-order differentiation through clipped guidance stays finite at zero grad."""

        def quadratic_potential(x: jax.Array, context: dict) -> jax.Array:
            del context
            return -0.5 * jnp.sum(jnp.square(x))

        config = PotentialGuidanceConfig(
            name="clipped_guidance",
            guidance_scale=1.0,
            gradient_clip=1.0,
        )
        ext = PotentialGuidanceExtension(config, potential_fn=quadratic_potential)
        jac = jax.jacobian(lambda x: ext.potential_grad(x, {}))(jnp.zeros(3))
        assert jnp.all(jnp.isfinite(jac))
        assert jnp.allclose(jac, -jnp.eye(3), atol=1e-6)

    def test_validation_errors(self) -> None:
        """Invalid config or non-callable potential_fn fails fast with TypeError."""
        with pytest.raises(TypeError, match="PotentialGuidanceConfig"):
            PotentialGuidanceExtension(
                BoxConstraintConfig(name="bad"),  # type: ignore[arg-type]
                potential_fn=lambda x, ctx: jnp.sum(x),
            )
        with pytest.raises(TypeError, match="potential_fn must be callable"):
            PotentialGuidanceExtension(
                PotentialGuidanceConfig(name="ok"),
                potential_fn="not_callable",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="clip_mode"):
            PotentialGuidanceConfig(
                name="bad_mode",
                clip_mode="invalid",  # type: ignore[arg-type]
            )

    def test_global_clip_mode_scales_full_tensor_and_supports_second_order_ad(self) -> None:
        """Global clip mode caps the flattened L2 norm and keeps second-order AD finite."""

        def quadratic_potential(x: jax.Array, context: dict) -> jax.Array:
            del context
            return -0.5 * jnp.sum(jnp.square(x))

        config = PotentialGuidanceConfig(
            name="global_clipped_guidance",
            guidance_scale=1.0,
            gradient_clip=1.3,
            clip_mode="global",
        )
        ext = PotentialGuidanceExtension(config, potential_fn=quadratic_potential)
        # Grad is [[-3, -4, 0], [0, 0, -12]], global L2 norm = 13.0 -> scale = 1.3 / 13.0 = 0.1
        sample = jnp.array([[3.0, 4.0, 0.0], [0.0, 0.0, 12.0]])
        grad = nnx.jit(lambda m, x: m.potential_grad(x, {}), graph=False)(ext, sample)
        assert jnp.allclose(grad, -0.1 * sample, atol=1e-6)
        assert jnp.allclose(jnp.linalg.norm(grad), 1.3, atol=1e-6)

        # Below threshold: unclipped
        small = jnp.array([[0.3, 0.4, 0.0], [0.0, 0.0, 0.0]])
        grad_small = ext.potential_grad(small, {})
        assert jnp.allclose(grad_small, -small, atol=1e-6)

        # Second-order AD at zero stays finite and exact
        jac = jax.jacobian(lambda x: ext.potential_grad(x, {}))(jnp.zeros((2, 3)))
        assert jnp.all(jnp.isfinite(jac))
        assert jnp.allclose(jac.reshape(6, 6), -jnp.eye(6), atol=1e-6)
