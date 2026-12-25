"""Tests for domain-agnostic constraint and potential-guidance extensions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.compiles import expect_compiles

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

    @pytest.mark.parametrize(
        ("extension_class", "config_class"),
        [
            (BoxConstraintExtension, BoxConstraintConfig),
            (FlatBottomConstraintExtension, FlatBottomConstraintConfig),
        ],
    )
    def test_masked_padding_with_nonfinite_values_stays_finite_under_jit_vmap_grad(
        self, extension_class, config_class
    ) -> None:
        """Inactive padded positions holding NaN must not poison loss or gradients."""
        config = config_class(
            name="masked_nan", lower=0.0, upper=1.0, tolerance=0.0, value_key="x", mask_key="valid"
        )
        extension = extension_class(config)
        x = jnp.array([0.5, 3.0, jnp.nan], dtype=jnp.float32)
        x_batched = jnp.stack([x, x])
        valid = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float32)

        def loss_of(arr: jax.Array) -> jax.Array:
            return extension.loss_fn({"valid": valid}, {"x": arr})

        with jax.numpy_dtype_promotion("strict"):
            val = loss_of(x)
            val_jit = jax.jit(loss_of)(x)
            grad_val = jax.grad(loss_of)(x)
            batched = jax.vmap(loss_of)(x_batched)

        assert float(val) == 2.0
        assert float(val_jit) == 2.0
        assert jnp.array_equal(batched, jnp.array([2.0, 2.0], dtype=jnp.float32))
        assert jnp.array_equal(grad_val, jnp.array([0.0, 2.0, 0.0], dtype=jnp.float32))

        finite_x = jnp.array([0.5, 3.0, 10.0], dtype=jnp.float32)
        zero_mask = jnp.zeros((3,), dtype=jnp.float32)
        with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
            zero_loss = extension.loss_fn({"valid": zero_mask}, {"x": finite_x})
            zero_grad = jax.grad(lambda arr: extension.loss_fn({"valid": zero_mask}, {"x": arr}))(
                finite_x
            )
        assert float(zero_loss) == 0.0
        assert jnp.array_equal(zero_grad, jnp.zeros_like(finite_x))

        # Fractional mask entries follow boolean (mask > 0) semantics (unweighted mean).
        frac_mask = jnp.array([1.0, 0.5, 0.0], dtype=jnp.float32)
        assert float(extension.loss_fn({"valid": frac_mask}, {"x": finite_x})) == 2.0

    def test_only_the_flat_bottom_projection_keeps_the_tolerance(self) -> None:
        """A box projects onto its bounds, a flat bottom onto the interval it does not penalise."""
        bounds = {"lower": 0.0, "upper": 1.0, "tolerance": 0.25}
        box = BoxConstraintExtension(BoxConstraintConfig(name="box", **bounds))
        flat = FlatBottomConstraintExtension(FlatBottomConstraintConfig(name="flat", **bounds))
        values = jnp.array([-2.0, 2.0])

        assert jnp.array_equal(box.project(values), jnp.array([0.0, 1.0]))
        assert jnp.array_equal(flat.project(values), jnp.array([-0.25, 1.25]))


def _target_potential(target: jax.Array):
    """``-|z - target|^2 / 2`` per sample."""

    def potential(z: jax.Array, *, t: jax.Array) -> jax.Array:
        del t
        return -0.5 * jnp.sum(jnp.square(z - target), axis=-1)

    return potential


class _TargetPotential(nnx.Module):
    """``-|z - target|^2 / 2`` per sample, with the target an array field, so it is traced."""

    def __init__(self, target: jax.Array) -> None:
        self.target = nnx.Variable(target)

    def __call__(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        del t
        return -0.5 * jnp.sum(jnp.square(z - self.target[...]), axis=-1)


def _ascent_step_64(sample: jax.Array, target: jax.Array) -> tuple[np.ndarray, float]:
    """``z + 0.1 * 2 * clip(target - z)`` with clip bound 1, in float64, and its condition."""
    with jax.enable_x64(True):

        def expected_of(z: jax.Array, goal: jax.Array) -> jax.Array:
            gradient = goal - z
            norm = jnp.linalg.norm(gradient, axis=-1, keepdims=True)
            return z + 0.1 * 2.0 * gradient * jnp.minimum(1.0, 1.0 / norm)

        inputs = (
            jnp.asarray(np.asarray(sample, dtype=np.float64)),
            jnp.asarray(np.asarray(target, dtype=np.float64)),
        )
        return np.asarray(expected_of(*inputs)), mixed_condition_number(expected_of, *inputs)


def _guidance(potential, **config_fields) -> PotentialGuidanceExtension:
    scale = config_fields.pop("scale", 1.0)
    step_scale = config_fields.pop("step_scale", None)
    config = PotentialGuidanceConfig(name="guidance", **config_fields)
    return PotentialGuidanceExtension(
        config, potential=potential, scale=scale, step_scale=step_scale
    )


_SAMPLE = jnp.array([[3.0, 4.0, 0.0], [0.3, 0.4, 0.0]])
_ZERO_T = jnp.zeros((2,), dtype=jnp.int32)


class TestPotentialGuidanceExtension:
    """The gradient, clipping, weights, filter and post-processing of a log-potential."""

    def test_gradient_is_each_samples_gradient_of_the_potential(self) -> None:
        """``gradient`` is the per-sample gradient, ``target - z`` for the target potential."""
        target = jnp.array([[1.0, -2.0, 0.5], [0.0, 1.0, -1.0]])
        guidance = _guidance(_target_potential(target))

        gradient = guidance.gradient(_SAMPLE, t=_ZERO_T)

        with jax.enable_x64(True):
            difference = lambda target, z: target - z
            inputs = (
                jnp.asarray(np.asarray(target, dtype=np.float64)),
                jnp.asarray(np.asarray(_SAMPLE, dtype=np.float64)),
            )
            expected = np.asarray(difference(*inputs))
            condition = mixed_condition_number(difference, *inputs)
        assert_forward_error(gradient, expected, condition=condition, what="potential gradient")

    def test_a_potential_returns_one_value_per_sample(self) -> None:
        """A potential summed over the batch is refused."""
        guidance = _guidance(lambda z, *, t: jnp.sum(z))
        with pytest.raises(ValueError, match="one value per sample"):
            guidance.gradient(_SAMPLE, t=_ZERO_T)

    @pytest.mark.parametrize("clip_mode", ["per_element", "global"])
    def test_clip_caps_the_norm_and_leaves_smaller_gradients(self, clip_mode: str) -> None:
        """A row (or the whole gradient) over ``gradient_clip`` is scaled onto it."""
        guidance = _guidance(
            _target_potential(jnp.zeros((2, 3))), gradient_clip=1.0, clip_mode=clip_mode
        )
        gradient = -_SAMPLE

        clipped = guidance.clip(gradient)

        with jax.enable_x64(True):

            def expected_of(g):
                if clip_mode == "global":
                    norm = jnp.linalg.norm(g)
                else:
                    norm = jnp.linalg.norm(g, axis=-1, keepdims=True)
                return g * jnp.minimum(1.0, 1.0 / norm)

            reference = jnp.asarray(np.asarray(gradient, dtype=np.float64))
            expected = np.asarray(expected_of(reference))
            condition = mixed_condition_number(expected_of, reference)
        assert_forward_error(clipped, expected, condition=condition, what=f"{clip_mode} clip")
        if clip_mode == "per_element":
            assert jnp.array_equal(clipped[1], gradient[1])

    @pytest.mark.parametrize("clip_mode", ["per_element", "global"])
    def test_second_order_derivative_through_the_clip_is_exact_at_zero(
        self, clip_mode: str
    ) -> None:
        """At a zero gradient the clip is the identity, so the Hessian of the target is -I."""
        guidance = _guidance(
            _target_potential(jnp.zeros((2, 3))), gradient_clip=1.0, clip_mode=clip_mode
        )
        jacobian = jax.jacobian(lambda z: guidance.clip(guidance.gradient(z, t=_ZERO_T)))(
            jnp.zeros((2, 3))
        )
        assert jnp.array_equal(jacobian.reshape(6, 6), -jnp.eye(6))

    @pytest.mark.parametrize("clip_mode", ["per_element", "global"])
    def test_clip_scales_a_gradient_whose_norm_overflows_float32(self, clip_mode: str) -> None:
        """A norm above 1.8e19 is still measured, so the gradient is scaled rather than zeroed."""
        guidance = _guidance(
            _target_potential(jnp.zeros((2, 3))), gradient_clip=1.0, clip_mode=clip_mode
        )
        gradient = jnp.asarray([[1e20, -1e20, 0.0], [3e19, 4e19, 0.0]], dtype=jnp.float32)

        clipped = jax.jit(guidance.clip)(gradient)

        with jax.enable_x64(True):

            def expected_of(g: jax.Array) -> jax.Array:
                if clip_mode == "global":
                    norm = jnp.linalg.norm(g)
                else:
                    norm = jnp.linalg.norm(g, axis=-1, keepdims=True)
                return g * jnp.minimum(1.0, 1.0 / norm)

            reference = jnp.asarray(np.asarray(gradient, dtype=np.float64))
            expected = np.asarray(expected_of(reference))
            condition = mixed_condition_number(expected_of, reference)
        assert_forward_error(clipped, expected, condition=condition, what=f"{clip_mode} clip")

        # vmap over rows, jvp, and grad all produce finite values on huge gradients.
        vmapped = jax.vmap(guidance.clip)(gradient)
        assert bool(jnp.all(jnp.isfinite(vmapped)))
        _, tangent = jax.jvp(guidance.clip, (gradient,), (jnp.ones_like(gradient),))
        assert bool(jnp.all(jnp.isfinite(tangent)))
        g_in = jax.grad(lambda g: jnp.sum(guidance.clip(g)))(gradient)
        assert bool(jnp.all(jnp.isfinite(g_in)))

    def test_a_scalar_weight_applies_at_every_timestep(self) -> None:
        """``scale_at`` broadcasts a scalar to one weight per sample."""
        guidance = _guidance(_target_potential(jnp.zeros((2, 3))), scale=2.5)
        weights = guidance.scale_at(jnp.array([0, 7], dtype=jnp.int32))
        assert jnp.array_equal(weights, jnp.full((2,), 2.5))

    def test_a_weight_table_is_read_at_each_timestep(self) -> None:
        """``scale_at`` reads a ``(num_timesteps,)`` table at each sample's timestep."""
        table = jnp.arange(10, dtype=jnp.float32) / 4.0
        guidance = _guidance(_target_potential(jnp.zeros((2, 3))), scale=table)
        weights = guidance.scale_at(jnp.array([3, 9], dtype=jnp.int32))
        assert jnp.array_equal(weights, table[jnp.array([3, 9])])

    def test_a_weight_is_a_scalar_or_a_table(self) -> None:
        """A weight of two or more dimensions is refused."""
        with pytest.raises(ValueError, match="scalar or a"):
            _guidance(_target_potential(jnp.zeros((2, 3))), scale=jnp.ones((2, 3)))

    def test_a_python_weight_is_stored_strongly_typed(self) -> None:
        """A Python number becomes a strongly typed array, so a new value compiles nothing."""
        guidance = _guidance(_target_potential(jnp.zeros((2, 3))), scale=2.5)
        assert not guidance.scale[...].weak_type

    def test_a_python_step_size_is_stored_strongly_typed(self) -> None:
        """The final step's size is held like the weight, so a new value compiles nothing."""
        guidance = _guidance(_target_potential(jnp.zeros((2, 3))), step_scale=0.1)
        assert not guidance.step_scale[...].weak_type

    def test_the_step_size_is_a_scalar(self) -> None:
        """One final step at timestep zero takes one size; a table has nothing to index."""
        with pytest.raises(ValueError, match="step_scale must be a scalar"):
            _guidance(_target_potential(jnp.zeros((2, 3))), step_scale=jnp.ones(4))

    def test_without_a_step_size_post_processing_returns_the_samples(self) -> None:
        """``step_scale=None``, the default, takes no final step."""
        guidance = _guidance(_target_potential(jnp.zeros((2, 3))), scale=2.0)
        assert jnp.array_equal(guidance.post_process_sample(_SAMPLE, {}), _SAMPLE)

    def test_filter_marks_non_finite_and_low_potentials_invalid(self) -> None:
        """The mask is true where the potential is finite and at least ``min_potential``."""
        samples = jnp.array([[3.0, 4.0, 0.0], [0.3, 0.4, 0.0], [jnp.inf, 0.0, 0.0]])
        guidance = _guidance(_target_potential(jnp.zeros_like(samples)))

        mask = guidance.filter_samples(samples, {"min_potential": -1.0})

        assert mask.dtype == jnp.bool_
        assert jnp.array_equal(mask, jnp.array([False, True, False]))

    def test_post_processing_takes_one_clipped_ascent_step(self) -> None:
        """``post_process_sample`` adds ``step_scale * w * clip(g)``."""
        guidance = _guidance(
            _target_potential(jnp.zeros((2, 3))), scale=2.0, gradient_clip=1.0, step_scale=0.1
        )

        processed = guidance.post_process_sample(_SAMPLE, {})

        expected, condition = _ascent_step_64(_SAMPLE, jnp.zeros((2, 3)))
        assert_forward_error(processed, expected, condition=condition, what="ascent step")

    def test_a_disabled_extension_keeps_every_sample(self) -> None:
        """Disabled, the filter keeps all samples and post-processing returns them unchanged."""
        guidance = _guidance(_target_potential(jnp.zeros((2, 3))), step_scale=0.1)
        guidance.enabled = False

        mask = guidance.filter_samples(_SAMPLE, {"min_potential": 0.0})

        assert jnp.array_equal(mask, jnp.ones(2, dtype=jnp.bool_))
        assert jnp.array_equal(guidance.post_process_sample(_SAMPLE, {}), _SAMPLE)

    def test_the_extension_runs_under_jit_with_a_traced_target(self) -> None:
        """Under ``nnx.jit`` the target is traced: a new target compiles nothing.

        The compiled step is compared with a float64 reference, not with the eager step: XLA
        may fuse the jitted arithmetic and round differently.
        """

        def guidance_for(target: jax.Array) -> PotentialGuidanceExtension:
            return _guidance(_TargetPotential(target), scale=2.0, gradient_clip=1.0, step_scale=0.1)

        @nnx.jit(graph=False)
        def step(module: PotentialGuidanceExtension, z: jax.Array) -> jax.Array:
            return module.post_process_sample(z, {})

        step(guidance_for(jnp.zeros(3)), _SAMPLE)
        target = jnp.array([1.0, -2.0, 0.5])
        guidance = guidance_for(target)
        with expect_compiles(0):
            moved = step(guidance, _SAMPLE)

        expected, condition = _ascent_step_64(_SAMPLE, target)
        assert_forward_error(moved, expected, condition=condition, what="jitted ascent step")

    def test_validation_errors(self) -> None:
        """A wrong config, a potential that is not callable or an unknown evaluation point fail."""
        with pytest.raises(TypeError, match="PotentialGuidanceConfig"):
            PotentialGuidanceExtension(
                BoxConstraintConfig(name="bad"),  # type: ignore[arg-type]
                potential=lambda z, *, t: jnp.sum(z, axis=-1),
            )
        with pytest.raises(TypeError, match="potential must be callable"):
            PotentialGuidanceExtension(
                PotentialGuidanceConfig(name="ok"),
                potential="not_callable",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="clip_mode"):
            PotentialGuidanceConfig(name="bad_mode", clip_mode="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="evaluated_at"):
            PotentialGuidanceConfig(name="bad_point", evaluated_at="x0")  # type: ignore[arg-type]
