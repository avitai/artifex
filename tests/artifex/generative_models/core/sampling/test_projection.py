"""Tests of the projection of a clean-signal estimate (reference: hackable_diffusion projection.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    DynamicThresholdConfig,
    StaticThresholdConfig,
)
from artifex.generative_models.core.sampling import project_clean_estimate


def _estimates() -> jax.Array:
    """Two samples: the first reaches magnitude 30, the second stays inside [-1, 1]."""
    large = 10.0 * jax.random.normal(jax.random.key(0), (6, 5))
    large = large.at[2, 3].set(-30.0)
    bounded = jax.random.uniform(jax.random.key(1), (6, 5), minval=-1.0, maxval=1.0)
    return jnp.stack([large, bounded])


def test_a_static_threshold_is_the_clip_to_its_interval() -> None:
    """Each value is clipped on its own, whatever the rest of the sample holds."""
    x0 = _estimates()

    projected = project_clean_estimate(x0, StaticThresholdConfig(min_value=-2.0, max_value=0.5))

    np.testing.assert_array_equal(projected, jnp.clip(x0, -2.0, 0.5))


def test_a_dynamic_threshold_at_the_largest_magnitude_divides_each_sample_by_it() -> None:
    """The 100th percentile of |x0| is its maximum, so the sample is divided by it exactly."""
    x0 = _estimates()

    projected = project_clean_estimate(x0, DynamicThresholdConfig(percentile=100.0))

    np.testing.assert_array_equal(projected[0], x0[0] / 30.0)
    np.testing.assert_array_equal(projected[1], x0[1])


def test_a_dynamic_threshold_saturates_the_values_above_its_percentile() -> None:
    """At the median, at least half the values of a large sample map to -1 or 1."""
    x0 = _estimates()

    projected = project_clean_estimate(x0, DynamicThresholdConfig(percentile=50.0))

    assert float(jnp.max(jnp.abs(projected))) <= 1.0
    assert float(jnp.mean(jnp.abs(projected[0]) == 1.0)) >= 0.5
    np.testing.assert_array_equal(jnp.sign(projected), jnp.sign(x0))
    np.testing.assert_array_equal(projected[1], x0[1])


@pytest.mark.parametrize(
    "projection",
    [StaticThresholdConfig(min_value=-1.0, max_value=1.0), DynamicThresholdConfig(percentile=95.0)],
    ids=lambda projection: projection.projection_type,
)
def test_a_projection_keeps_a_bfloat16_estimate_in_bfloat16(
    projection: StaticThresholdConfig | DynamicThresholdConfig,
) -> None:
    """The dtype of the estimate is the dtype of the result."""
    x0 = _estimates().astype(jnp.bfloat16)

    assert project_clean_estimate(x0, projection).dtype == jnp.bfloat16


def _assert_projects_accurately(
    result: jax.Array,
    x0: jax.Array,
    projection: StaticThresholdConfig | DynamicThresholdConfig,
    what: str,
) -> None:
    """Hold a float32 projection to the forward-error bound of the float64 projection.

    Compiled and mapped forms may round differently from eager (fused multiply-adds), so they
    are compared with the float64 function, not bit for bit with each other.
    """
    with jax.enable_x64(True):
        x0_64 = x0.astype(jnp.float64)

        def project_64(x: jax.Array) -> jax.Array:
            return project_clean_estimate(x, projection)

        reference_64 = project_64(x0_64)
        kappa = mixed_condition_number(project_64, x0_64)
    assert_forward_error(result, reference_64, condition=kappa, what=what)


@pytest.mark.parametrize(
    "projection",
    [StaticThresholdConfig(min_value=-1.0, max_value=1.0), DynamicThresholdConfig(percentile=95.0)],
    ids=lambda projection: projection.projection_type,
)
class TestTransforms:
    """The projection is a pure function of the batch, so jit and vmap compute it too."""

    def test_jit_projects_as_eager_does(
        self, projection: StaticThresholdConfig | DynamicThresholdConfig
    ) -> None:
        """Eager and compiled projections both meet the float64 projection's bound."""
        x0 = _estimates()

        compiled = jax.jit(project_clean_estimate, static_argnums=1)(x0, projection)

        _assert_projects_accurately(project_clean_estimate(x0, projection), x0, projection, "eager")
        _assert_projects_accurately(compiled, x0, projection, "jit")

    def test_vmap_over_batches_projects_each_batch(
        self, projection: StaticThresholdConfig | DynamicThresholdConfig
    ) -> None:
        """Mapping over a leading axis of batches projects each batch as a call on it would."""
        batches = jnp.stack([_estimates(), 3.0 * _estimates()])

        mapped = jax.vmap(project_clean_estimate, in_axes=(0, None))(batches, projection)

        for index in range(batches.shape[0]):
            _assert_projects_accurately(
                mapped[index], batches[index], projection, f"vmap batch {index}"
            )

    def test_grad_is_finite(
        self, projection: StaticThresholdConfig | DynamicThresholdConfig
    ) -> None:
        """The projection is differentiable almost everywhere, with a finite gradient."""
        x0 = _estimates()

        gradient = jax.grad(lambda x: jnp.sum(project_clean_estimate(x, projection)))(x0)

        assert bool(jnp.all(jnp.isfinite(gradient)))


def test_the_gradient_of_a_static_threshold_is_its_indicator() -> None:
    """Values inside the interval pass their gradient through; clipped values pass none."""
    x0 = _estimates()

    gradient = jax.grad(
        lambda x: jnp.sum(
            project_clean_estimate(x, StaticThresholdConfig(min_value=-1.0, max_value=1.0))
        )
    )(x0)

    np.testing.assert_array_equal(gradient, (jnp.abs(x0) < 1.0).astype(x0.dtype))
