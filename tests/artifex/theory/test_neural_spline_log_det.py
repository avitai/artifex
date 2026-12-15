"""The neural spline flow's log-determinant against automatic differentiation.

A flow's log-determinant has an independent definition: the log absolute determinant of the
Jacobian of the map it reports. Every test here computes that Jacobian by forward-mode
differentiation of the transformed values in ``float64`` and compares the reported log-determinant
with it (Durkan, Bekasov, Murray and Papamakarios 2019, arXiv:1906.04032, eq. 5 and 22).

Each bound is a multiple of the unit roundoff scaled by the mixed condition number of the
reference map with respect to the input and the conditioner weights, so no tolerance is chosen.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    NeuralSplineConfig,
)
from artifex.generative_models.models.flow.neural_spline import (
    NeuralSplineFlow,
    SplineCouplingLayer,
)


_DIM = 4
_BATCH = 6
_TAIL_BOUND = 3.0
_NUM_BINS = 4
_DTYPES = (jnp.float32, jnp.float64)

Direction = Callable[[nnx.Module, jax.Array], tuple[jax.Array, jax.Array]]


def _forward(module: nnx.Module, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    return module.forward(x)


def _inverse(module: nnx.Module, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    return module.inverse(x)


_DIRECTIONS = pytest.mark.parametrize("direction", [_forward, _inverse], ids=["forward", "inverse"])


def _layer() -> SplineCouplingLayer:
    mask = jnp.arange(_DIM) % 2
    return SplineCouplingLayer(
        mask, [8, 8], num_bins=_NUM_BINS, tail_bound=_TAIL_BOUND, rngs=nnx.Rngs(0)
    )


def _flow(**config_fields: object) -> NeuralSplineFlow:
    config = NeuralSplineConfig(
        name="spline",
        coupling_network=CouplingNetworkConfig(
            name="coupling", hidden_dims=(8, 8), activation="relu"
        ),
        input_dim=_DIM,
        latent_dim=_DIM,
        num_layers=2,
        num_bins=_NUM_BINS,
        tail_bound=_TAIL_BOUND,
        **config_fields,
    )
    return NeuralSplineFlow(config, rngs=nnx.Rngs(0))


def _inside_points() -> jax.Array:
    """Points strictly inside the spline range, exactly representable in ``float32``."""
    return jax.random.uniform(
        jax.random.key(1), (_BATCH, _DIM), jnp.float32, -0.9 * _TAIL_BOUND, 0.9 * _TAIL_BOUND
    )


def _jacobian_log_det(direction: Direction, module: nnx.Module, x: jax.Array) -> jax.Array:
    """``log|det J|`` per sample, with ``J`` from forward-mode differentiation of the values."""

    def one_sample(sample: jax.Array) -> jax.Array:
        return direction(module, sample[None])[0][0]

    return jnp.linalg.slogdet(jax.vmap(jax.jacfwd(one_sample))(x))[1]


def _weights_and_rebuild(
    module: nnx.Module,
) -> tuple[nnx.State, Callable[[nnx.State], nnx.Module]]:
    """The module's parameters and a function that rebuilds the module around new ones."""
    graphdef, weights, rest = nnx.split(module, nnx.Param, ...)
    return weights, lambda new_weights: nnx.merge(graphdef, new_weights, rest)


def _reference_and_condition(
    direction: Direction, module: nnx.Module, x: jax.Array
) -> tuple[jax.Array, float]:
    """The ``float64`` Jacobian log-determinant and its mixed condition number."""
    weights, rebuild = _weights_and_rebuild(module)

    def reference(points: jax.Array, new_weights: nnx.State) -> jax.Array:
        return _jacobian_log_det(direction, rebuild(new_weights), points)

    with jax.enable_x64(True):
        x_64 = jnp.asarray(x, jnp.float64)
        log_det_64 = _jacobian_log_det(direction, module, x_64)
        condition = mixed_condition_number(reference, x_64, weights)
    return log_det_64, condition


@_DIRECTIONS
@pytest.mark.parametrize("dtype", _DTYPES)
def test_layer_log_det_is_the_jacobian_log_det(direction: Direction, dtype: jnp.dtype) -> None:
    """The reported log-determinant is ``log|det J|`` of the reported map."""
    layer = _layer()
    x = _inside_points()
    reference, condition = _reference_and_condition(direction, layer, x)

    with jax.enable_x64(dtype == jnp.float64):
        _, log_det = direction(layer, jnp.asarray(x, dtype))
        assert log_det.dtype == dtype
        assert_forward_error(log_det, reference, condition=condition, what="spline log-det")


@_DIRECTIONS
@pytest.mark.parametrize("dtype", _DTYPES)
def test_layer_log_det_under_jit_and_vmap(direction: Direction, dtype: jnp.dtype) -> None:
    """``nnx.jit`` and ``nnx.vmap`` over batches give the same log-determinant."""
    layer = _layer()
    x = _inside_points()
    reference, condition = _reference_and_condition(direction, layer, x)

    with jax.enable_x64(dtype == jnp.float64):
        x_dtype = jnp.asarray(x, dtype)
        _, jitted = nnx.jit(direction)(layer, x_dtype)
        halves = x_dtype.reshape(2, _BATCH // 2, _DIM)
        _, mapped = nnx.vmap(direction, in_axes=(None, 0))(layer, halves)
        assert_forward_error(jitted, reference, condition=condition, what="jitted log-det")
        assert_forward_error(
            mapped.reshape(_BATCH), reference, condition=condition, what="vmapped log-det"
        )


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (1.0, 2.0)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_flow_log_prob_is_base_density_plus_jacobian_log_det(
    dtype: jnp.dtype, loc: float, scale: float
) -> None:
    """``log p(x) = log N(f(x); loc, scale) + log|det df/dx|`` for the configured base."""
    flow = _flow(base_distribution_params={"loc": loc, "scale": scale})
    x = _inside_points()

    def reference_log_prob(model: NeuralSplineFlow, points: jax.Array) -> jax.Array:
        z, _ = model.forward(points)
        base = jnp.sum(jax.scipy.stats.norm.logpdf(z, loc, scale), axis=-1)
        return base + _jacobian_log_det(_forward, model, points)

    weights, rebuild = _weights_and_rebuild(flow)

    def reference(points: jax.Array, new_weights: nnx.State) -> jax.Array:
        return reference_log_prob(rebuild(new_weights), points)

    with jax.enable_x64(True):
        x_64 = jnp.asarray(x, jnp.float64)
        expected = reference_log_prob(flow, x_64)
        condition = mixed_condition_number(reference, x_64, weights)

    with jax.enable_x64(dtype == jnp.float64):
        log_prob = nnx.jit(lambda model, points: model.log_prob(points))(
            flow, jnp.asarray(x, dtype)
        )
        assert_forward_error(log_prob, expected, condition=condition, what="flow log-prob")


@pytest.mark.parametrize("build", [_layer, _flow], ids=["layer", "flow"])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_inverse_recovers_the_input(build: Callable[[], nnx.Module], dtype: jnp.dtype) -> None:
    """``inverse(forward(x)) = x``, within the conditioning of solving ``f(x) = y`` for ``x``.

    The condition number is that of one Newton step from the exact solution,
    ``x - J(x)^-1 (f(x; w) - y)``. Its value is ``x`` and its first-order dependence on ``y`` and
    on the weights ``w`` is the inverse map's, and it uses the forward map only.
    """
    module = build()
    weights, rebuild = _weights_and_rebuild(module)
    x = _inside_points()

    with jax.enable_x64(True):
        x_64 = jnp.asarray(x, jnp.float64)
        y_64, _ = module.forward(x_64)

        def one_sample(sample: jax.Array) -> jax.Array:
            return module.forward(sample[None])[0][0]

        jacobian = jax.vmap(jax.jacfwd(one_sample))(x_64)

        def newton_step(y: jax.Array, new_weights: nnx.State) -> jax.Array:
            residual = rebuild(new_weights).forward(x_64)[0] - y
            return x_64 - jnp.linalg.solve(jacobian, residual[..., None])[..., 0]

        condition = mixed_condition_number(newton_step, y_64, weights)

    with jax.enable_x64(dtype == jnp.float64):
        recovered, _ = module.inverse(jnp.asarray(y_64, dtype))
        assert_forward_error(recovered, x_64, condition=condition, what="inverse of forward")


@_DIRECTIONS
def test_layer_is_the_identity_outside_the_range(direction: Direction) -> None:
    """Outside ``[-B, B]`` the map is the identity and its log-determinant is exactly zero."""
    layer = _layer()
    x = jnp.array([[4.0, -5.0, 7.5, -3.5], [-9.0, 3.25, -4.0, 6.0]])
    y, log_det = direction(layer, x)
    assert jnp.array_equal(y, x)
    assert jnp.array_equal(log_det, jnp.zeros(2))


@_DIRECTIONS
@pytest.mark.parametrize("bound", [-_TAIL_BOUND, _TAIL_BOUND])
def test_layer_slope_just_inside_the_range_boundary_is_one(
    direction: Direction, bound: float
) -> None:
    """The spline meets its identity tails with slope one, so the density is continuous there.

    The slope is read at the ``float64`` neighbour of the bound that lies inside the range. It
    differs from one by the slope's own sensitivity to that one-unit step, which is the mixed
    condition number of the slope with respect to the point.
    """
    layer = _layer()
    transformed = jnp.nonzero(1 - jnp.arange(_DIM) % 2)[0]

    def slopes(sample: jax.Array) -> jax.Array:
        jacobian = jax.jacfwd(lambda point: direction(layer, point[None])[0][0])(sample)
        return jnp.diagonal(jacobian)[transformed]

    with jax.enable_x64(True):
        inside = jnp.nextafter(jnp.float64(bound), jnp.float64(0.0))
        x = jnp.full((_DIM,), 0.5, jnp.float64).at[transformed].set(inside)
        condition = mixed_condition_number(slopes, x)
        assert_forward_error(
            slopes(x),
            jnp.ones(transformed.shape, jnp.float64),
            condition=condition,
            what="slope just inside the range boundary",
        )


@_DIRECTIONS
def test_layer_gradients_are_finite_inside_outside_and_at_the_boundary(
    direction: Direction,
) -> None:
    """Weight and input gradients of both directions are finite on the whole line."""
    layer = _layer()
    x = jnp.array(
        [
            [0.3, -1.2, 2.0, 0.7],
            [_TAIL_BOUND, -_TAIL_BOUND, _TAIL_BOUND, -_TAIL_BOUND],
            [30.0, -30.0, 4.0, -3.5],
            [-_TAIL_BOUND, 0.0, -_TAIL_BOUND, _TAIL_BOUND],
        ]
    )

    def scalar(module: nnx.Module, points: jax.Array) -> jax.Array:
        y, log_det = direction(module, points)
        return jnp.sum(y) + jnp.sum(log_det)

    weight_gradient = nnx.grad(scalar)(layer, x)
    input_gradient = jax.grad(lambda points: scalar(layer, points))(x)
    for leaf in jax.tree.leaves(weight_gradient):
        assert jnp.all(jnp.isfinite(leaf))
    assert jnp.all(jnp.isfinite(input_gradient))


@_DIRECTIONS
def test_zero_conditioner_output_gives_the_identity(direction: Direction) -> None:
    """All-zero spline parameters are the identity map on the whole line."""
    layer = _layer()
    layer.param_out.kernel[...] = jnp.zeros_like(layer.param_out.kernel[...])
    layer.param_out.bias[...] = jnp.zeros_like(layer.param_out.bias[...])
    x = _inside_points()
    y, _ = direction(layer, x)
    assert_forward_error(y, x, condition=1.0, what="identity spline")


def test_minibatch_log_prob_under_scan_matches_the_reference() -> None:
    """A ``lax.scan`` over minibatches of the split model gives each minibatch's mean log-prob."""
    flow = _flow()
    x = _inside_points()
    batches = x.reshape(2, _BATCH // 2, _DIM)
    weights, rebuild = _weights_and_rebuild(flow)

    def step(carry: None, points: jax.Array) -> tuple[None, jax.Array]:
        return carry, jnp.mean(rebuild(weights).log_prob(points))

    _, scanned = jax.lax.scan(step, None, batches)

    def reference(all_points: jax.Array, new_weights: nnx.State) -> jax.Array:
        model = rebuild(new_weights)

        def one_batch(points: jax.Array) -> jax.Array:
            z, _ = model.forward(points)
            base = jnp.sum(jax.scipy.stats.norm.logpdf(z), axis=-1)
            return jnp.mean(base + _jacobian_log_det(_forward, model, points))

        return jnp.stack([one_batch(points) for points in all_points])

    with jax.enable_x64(True):
        batches_64 = jnp.asarray(batches, jnp.float64)
        expected = reference(batches_64, weights)
        condition = mixed_condition_number(reference, batches_64, weights)
    assert_forward_error(scanned, expected, condition=condition, what="scanned mean log-prob")
