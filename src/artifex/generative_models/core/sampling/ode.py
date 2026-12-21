"""ODE integration steppers and sampling utilities over arbitrary JAX PyTrees."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp


StateT = TypeVar("StateT")
TimeScalar = float | jax.Array

__all__ = [
    "euler_step",
    "gauss_legendre2_step",
    "midpoint_step",
    "ode_sampling",
    "ralston3_step",
    "rk4_step",
]

_SQRT3_OVER_6 = math.sqrt(3.0) / 6.0


def _as_leaf_dtype(value: TimeScalar, leaf: jax.Array) -> jax.Array:
    """Cast a scalar time/weight into ``leaf.dtype`` for strict dtype promotion."""
    return jnp.asarray(value, dtype=leaf.dtype)


def _scale_time(t: TimeScalar, dt: TimeScalar, factor: float) -> TimeScalar:
    """Evaluate ``t + factor * dt`` preserving array dtype under strict promotion."""
    if isinstance(t, jax.Array):
        return t + jnp.asarray(factor, dtype=t.dtype) * jnp.asarray(dt, dtype=t.dtype)
    if isinstance(dt, jax.Array):
        return jnp.asarray(t, dtype=dt.dtype) + jnp.asarray(factor, dtype=dt.dtype) * dt
    return t + factor * dt


def euler_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
) -> StateT:
    """Take one first-order explicit Euler step over a PyTree state."""
    vector_field = vector_field_fn(state, t)
    return jax.tree.map(lambda s, k: s + _as_leaf_dtype(dt, s) * k, state, vector_field)


def midpoint_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
) -> StateT:
    """Take one second-order explicit midpoint (RK2) step over a PyTree state."""
    k1 = vector_field_fn(state, t)
    mid_state = jax.tree.map(
        lambda s, d1: s + _as_leaf_dtype(0.5, s) * _as_leaf_dtype(dt, s) * d1, state, k1
    )
    k2 = vector_field_fn(mid_state, _scale_time(t, dt, 0.5))
    return jax.tree.map(lambda s, d2: s + _as_leaf_dtype(dt, s) * d2, state, k2)


def ralston3_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
) -> StateT:
    """Take one third-order Ralston (1962) open-right-endpoint step over a PyTree state.

    Evaluates abscissae ``c = (0, 1/2, 3/4)`` without touching ``t + dt``, preserving
    fourth-order local accuracy on a single boundary step whose right endpoint is singular.
    """
    k1 = vector_field_fn(state, t)
    s2 = jax.tree.map(
        lambda s, d1: s + _as_leaf_dtype(0.5, s) * _as_leaf_dtype(dt, s) * d1, state, k1
    )
    k2 = vector_field_fn(s2, _scale_time(t, dt, 0.5))
    s3 = jax.tree.map(
        lambda s, d2: s + _as_leaf_dtype(0.75, s) * _as_leaf_dtype(dt, s) * d2, state, k2
    )
    k3 = vector_field_fn(s3, _scale_time(t, dt, 0.75))
    return jax.tree.map(
        lambda s, d1, d2, d3: (
            s
            + _as_leaf_dtype(dt, s)
            * (
                _as_leaf_dtype(2.0 / 9.0, s) * d1
                + _as_leaf_dtype(1.0 / 3.0, s) * d2
                + _as_leaf_dtype(4.0 / 9.0, s) * d3
            )
        ),
        state,
        k1,
        k2,
        k3,
    )


def rk4_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
) -> StateT:
    """Take one fourth-order Runge-Kutta (RK4) step over a PyTree state."""
    k1 = vector_field_fn(state, t)
    s2 = jax.tree.map(
        lambda s, d1: s + _as_leaf_dtype(0.5, s) * _as_leaf_dtype(dt, s) * d1, state, k1
    )
    k2 = vector_field_fn(s2, _scale_time(t, dt, 0.5))
    s3 = jax.tree.map(
        lambda s, d2: s + _as_leaf_dtype(0.5, s) * _as_leaf_dtype(dt, s) * d2, state, k2
    )
    k3 = vector_field_fn(s3, _scale_time(t, dt, 0.5))
    s4 = jax.tree.map(lambda s, d3: s + _as_leaf_dtype(dt, s) * d3, state, k3)
    k4 = vector_field_fn(s4, _scale_time(t, dt, 1.0))
    return jax.tree.map(
        lambda s, d1, d2, d3, d4: (
            s
            + (_as_leaf_dtype(dt, s) / _as_leaf_dtype(6.0, s))
            * (d1 + _as_leaf_dtype(2.0, s) * d2 + _as_leaf_dtype(2.0, s) * d3 + d4)
        ),
        state,
        k1,
        k2,
        k3,
        k4,
    )


def gauss_legendre2_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
    *,
    num_picard_iters: int = 5,
) -> StateT:
    """Take one fourth-order open-abscissa 2-stage Gauss-Legendre step via Picard iteration.

    Evaluates only interior nodes ``c = (1/2 - sqrt(3)/6, 1/2 + sqrt(3)/6)`` strictly inside
    ``(t, t + dt)`` (Hammer & Hollingsworth, 1955), avoiding singular left or right endpoints.

    Note:
        Fixed-count Picard functional iteration converges to the implicit 2-stage
        Gauss-Legendre collocation stages under the non-stiff contraction condition
        ``|dt| * L < 1 / ||A||_inf = 2 * sqrt(3)`` (where ``L`` is the state Lipschitz
        constant of ``vector_field_fn``) and inherits an explicit bounded stability region
        rather than the A-stability of a Newton-solved collocation step.
    """
    if num_picard_iters <= 0:
        raise ValueError(f"num_picard_iters must be positive, got {num_picard_iters}")
    c1 = 0.5 - _SQRT3_OVER_6
    c2 = 0.5 + _SQRT3_OVER_6
    a11 = 0.25
    a12 = 0.25 - _SQRT3_OVER_6
    a21 = 0.25 + _SQRT3_OVER_6
    a22 = 0.25

    t1 = _scale_time(t, dt, c1)
    t2 = _scale_time(t, dt, c2)
    k1_curr = vector_field_fn(state, _scale_time(t, dt, 0.5))
    k2_curr = k1_curr
    for _ in range(num_picard_iters):
        stage1 = jax.tree.map(
            lambda s, d1, d2: (
                s
                + _as_leaf_dtype(dt, s)
                * (_as_leaf_dtype(a11, s) * d1 + _as_leaf_dtype(a12, s) * d2)
            ),
            state,
            k1_curr,
            k2_curr,
        )
        stage2 = jax.tree.map(
            lambda s, d1, d2: (
                s
                + _as_leaf_dtype(dt, s)
                * (_as_leaf_dtype(a21, s) * d1 + _as_leaf_dtype(a22, s) * d2)
            ),
            state,
            k1_curr,
            k2_curr,
        )
        k1_curr = vector_field_fn(stage1, t1)
        k2_curr = vector_field_fn(stage2, t2)

    return jax.tree.map(
        lambda s, d1, d2: s + _as_leaf_dtype(0.5, s) * _as_leaf_dtype(dt, s) * (d1 + d2),
        state,
        k1_curr,
        k2_curr,
    )


def ode_sampling(
    vector_field_fn: Callable[[Any, Any], Any],
    init_state: jax.Array,
    t_span: tuple[float, float],
    method: Literal["euler", "midpoint", "rk4"] = "rk4",
    n_steps: int = 100,
    return_trajectory: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Sample from a vector field using fixed-step ``jax.lax.scan`` ODE integration."""
    t_start, t_end = t_span
    dt = (t_end - t_start) / n_steps

    if method == "euler":
        step_fn = euler_step
    elif method == "midpoint":
        step_fn = midpoint_step
    elif method == "rk4":
        step_fn = rk4_step
    else:
        raise ValueError(f"Unknown method: {method}")

    dtype = init_state.dtype
    t_start_arr = jnp.asarray(t_start, dtype=dtype)
    dt_arr = jnp.asarray(dt, dtype=dtype)

    def advance(state: jax.Array, index: jax.Array) -> tuple[jax.Array, jax.Array | None]:
        time = t_start_arr + index.astype(dtype) * dt_arr
        new_state = step_fn(state, time, dt_arr, vector_field_fn)
        return new_state, (new_state if return_trajectory else None)

    final_state, later_states = jax.lax.scan(advance, init_state, jnp.arange(n_steps))

    if later_states is not None:
        trajectory = jnp.concatenate([init_state[None], later_states])
        return trajectory, jnp.linspace(t_start, t_end, n_steps + 1, dtype=dtype)
    return final_state
