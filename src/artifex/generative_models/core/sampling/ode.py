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


def euler_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
) -> StateT:
    """Take one first-order explicit Euler step over a PyTree state."""
    vector_field = vector_field_fn(state, t)
    return jax.tree.map(lambda s, k: s + dt * k, state, vector_field)


def midpoint_step(
    state: StateT,
    t: TimeScalar,
    dt: TimeScalar,
    vector_field_fn: Callable[[StateT, Any], StateT],
) -> StateT:
    """Take one second-order explicit midpoint (RK2) step over a PyTree state."""
    half_dt = 0.5 * dt
    k1 = vector_field_fn(state, t)
    mid_state = jax.tree.map(lambda s, d1: s + half_dt * d1, state, k1)
    k2 = vector_field_fn(mid_state, t + half_dt)
    return jax.tree.map(lambda s, d2: s + dt * d2, state, k2)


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
    s2 = jax.tree.map(lambda s, d1: s + 0.5 * dt * d1, state, k1)
    k2 = vector_field_fn(s2, t + 0.5 * dt)
    s3 = jax.tree.map(lambda s, d2: s + 0.75 * dt * d2, state, k2)
    k3 = vector_field_fn(s3, t + 0.75 * dt)
    return jax.tree.map(
        lambda s, d1, d2, d3: s + dt * ((2.0 / 9.0) * d1 + (1.0 / 3.0) * d2 + (4.0 / 9.0) * d3),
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
    half_dt = 0.5 * dt
    k1 = vector_field_fn(state, t)
    s2 = jax.tree.map(lambda s, d1: s + half_dt * d1, state, k1)
    k2 = vector_field_fn(s2, t + half_dt)
    s3 = jax.tree.map(lambda s, d2: s + half_dt * d2, state, k2)
    k3 = vector_field_fn(s3, t + half_dt)
    s4 = jax.tree.map(lambda s, d3: s + dt * d3, state, k3)
    k4 = vector_field_fn(s4, t + dt)
    return jax.tree.map(
        lambda s, d1, d2, d3, d4: s + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4),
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

    k1_curr = vector_field_fn(state, t + 0.5 * dt)
    k2_curr = k1_curr
    for _ in range(num_picard_iters):
        stage1 = jax.tree.map(
            lambda s, d1, d2: s + dt * (a11 * d1 + a12 * d2),
            state,
            k1_curr,
            k2_curr,
        )
        stage2 = jax.tree.map(
            lambda s, d1, d2: s + dt * (a21 * d1 + a22 * d2),
            state,
            k1_curr,
            k2_curr,
        )
        k1_curr = vector_field_fn(stage1, t + c1 * dt)
        k2_curr = vector_field_fn(stage2, t + c2 * dt)

    return jax.tree.map(lambda s, d1, d2: s + 0.5 * dt * (d1 + d2), state, k1_curr, k2_curr)


def ode_sampling(
    vector_field_fn: Callable[[Any, Any], Any],
    init_state: jax.Array,
    t_span: tuple[float, float],
    method: Literal["euler", "midpoint", "rk4"] = "rk4",
    n_steps: int = 100,
    return_trajectory: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Sample from a vector field using fixed-step ODE integration."""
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

    state = init_state
    t = t_start

    trajectory: jax.Array | None = None
    if return_trajectory:
        trajectory = jnp.zeros((n_steps + 1, *init_state.shape)).at[0].set(init_state)

    for i in range(n_steps):
        state = step_fn(state, t, dt, vector_field_fn)
        t = t + dt
        if trajectory is not None:
            trajectory = trajectory.at[i + 1].set(state)

    if trajectory is not None:
        return trajectory, jnp.linspace(t_start, t_end, n_steps + 1)
    return state
