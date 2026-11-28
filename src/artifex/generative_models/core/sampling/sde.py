"""SDE-based sampling utilities.

This module provides utilities for sampling using stochastic differential
equations (SDEs). SDE-based sampling is useful for score-based generative
models and stochastic processes like Brownian motion.
"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp


Time = jax.Array | float
"""A time: a Python number, or the traced scalar ``sde_sampling`` passes to each step."""

Coefficient = Callable[[jax.Array, Time], jax.Array]
"""A drift, a diffusion or a diffusion derivative: ``f(state, time)``."""


def euler_maruyama_step(
    state: jax.Array,
    t: Time,
    dt: float,
    drift_fn: Coefficient,
    diffusion_fn: Coefficient,
    *,
    key: jax.Array,
) -> jax.Array:
    """Perform a single Euler-Maruyama integration step for an SDE.

    Args:
        state: Current state.
        t: Current time.
        dt: Time step.
        drift_fn: Function defining the drift term.
        diffusion_fn: Function defining the diffusion term.
        key: The step's key.

    Returns:
        New state after the Euler-Maruyama step.
    """
    # Compute the drift and diffusion at the current state and time
    drift = drift_fn(state, t)
    diffusion = diffusion_fn(state, t)

    # Generate Gaussian noise for the diffusion term
    noise = jax.random.normal(key, state.shape)

    # Euler-Maruyama step:
    # dx = f(x,t)dt + g(x,t)dW
    # where dW is Brownian motion increment ~ N(0, dt)
    return state + drift * dt + diffusion * noise * jnp.sqrt(dt)


def milstein_step(
    state: jax.Array,
    t: Time,
    dt: float,
    drift_fn: Coefficient,
    diffusion_fn: Coefficient,
    diffusion_grad_fn: Coefficient | None = None,
    *,
    key: jax.Array,
) -> jax.Array:
    """Perform a single Milstein integration step for an SDE.

    Milstein method provides higher order accuracy than Euler-Maruyama.

    Args:
        state: Current state.
        t: Current time.
        dt: Time step.
        drift_fn: Function defining the drift term.
        diffusion_fn: Function defining the diffusion term.
        diffusion_grad_fn: Function for diffusion gradient with respect to state.
            If None, approximated using finite differences.
        key: The step's key.

    Returns:
        New state after the Milstein step.
    """
    # Compute the drift and diffusion at the current state and time
    drift = drift_fn(state, t)
    diffusion = diffusion_fn(state, t)

    # Generate Gaussian noise for the diffusion term
    noise = jax.random.normal(key, state.shape)
    dw = noise * jnp.sqrt(dt)

    # Basic Euler-Maruyama step
    next_state = state + drift * dt + diffusion * dw

    # Milstein correction term
    if diffusion_grad_fn is not None:
        # Use provided gradient function
        diffusion_grad = diffusion_grad_fn(state, t)
        # Add Milstein correction term
        next_state = next_state + 0.5 * diffusion * diffusion_grad * (dw**2 - dt)
    else:
        # Approximate diffusion gradient using finite differences
        eps = 1e-6
        diffusion_plus = diffusion_fn(state + eps, t)
        diffusion_grad_approx = (diffusion_plus - diffusion) / eps
        # Add Milstein correction term
        next_state = next_state + 0.5 * diffusion * diffusion_grad_approx * (dw**2 - dt)

    return next_state


def sde_sampling(
    drift_fn: Coefficient,
    diffusion_fn: Coefficient,
    init_state: jax.Array,
    t_span: tuple[float, float],
    *,
    key: jax.Array,
    n_steps: int = 100,
    method: Literal["euler_maruyama", "milstein"] = "euler_maruyama",
    return_trajectory: bool = False,
    diffusion_grad_fn: Coefficient | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Sample from an SDE using the specified numerical method.

    Args:
        drift_fn: Function defining the drift term.
        diffusion_fn: Function defining the diffusion term.
        init_state: Initial state.
        t_span: Time span as (t_start, t_end).
        key: The run's key; every step gets a key of its own from it.
        n_steps: Number of integration steps.
        method: Integration method, either "euler_maruyama" or "milstein".
        return_trajectory: Whether to return the entire trajectory.
        diffusion_grad_fn: For Milstein method, function computing diffusion gradient.

    Returns:
        If return_trajectory is False, returns final state after integration.
        If return_trajectory is True, returns (trajectory, time_points) tuple.

    Raises:
        ValueError: If ``method`` names no integration method.
    """
    t_start, t_end = t_span
    dt = (t_end - t_start) / n_steps

    if method not in ("euler_maruyama", "milstein"):
        raise ValueError(f"Unknown method: {method}")

    # One key per step, all from the run's key, and the time from the step's index: no key and
    # no accumulated time is carried through the loop.
    step_keys = jax.random.split(key, n_steps)

    def advance(
        state: jax.Array, step: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array | None]:
        index, step_key = step
        time = t_start + index * dt
        if method == "milstein":
            new_state = milstein_step(
                state, time, dt, drift_fn, diffusion_fn, diffusion_grad_fn, key=step_key
            )
        else:
            new_state = euler_maruyama_step(state, time, dt, drift_fn, diffusion_fn, key=step_key)
        return new_state, (new_state if return_trajectory else None)

    final_state, later_states = jax.lax.scan(advance, init_state, (jnp.arange(n_steps), step_keys))

    if later_states is not None:
        trajectory = jnp.concatenate([init_state[None], later_states])
        return trajectory, jnp.linspace(t_start, t_end, n_steps + 1)
    return final_state
