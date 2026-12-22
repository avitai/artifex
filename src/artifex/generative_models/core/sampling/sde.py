"""SDE-based sampling utilities.

This module provides utilities for sampling using stochastic differential
equations (SDEs). SDE-based sampling is useful for score-based generative
models and stochastic processes like Brownian motion.
"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from substrax.rng import require_key

from artifex.generative_models.core.configuration.projection_config import CleanEstimateProjection
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)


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
    key = require_key(key)
    dtype = state.dtype
    dt_arr = jnp.asarray(dt, dtype=dtype)
    # Compute the drift and diffusion at the current state and time
    drift = drift_fn(state, t)
    diffusion = diffusion_fn(state, t)

    # Generate Gaussian noise for the diffusion term
    noise = jax.random.normal(key, state.shape, dtype=dtype)

    # Euler-Maruyama step:
    # dx = f(x,t)dt + g(x,t)dW
    # where dW is Brownian motion increment ~ N(0, dt)
    return state + drift * dt_arr + diffusion * noise * jnp.sqrt(dt_arr)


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
    """Take one Ito-Milstein step of an SDE with diagonal noise.

    The step is ``x + f dt + g dW + 0.5 * g * dg/dx * (dW**2 - dt)``, of strong order 1 where
    Euler-Maruyama has order 1/2. It is the scheme for commutative noise (diffrax's
    ``ItoMilstein`` states the same requirement): each coordinate's diffusion depends on that
    coordinate alone, as it does for every elementwise ``diffusion_fn``.

    Args:
        state: Current state.
        t: Current time.
        dt: Time step.
        drift_fn: Function defining the drift term.
        diffusion_fn: Function defining the diffusion term.
        diffusion_grad_fn: The derivative of each coordinate's diffusion with respect to that
            coordinate. When ``None``, ``g * dg/dx`` is the Jacobian-vector product of
            ``diffusion_fn`` with its own value (``jax.jvp``), which is exact.
        key: The step's key.

    Returns:
        New state after the Milstein step.
    """
    key = require_key(key)
    dtype = state.dtype
    dt_arr = jnp.asarray(dt, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    drift = drift_fn(state, t)
    diffusion = diffusion_fn(state, t)
    dw = jax.random.normal(key, state.shape, dtype=dtype) * jnp.sqrt(dt_arr)

    if diffusion_grad_fn is not None:
        diffusion_times_gradient = diffusion * diffusion_grad_fn(state, t)
    else:
        _, diffusion_times_gradient = jax.jvp(lambda x: diffusion_fn(x, t), (state,), (diffusion,))

    return (
        state + drift * dt_arr + diffusion * dw + half * diffusion_times_gradient * (dw**2 - dt_arr)
    )


def sde_sampling(  # noqa: PLR0913  # standard SDE sampling kwargs + state_projection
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
    state_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    alpha_fn: Callable[[jax.Array], jax.Array] | None = None,
    sigma_fn: Callable[[jax.Array], jax.Array] | None = None,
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
        state_projection: Optional runtime :class:`CleanEstimateProjector` or declarative
            :data:`CleanEstimateProjection` applied directly to the SDE state ``x_t`` after
            every step, as Projected Diffusion Models do with a fixed Euclidean projection
            onto the feasible set (Christopher et al., NeurIPS 2024). For diffusion/score-SDE
            models that require projecting a denoised clean-endpoint estimate rather than
            noisy intermediate states, apply annealed projection inside ``drift_fn`` or at
            the terminal step.
        alpha_fn: Optional scalar signal-scale schedule ``t -> alpha`` forwarded to
            callable ``state_projection`` projectors, ``alpha`` of
            ``x_t = alpha * x0 + sigma * eps``.
        sigma_fn: Optional scalar noise-scale schedule ``t -> sigma`` forwarded to
            callable ``state_projection`` projectors.

    Returns:
        If return_trajectory is False, returns final state after integration.
        If return_trajectory is True, returns (trajectory, time_points) tuple.

    Raises:
        ValueError: If ``method`` names no integration method.
    """
    key = require_key(key)
    t_start, t_end = t_span
    dt = (t_end - t_start) / n_steps

    if method not in ("euler_maruyama", "milstein"):
        raise ValueError(f"Unknown method: {method}")

    # One key per step, all from the run's key, and the time from the step's index: no key and
    # no accumulated time is carried through the loop.
    dtype = init_state.dtype
    t_start_arr = jnp.asarray(t_start, dtype=dtype)
    t_end_arr = jnp.asarray(t_end, dtype=dtype)
    dt_arr = jnp.asarray(dt, dtype=dtype)
    step_keys = jax.random.split(key, n_steps)

    def advance(
        state: jax.Array, step: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array | None]:
        index, step_key = step
        time = t_start_arr + index.astype(dtype) * dt_arr
        if method == "milstein":
            new_state = milstein_step(
                state, time, dt, drift_fn, diffusion_fn, diffusion_grad_fn, key=step_key
            )
        else:
            new_state = euler_maruyama_step(state, time, dt, drift_fn, diffusion_fn, key=step_key)
        if state_projection is not None:
            t_next = jnp.where(
                index == n_steps - 1,
                t_end_arr,
                t_start_arr + (index + 1).astype(dtype) * dt_arr,
            )
            t_arg = (
                jnp.broadcast_to(t_next, (new_state.shape[0],)) if new_state.ndim >= 1 else t_next
            )

            def scale_at(scale_fn: Callable[[jax.Array], jax.Array] | None) -> jax.Array | None:
                if scale_fn is None:
                    return None
                return jnp.broadcast_to(jnp.asarray(scale_fn(t_next), dtype=dtype), t_arg.shape)

            new_state = project_clean_estimate(
                new_state,
                state_projection,
                t=t_arg,
                alpha=scale_at(alpha_fn),
                sigma=scale_at(sigma_fn),
            )
        return new_state, (new_state if return_trajectory else None)

    final_state, later_states = jax.lax.scan(advance, init_state, (jnp.arange(n_steps), step_keys))

    if later_states is not None:
        trajectory = jnp.concatenate([init_state[None], later_states])
        return trajectory, jnp.linspace(t_start, t_end, n_steps + 1, dtype=dtype)
    return final_state
