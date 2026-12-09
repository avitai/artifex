# ODE Integration & Sampling

**Module:** `artifex.generative_models.core.sampling.ode`

**Source:** `src/artifex/generative_models/core/sampling/ode.py`

## Overview

PyTree-polymorphic ordinary differential equation (ODE) Runge-Kutta steppers and fixed-grid
`jax.lax.scan` integration utilities. Every stepper operates on arbitrary JAX PyTrees (single
arrays, tuples of `(x_t, log_prob)` for continuous normalizing flow density integration, or
structured dictionaries), allowing `FlowMatchingModel.integrate`, `FlowMatchingModel.log_prob`,
and `ode_sampling` to share a single verified numerical integration layer.

## Steppers & Sampling Utilities

- **`euler_step(state, t, dt, vector_field_fn)`**: first-order explicit Euler step.
- **`midpoint_step(state, t, dt, vector_field_fn)`**: second-order explicit midpoint (RK2) step.
- **`ralston3_step(state, t, dt, vector_field_fn)`**: third-order explicit Ralston (1962) step evaluating stages in `[t, t + 3/4 dt]` without touching the right endpoint `t + dt`.
- **`rk4_step(state, t, dt, vector_field_fn)`**: classical fourth-order Runge-Kutta step.
- **`gauss_legendre2_step(state, t, dt, vector_field_fn, *, num_picard_iters=5)`**: fourth-order two-stage Gauss-Legendre open-interval collocation step evaluating strictly interior nodes `t + (1/2 +- sqrt(3)/6) dt` via fixed-count Picard iteration (convergent under the non-stiff contraction condition $|dt| L < 2\sqrt{3}$ with bounded explicit stability).
- **`ode_sampling(vector_field_fn, init_state, t_span, method="rk4", n_steps=100, return_trajectory=False)`**: integrate a state across `t_span` using `"euler"`, `"midpoint"`, or `"rk4"`.

## Module Statistics

- **Classes:** 0
- **Functions:** 6
