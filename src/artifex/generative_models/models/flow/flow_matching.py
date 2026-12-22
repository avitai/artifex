"""Continuous-time Flow Matching model with shared PyTree ODE integration and log-density."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.math import floor_at

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration.flow_config import (
    FlowMatchingConfig,
    VALID_FLOW_MATCHING_SOLVERS,
)
from artifex.generative_models.core.configuration.projection_config import CleanEstimateProjection
from artifex.generative_models.core.model_outputs import (
    extract_model_prediction,
    FLOW_PREDICTION_KEYS,
)
from artifex.generative_models.core.sampling.guidance import ClassifierFreeGuidance
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.ode import (
    euler_step,
    gauss_legendre2_step,
    midpoint_step,
    ralston3_step,
    rk4_step,
)
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)


__all__ = ["FlowLogProbConfig", "FlowMatchingModel", "prediction_to_velocity"]

StateT = TypeVar("StateT")
ODEStepperFn = Callable[[Any, jax.Array, jax.Array, Callable[[Any, jax.Array], Any]], Any]

_SOLVER_STEPPERS: dict[str, ODEStepperFn] = {
    "euler": euler_step,
    "midpoint": midpoint_step,
    "rk4": rk4_step,
}


def prediction_to_velocity(
    prediction: jax.Array,
    x_t: jax.Array,
    t: jax.Array,
    *,
    prediction_type: str,
    time_eps: float = 1e-5,
) -> jax.Array:
    """Convert raw model prediction along ``x_t = (1 - t) * x_0 + t * x_1`` into velocity.

    Args:
        prediction: Raw backbone output tensor of shape ``(batch, ...)``.
        x_t: Current state tensor of shape ``(batch, ...)``.
        t: Scalar or ``(batch,)`` time tensor in ``[0, 1]``.
        prediction_type: One of ``'velocity'``, ``'x_start'``, or ``'noise'``.
        time_eps: Positive lower bound on ``1 - t`` and ``t`` denominators for direct
            pointwise velocity calls at ``t = 1`` or ``t = 0``.

    Returns:
        Instantaneous velocity tensor ``v_theta(x_t, t)`` matching ``x_t.shape``.

    Raises:
        ValueError: If ``prediction_type`` is unrecognized.
    """
    if prediction_type == "velocity":
        return prediction

    batch_size = x_t.shape[0]
    t_vec = jnp.broadcast_to(jnp.asarray(t, dtype=x_t.dtype), (batch_size,))
    t_bcast = expand_dims_to_match(t_vec, x_t.ndim)

    if prediction_type == "x_start":
        denom = floor_at(1.0 - t_bcast, time_eps)
        return (prediction - x_t) / denom
    if prediction_type == "noise":
        denom = floor_at(t_bcast, time_eps)
        return (x_t - prediction) / denom

    raise ValueError(f"Unsupported flow prediction_type: '{prediction_type}'")


def _open_left_boundary_step(
    solver_name: str,
    state: StateT,
    t: jax.Array,
    dt: jax.Array,
    rhs_fn: Callable[[StateT, jax.Array], StateT],
) -> StateT:
    """Advance across a step whose starting endpoint ``t`` has a conversion singularity."""
    if solver_name == "euler":
        slope_mid = rhs_fn(state, t + 0.5 * dt)
        return jax.tree.map(lambda s, k: s + dt * k, state, slope_mid)
    if solver_name == "midpoint":
        return gauss_legendre2_step(state, t, dt, rhs_fn, num_picard_iters=2)
    return gauss_legendre2_step(state, t, dt, rhs_fn, num_picard_iters=5)


def _open_right_boundary_step(
    solver_name: str,
    state: StateT,
    t: jax.Array,
    dt: jax.Array,
    rhs_fn: Callable[[StateT, jax.Array], StateT],
) -> StateT:
    """Advance across a step whose terminal endpoint ``t + dt`` has a conversion singularity."""
    if solver_name == "euler":
        return euler_step(state, t, dt, rhs_fn)
    if solver_name == "midpoint":
        return midpoint_step(state, t, dt, rhs_fn)
    return ralston3_step(state, t, dt, rhs_fn)


def _endpoint_singularities(
    pred_type: str,
    *,
    reverse: bool,
) -> tuple[bool, bool]:
    """Identify whether the starting or ending integration boundary has a singular denominator."""
    target_left = "x_start" if reverse else "noise"
    target_right = "noise" if reverse else "x_start"
    return pred_type == target_left, pred_type == target_right


@dataclass(frozen=True, slots=True)
class FlowLogProbConfig:
    """Solver and trace-estimator options for :meth:`FlowMatchingModel.log_prob`.

    Attributes:
        hutchinson_samples: Number of Rademacher trace probes, or ``None`` for exact
            Jacobian trace via ``jax.jacrev``.
        num_steps: Optional override for ``FlowMatchingConfig.num_steps``.
        solver: Optional override for ``FlowMatchingConfig.solver``.
    """

    hutchinson_samples: int | None = None
    num_steps: int | None = None
    solver: str | None = None

    def __post_init__(self) -> None:
        """Validate positive step and probe counts when specified.

        Raises:
            ValueError: If ``hutchinson_samples`` or ``num_steps`` is non-positive.
        """
        if self.hutchinson_samples is not None and self.hutchinson_samples <= 0:
            raise ValueError(f"hutchinson_samples must be positive, got {self.hutchinson_samples}")
        if self.num_steps is not None and self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")


@dataclass(frozen=True, slots=True)
class _UnitIntervalGrid:
    """``steps`` equal steps of ``solver`` across ``[0, 1]``, or ``[1, 0]`` when ``reverse``."""

    steps: int
    solver: str | None
    reverse: bool


class FlowMatchingModel(nnx.Module):
    """Continuous-time Flow Matching generative model (Lipman et al., ICLR 2023).

    Integrates a learned vector field ``dx / dt = v_theta(x, t)`` from Gaussian
    base noise at ``t = 0`` to data at ``t = 1`` using the shared PyTree steppers in
    :mod:`artifex.generative_models.core.sampling.ode` or an injected ``ode_stepper``
    callable, with open-endpoint boundary steps avoiding singular ``1 / (1 - t)`` and
    ``1 / t`` evaluations under ``x_start`` and ``noise`` parameterizations, ``2B``-batched
    classifier-free guidance, and exact or Rademacher-Hutchinson continuous normalizing
    flow log-density evaluation (Grathwohl et al., ICLR 2019).

    Attributes:
        config: Typed ``FlowMatchingConfig``.
        backbone: Wrapped ``nnx.Module`` predicting velocity, clean target, or noise.
        ode_stepper: Optional custom PyTree step callable ``(state, t, dt, rhs_fn) -> state``.
    """

    def __init__(
        self,
        config: FlowMatchingConfig,
        backbone: nnx.Module,
        *,
        ode_stepper: ODEStepperFn | None = None,
    ) -> None:
        """Initialize the Flow Matching model.

        Args:
            config: Typed ``FlowMatchingConfig``.
            backbone: ``nnx.Module`` mapping ``(x, t, *, conditioning=...)`` to predictions.
            ode_stepper: Optional custom step callable ``(state, t, dt, rhs_fn) -> next_state``
                overriding built-in Runge-Kutta solvers in both :meth:`integrate` and
                :meth:`log_prob`.

        Raises:
            TypeError: If ``config`` or ``backbone`` has an invalid type.
        """
        if not isinstance(config, FlowMatchingConfig):
            raise TypeError(f"config must be FlowMatchingConfig, got {type(config).__name__}")
        if not isinstance(backbone, nnx.Module):
            raise TypeError(f"backbone must be an nnx.Module, got {type(backbone).__name__}")

        self.config = config
        self.backbone = backbone
        self.ode_stepper = ode_stepper

    def __call__(
        self,
        x: jax.Array,
        t: jax.Array,
        *,
        conditioning: Any | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Evaluate raw backbone prediction at state ``x`` and time ``t``.

        Args:
            x: State tensor of shape ``(batch, ...)``.
            t: Time tensor of shape ``(batch,)`` or scalar in ``[0, 1]``.
            conditioning: Optional conditioning PyTree forwarded to ``backbone``.
            **kwargs: Additional keyword arguments forwarded to ``backbone``.

        Returns:
            Prediction tensor of shape ``(batch, ...)``.
        """
        batch_size = x.shape[0]
        t_vec = jnp.broadcast_to(jnp.asarray(t, dtype=x.dtype), (batch_size,))
        raw = (
            self.backbone(x, t_vec, conditioning=conditioning, **kwargs)
            if conditioning is not None
            else self.backbone(x, t_vec, **kwargs)
        )
        return extract_model_prediction(
            raw,
            keys=FLOW_PREDICTION_KEYS,
        )

    def velocity(
        self,
        x_t: jax.Array,
        t: jax.Array,
        *,
        conditioning: Any | None = None,
        guidance: ClassifierFreeGuidance | None = None,
    ) -> jax.Array:
        """Evaluate the velocity field, guided by classifier-free guidance when given.

        Guidance combines the raw predictions, which are then converted to a velocity once;
        the conversion is affine in the prediction with the same coefficients for both halves,
        so this equals combining the two velocities.

        Args:
            x_t: Current state tensor of shape ``(batch, ...)``.
            t: Time tensor of shape ``(batch,)`` or scalar in ``[0, 1]``.
            conditioning: Optional conditional context PyTree.
            guidance: Optional classifier-free guidance of the prediction towards
                ``conditioning``.

        Returns:
            Guided or unguided velocity tensor matching ``x_t.shape``.
        """
        batch_size = x_t.shape[0]
        t_vec = jnp.broadcast_to(jnp.asarray(t, dtype=x_t.dtype), (batch_size,))
        prediction = (
            self(x_t, t_vec, conditioning=conditioning)
            if guidance is None
            else guidance(self, x_t, t_vec, conditioning=conditioning)
        )
        return prediction_to_velocity(
            prediction,
            x_t,
            t_vec,
            prediction_type=self.config.prediction_type,
            time_eps=self.config.time_eps,
        )

    def _resolve_solver(self, solver: str | None) -> tuple[ODEStepperFn, str | None]:
        """Return ``(stepper_fn, builtin_solver_name_or_none_for_custom)``."""
        if solver is not None and solver not in VALID_FLOW_MATCHING_SOLVERS:
            raise ValueError(f"solver must be one of {VALID_FLOW_MATCHING_SOLVERS}, got '{solver}'")
        if self.ode_stepper is not None and solver is None:
            return self.ode_stepper, None
        solver_name = self.config.solver if solver is None else solver
        if solver_name not in VALID_FLOW_MATCHING_SOLVERS:
            raise ValueError(
                f"solver must be one of {VALID_FLOW_MATCHING_SOLVERS}, got '{solver_name}'"
            )
        return _SOLVER_STEPPERS[solver_name], solver_name

    def integrate(
        self,
        x_init: jax.Array,
        *,
        num_steps: int | None = None,
        solver: str | None = None,
        reverse: bool = False,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
        **velocity_kwargs: Any,
    ) -> jax.Array:
        """Integrate the velocity ODE across ``[0, 1]`` in deterministic eval mode.

        Args:
            x_init: Initial state at ``t = 0`` (or ``t = 1`` when ``reverse=True``).
            num_steps: Optional override for ``self.config.num_steps``.
            solver: Optional override for ``self.config.solver`` ('euler', 'midpoint', 'rk4').
            reverse: If ``True``, integrate backward from ``t = 1`` to ``t = 0``.
            x0_projection: Optional runtime :class:`CleanEstimateProjector` or declarative
                :data:`CleanEstimateProjection` applied to the clean-endpoint estimate
                ``x1_hat = x_t + (1 - t) * v_t`` at each ODE stage (and to the terminal
                state when ``reverse=False``), re-deriving the projected velocity along the
                linear flow path.
            **velocity_kwargs: Keyword arguments of :meth:`velocity`, such as ``conditioning``
                and ``guidance``. They are traced, so a new guidance scale compiles nothing.

        Returns:
            Terminal state tensor with the same shape and dtype as ``x_init``.

        Raises:
            ValueError: If ``num_steps <= 0`` or ``solver`` is invalid.
        """
        steps = self.config.num_steps if num_steps is None else int(num_steps)
        if steps <= 0:
            raise ValueError(f"num_steps must be positive, got {steps}")

        return run_in_inference_mode(
            _integrate_velocity,
            self,
            x_init,
            velocity_kwargs,
            grid=_UnitIntervalGrid(steps, solver, reverse),
            x0_projection=x0_projection,
        )

    def sample(
        self,
        n_samples: int = 1,
        *,
        rngs: nnx.Rngs,
        conditioning: Any | None = None,
        **integrate_kwargs: Any,
    ) -> jax.Array:
        """Sample from the learned flow by integrating Gaussian noise from ``t = 0`` to ``1``.

        Args:
            n_samples: Number of samples to draw.
            rngs: Call-time NNX RNG container (reads ``rngs.sample()``).
            conditioning: Optional conditional context forwarded to :meth:`velocity`.
            **integrate_kwargs: Additional keyword arguments forwarded to :meth:`integrate`.

        Returns:
            Generated samples of shape ``(n_samples, *self.config.input_shape)``.
        """
        z0 = jax.random.normal(rngs.sample(), (n_samples, *self.config.input_shape))
        x0 = self.config.sample_temperature * z0
        return self.integrate(x0, conditioning=conditioning, **integrate_kwargs)

    def _velocity_and_divergence(
        self,
        x_t: jax.Array,
        t_scalar: jax.Array,
        conditioning: Any | None,
        probes: jax.Array | None,
        pure_model: tuple[nnx.GraphDef[Any], nnx.State],
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(v(x_t, t), div_x v(x_t, t))`` without cross-trace NNX state mutation."""
        graphdef, model_state = pure_model
        batch_size = x_t.shape[0]
        feat_dim = int(np.prod(x_t.shape[1:]))

        def _pure_single_velocity(
            z_single: jax.Array,
            cond_single: Any | None,
        ) -> jax.Array:
            c_batched = (
                None
                if cond_single is None
                else jax.tree.map(lambda leaf: leaf[None, ...], cond_single)
            )
            step_model = nnx.merge(graphdef, model_state)
            return step_model.velocity(
                z_single[None, ...],
                t_scalar,
                conditioning=c_batched,
            )[0]

        if probes is None:

            def _exact_one(x_i: jax.Array, c_i: Any | None) -> tuple[jax.Array, jax.Array]:
                v_i = _pure_single_velocity(x_i, c_i)
                jac = jax.jacrev(lambda z: _pure_single_velocity(z, c_i).reshape(feat_dim))(
                    x_i
                ).reshape(feat_dim, feat_dim)
                return v_i, jnp.trace(jac)

            cond_in_axes = None if conditioning is None else 0
            return jax.vmap(_exact_one, in_axes=(0, cond_in_axes))(x_t, conditioning)

        def _pure_batch_velocity(z: jax.Array) -> jax.Array:
            step_model = nnx.merge(graphdef, model_state)
            return step_model.velocity(
                z,
                t_scalar,
                conditioning=conditioning,
            )

        v_t, vjp_fn = jax.vjp(_pure_batch_velocity, x_t)

        def _probe_trace(eps_k: jax.Array) -> jax.Array:
            (jvp_like,) = vjp_fn(eps_k)
            prod = (eps_k * jvp_like).reshape(batch_size, feat_dim)
            return jnp.sum(prod, axis=-1)

        div_est = jnp.mean(jax.vmap(_probe_trace)(probes), axis=0)
        return v_t, div_est

    def log_prob(
        self,
        x1: jax.Array,
        *,
        conditioning: Any | None = None,
        rngs: nnx.Rngs | None = None,
        config: FlowLogProbConfig | None = None,
    ) -> jax.Array:
        """Compute continuous normalizing flow log-density ``log p_1(x_1)``.

        Integrates ``dx/dt = v(x, t)`` and ``dl/dt = div_x v(x, t)`` backward from
        ``t = 1`` to ``t = 0`` via the shared PyTree ODE steppers (or ``self.ode_stepper``)
        so ``log p_1(x_1) = log p_0(x_0) - int_0^1 div v dt``.

        Note:
            Exact divergence (``config.hutchinson_samples=None``) materializes per-sample
            ``(D, D)`` Jacobians via ``jax.jacrev`` with ``O(B * D^2)`` memory and ``O(D)``
            backward passes per RHS evaluation (suited to low-dimensional ``D``). For
            high-dimensional states, set ``FlowLogProbConfig(hutchinson_samples=K)`` to
            estimate the trace via ``K`` Rademacher vector-Jacobian products in
            ``O(K * B * D)`` memory.

        Args:
            x1: Data samples at ``t = 1`` of shape ``(batch, ...)``.
            conditioning: Optional conditional context PyTree.
            rngs: Required when ``config.hutchinson_samples is not None`` (draws probes).
            config: Optional :class:`FlowLogProbConfig` overriding solver, step count,
                or Hutchinson trace probe count.

        Returns:
            Per-sample log-density array of shape ``(batch,)``.

        Raises:
            ValueError: If ``num_steps <= 0``, ``solver`` is invalid, or
                ``hutchinson_samples`` is provided without ``rngs`` or is ``<= 0``.
        """
        cfg = FlowLogProbConfig() if config is None else config
        steps = self.config.num_steps if cfg.num_steps is None else int(cfg.num_steps)
        if steps <= 0:
            raise ValueError(f"num_steps must be positive, got {steps}")

        probes: jax.Array | None = None
        if cfg.hutchinson_samples is not None:
            if rngs is None:
                raise ValueError("rngs is required when hutchinson_samples is specified")
            probes = jax.random.rademacher(
                rngs.sample(),
                (cfg.hutchinson_samples, *x1.shape),
                dtype=x1.dtype,
            )

        x0, delta_logp = run_in_inference_mode(
            _integrate_log_density,
            self,
            x1,
            conditioning,
            probes,
            grid=_UnitIntervalGrid(steps, cfg.solver, reverse=True),
        )

        feat_dim = int(np.prod(x1.shape[1:]))
        sigma = self.config.sample_temperature
        x0_flat = (x0 / sigma).reshape(x1.shape[0], feat_dim)
        log_p0 = (
            -0.5 * jnp.sum(jnp.square(x0_flat), axis=-1)
            - 0.5 * feat_dim * math.log(2.0 * math.pi)
            - feat_dim * math.log(sigma)
        )
        return log_p0 + delta_logp


Advance = Callable[[ODEStepperFn, FlowMatchingModel, StateT, jax.Array, jax.Array], StateT]


def _resolve_endpoint_singularities(
    prediction_type: str,
    *,
    reverse: bool,
    force_x_start_singularity: bool,
) -> tuple[bool, bool]:
    """Return ``(singular_left, singular_right)`` including optional ``x_start`` projection."""
    singular_left, singular_right = _endpoint_singularities(prediction_type, reverse=reverse)
    if force_x_start_singularity:
        singular_left = singular_left or reverse
        singular_right = singular_right or not reverse
    return singular_left, singular_right


def _scan_interior_steps(
    carry_init: tuple[FlowMatchingModel, StateT],
    advance: Advance[StateT],
    stepper: ODEStepperFn,
    times: jax.Array,
    dt: jax.Array,
) -> StateT:
    """Scan ``stepper`` over interior timestamps ``times`` carrying ``(model, state)``."""

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def interior(
        carry: tuple[FlowMatchingModel, StateT], t: jax.Array
    ) -> tuple[FlowMatchingModel, StateT]:
        mdl, st = carry
        return mdl, advance(stepper, mdl, st, t, dt)

    return interior(carry_init, times)[1]


def _integrate_over_unit_interval(
    model: FlowMatchingModel,
    state: StateT,
    advance: Advance[StateT],
    grid: _UnitIntervalGrid,
    *,
    force_x_start_singularity: bool = False,
) -> StateT:
    """Integrate ``state`` over ``grid``, stepping open across a singular endpoint.

    ``advance(step, model, state, t, dt)`` takes one step of ``step`` from ``t``. The interior
    steps run in one ``nnx.scan`` that carries the model.
    """
    dtype = jax.tree.leaves(state)[0].dtype
    stepper, solver_name = model._resolve_solver(grid.solver)
    boundary_name = "rk4" if solver_name is None else solver_name
    dt = jnp.asarray(-1.0 / grid.steps if grid.reverse else 1.0 / grid.steps, dtype=dtype)
    t_start = jnp.asarray(1.0 if grid.reverse else 0.0, dtype=dtype)
    singular_left, singular_right = _resolve_endpoint_singularities(
        model.config.prediction_type,
        reverse=grid.reverse,
        force_x_start_singularity=force_x_start_singularity,
    )
    if grid.steps == 1 and singular_left and singular_right:
        # Both endpoints are singular on a single-step grid: take one strictly interior
        # open-quadrature step instead of stepping twice across the same interval.
        return advance(partial(_open_left_boundary_step, boundary_name), model, state, t_start, dt)

    first = int(singular_left)
    last = grid.steps - int(singular_right)

    if singular_left:
        state = advance(partial(_open_left_boundary_step, boundary_name), model, state, t_start, dt)
    if last > first:
        times = t_start + jnp.arange(first, last, dtype=dtype) * dt
        state = _scan_interior_steps((model, state), advance, stepper, times, dt)
    if singular_right:
        t_last = t_start + jnp.asarray(grid.steps - 1, dtype=dtype) * dt
        state = advance(partial(_open_right_boundary_step, boundary_name), model, state, t_last, dt)
    return state


def _projected_flow_velocity(
    model: FlowMatchingModel,
    state: jax.Array,
    time: jax.Array,
    velocity_arguments: dict[str, Any],
    x0_projection: CleanEstimateProjection | CleanEstimateProjector,
) -> jax.Array:
    """Project clean endpoint ``x1_hat = x_t + (1 - t) * v_t`` and re-derive velocity."""
    dtype = state.dtype
    one = jnp.ones((), dtype=dtype)
    v_raw = model.velocity(state, time, **velocity_arguments)
    t_vec = jnp.broadcast_to(jnp.asarray(time, dtype=dtype), (state.shape[0],))
    t_bcast = expand_dims_to_match(t_vec, state.ndim)
    x1_hat = state + (one - t_bcast) * v_raw
    x1_proj = project_clean_estimate(x1_hat, x0_projection, t=t_vec, alpha=t_vec, sigma=one - t_vec)
    return prediction_to_velocity(
        x1_proj,
        state,
        t_vec,
        prediction_type="x_start",
        time_eps=model.config.time_eps,
    )


def _integrate_velocity(
    model: FlowMatchingModel,
    x: jax.Array,
    velocity_arguments: dict[str, Any],
    *,
    grid: _UnitIntervalGrid,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Integrate ``dx / dt = velocity(x, t)`` from ``x`` over ``grid``."""

    def advance(
        step: ODEStepperFn, model: FlowMatchingModel, x: jax.Array, t: jax.Array, dt: jax.Array
    ) -> jax.Array:
        def velocity(state: jax.Array, time: jax.Array) -> jax.Array:
            if x0_projection is None:
                return model.velocity(state, time, **velocity_arguments)
            return _projected_flow_velocity(model, state, time, velocity_arguments, x0_projection)

        return step(x, t, dt, velocity)

    result = _integrate_over_unit_interval(
        model,
        x,
        advance,
        grid,
        force_x_start_singularity=x0_projection is not None,
    )
    if x0_projection is not None and not grid.reverse:
        dtype = result.dtype
        batch_size = result.shape[0]
        result = project_clean_estimate(
            result,
            x0_projection,
            t=jnp.ones((batch_size,), dtype=dtype),
            alpha=jnp.ones((batch_size,), dtype=dtype),
            sigma=jnp.zeros((batch_size,), dtype=dtype),
        )
    return result


def _integrate_log_density(
    model: FlowMatchingModel,
    x1: jax.Array,
    conditioning: Any | None,
    probes: jax.Array | None,
    *,
    grid: _UnitIntervalGrid,
) -> tuple[jax.Array, jax.Array]:
    """Integrate ``x`` and the divergence of the velocity backward from ``x1`` over ``grid``."""

    def advance(
        step: ODEStepperFn,
        model: FlowMatchingModel,
        state: tuple[jax.Array, jax.Array],
        t: jax.Array,
        dt: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        pure_model = nnx.split(model)

        def velocity_and_divergence(
            state: tuple[jax.Array, jax.Array], time: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            x, _ = state
            return model._velocity_and_divergence(x, time, conditioning, probes, pure_model)

        return step(state, t, dt, velocity_and_divergence)

    initial = (x1, jnp.zeros((x1.shape[0],), dtype=x1.dtype))
    return _integrate_over_unit_interval(model, initial, advance, grid)
