"""Continuous-time Flow Matching model with shared PyTree ODE integration and log-density."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.math import floor_at

from artifex.generative_models.core.configuration.flow_config import (
    FlowMatchingConfig,
    VALID_FLOW_MATCHING_SOLVERS,
)
from artifex.generative_models.core.sampling.ode import (
    euler_step,
    gauss_legendre2_step,
    midpoint_step,
    ralston3_step,
    rk4_step,
)
from artifex.generative_models.training.utils import (
    extract_model_prediction,
    FLOW_PREDICTION_KEYS,
    reshape_for_broadcast,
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
    t_bcast = reshape_for_broadcast(t_vec, batch_size, x_t.ndim)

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
        unconditional_conditioning: Any | None = None,
        guidance_scale: float | None = None,
    ) -> jax.Array:
        """Evaluate instantaneous velocity field with optional ``2B``-batched CFG.

        Args:
            x_t: Current state tensor of shape ``(batch, ...)``.
            t: Time tensor of shape ``(batch,)`` or scalar in ``[0, 1]``.
            conditioning: Optional conditional context PyTree.
            unconditional_conditioning: Optional null/unconditional context PyTree
                matching ``conditioning``'s structure and shape.
            guidance_scale: Optional override for ``self.config.guidance_scale``.

        Returns:
            Guided or unguided velocity tensor matching ``x_t.shape``.

        Raises:
            ValueError: If ``guidance_scale != 1.0`` and either ``conditioning`` or
                ``unconditional_conditioning`` is omitted.
        """
        scale = self.config.guidance_scale if guidance_scale is None else guidance_scale
        batch_size = x_t.shape[0]
        t_vec = jnp.broadcast_to(jnp.asarray(t, dtype=x_t.dtype), (batch_size,))

        if scale == 1.0:
            pred = self(x_t, t_vec, conditioning=conditioning)
            return prediction_to_velocity(
                pred,
                x_t,
                t_vec,
                prediction_type=self.config.prediction_type,
                time_eps=self.config.time_eps,
            )

        if conditioning is None or unconditional_conditioning is None:
            raise ValueError(
                "conditioning and unconditional_conditioning are both required when "
                f"guidance_scale != 1.0 (got guidance_scale={scale})"
            )

        x_2b = jnp.concatenate([x_t, x_t], axis=0)
        t_2b = jnp.concatenate([t_vec, t_vec], axis=0)
        cond_2b = jax.tree.map(
            lambda c, u: jnp.concatenate([c, u], axis=0),
            conditioning,
            unconditional_conditioning,
        )
        pred_2b = self(x_2b, t_2b, conditioning=cond_2b)
        vel_2b = prediction_to_velocity(
            pred_2b,
            x_2b,
            t_2b,
            prediction_type=self.config.prediction_type,
            time_eps=self.config.time_eps,
        )
        v_cond, v_uncond = jnp.split(vel_2b, 2, axis=0)
        return v_uncond + scale * (v_cond - v_uncond)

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

    def _integrate_pytree(
        self,
        init_carry: tuple[FlowMatchingModel, StateT],
        advance_fn: Callable[
            [ODEStepperFn, FlowMatchingModel, StateT, jax.Array, jax.Array],
            tuple[FlowMatchingModel, StateT],
        ],
        *,
        steps: int,
        solver: str | None,
        reverse: bool = False,
    ) -> tuple[FlowMatchingModel, StateT]:
        """Integrate over ``[0, 1]`` or ``[1, 0]`` avoiding singular endpoints via ``lax.scan``."""
        curr_model, state = init_carry
        dtype = jax.tree.leaves(state)[0].dtype
        stepper, solver_name = self._resolve_solver(solver)
        boundary_name = "rk4" if solver_name is None else solver_name
        step_delta = -1.0 / steps if reverse else 1.0 / steps
        dt = jnp.asarray(step_delta, dtype=dtype)
        t_start = jnp.asarray(1.0 if reverse else 0.0, dtype=dtype)
        singular_left, singular_right = _endpoint_singularities(
            self.config.prediction_type,
            reverse=reverse,
        )

        graphdef, params, mut_state = nnx.split(curr_model, nnx.Param, ...)
        start_idx = 1 if singular_left else 0
        end_idx = (steps - 1) if singular_right else steps
        if singular_left:
            step_mod = nnx.merge(graphdef, params, mut_state)
            step_mod, state = advance_fn(
                lambda s, t_s, dt_s, fn: _open_left_boundary_step(boundary_name, s, t_s, dt_s, fn),
                step_mod,
                state,
                t_start,
                dt,
            )
            _, _, mut_state = nnx.split(step_mod, nnx.Param, ...)

        if end_idx > start_idx:
            interior_times = t_start + jnp.arange(start_idx, end_idx, dtype=dtype) * dt

            def scan_body(
                carry: tuple[nnx.State, StateT],
                t_scalar: jax.Array,
            ) -> tuple[tuple[nnx.State, StateT], None]:
                step_mut, step_state = carry
                step_mod = nnx.merge(graphdef, params, step_mut)
                step_mod, next_state = advance_fn(stepper, step_mod, step_state, t_scalar, dt)
                _, _, next_mut = nnx.split(step_mod, nnx.Param, ...)
                return (next_mut, next_state), None

            (mut_state, state), _ = jax.lax.scan(scan_body, (mut_state, state), interior_times)

        if singular_right:
            t_last = t_start + jnp.asarray(steps - 1, dtype=dtype) * dt
            step_mod = nnx.merge(graphdef, params, mut_state)
            step_mod, state = advance_fn(
                lambda s, t_s, dt_s, fn: _open_right_boundary_step(boundary_name, s, t_s, dt_s, fn),
                step_mod,
                state,
                t_last,
                dt,
            )
            _, _, mut_state = nnx.split(step_mod, nnx.Param, ...)

        return nnx.merge(graphdef, params, mut_state), state

    def integrate(
        self,
        x_init: jax.Array,
        *,
        num_steps: int | None = None,
        solver: str | None = None,
        reverse: bool = False,
        **velocity_kwargs: Any,
    ) -> jax.Array:
        """Integrate the velocity ODE across ``[0, 1]`` in deterministic eval mode.

        Args:
            x_init: Initial state at ``t = 0`` (or ``t = 1`` when ``reverse=True``).
            num_steps: Optional override for ``self.config.num_steps``.
            solver: Optional override for ``self.config.solver`` ('euler', 'midpoint', 'rk4').
            reverse: If ``True``, integrate backward from ``t = 1`` to ``t = 0``.
            **velocity_kwargs: Keyword arguments forwarded to :meth:`velocity`.

        Returns:
            Terminal state tensor with the same shape and dtype as ``x_init``.

        Raises:
            ValueError: If ``num_steps <= 0``, ``solver`` is invalid, or guidance inputs are
                incomplete.
        """
        steps = self.config.num_steps if num_steps is None else int(num_steps)
        if steps <= 0:
            raise ValueError(f"num_steps must be positive, got {steps}")

        eval_self = nnx.view(
            self,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )

        def _advance_x(
            step_fn: ODEStepperFn,
            step_model: FlowMatchingModel,
            curr_x: jax.Array,
            t_scalar: jax.Array,
            dt_scalar: jax.Array,
        ) -> tuple[FlowMatchingModel, jax.Array]:
            def vel_fn(s: jax.Array, t_s: jax.Array) -> jax.Array:
                return step_model.velocity(s, t_s, **velocity_kwargs)

            next_x = step_fn(curr_x, t_scalar, dt_scalar, vel_fn)
            return step_model, next_x

        _, final_x = self._integrate_pytree(
            (eval_self, x_init),
            _advance_x,
            steps=steps,
            solver=solver,
            reverse=reverse,
        )
        return final_x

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
                guidance_scale=1.0,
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
                guidance_scale=1.0,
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

        eval_self = nnx.view(
            self,
            only=nnx.Module,
            raise_if_not_found=False,
            deterministic=True,
            use_running_average=True,
        )

        def _advance_aug(
            step_fn: ODEStepperFn,
            step_model: FlowMatchingModel,
            curr_aug: tuple[jax.Array, jax.Array],
            t_s: jax.Array,
            dt_s: jax.Array,
        ) -> tuple[FlowMatchingModel, tuple[jax.Array, jax.Array]]:
            pure_pair = nnx.split(step_model)

            def aug_rhs(
                state: tuple[jax.Array, jax.Array],
                t_scalar: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                x_curr, _ = state
                return step_model._velocity_and_divergence(
                    x_curr,
                    t_scalar,
                    conditioning,
                    probes,
                    pure_pair,
                )

            return step_model, step_fn(curr_aug, t_s, dt_s, aug_rhs)

        init_delta = jnp.zeros((x1.shape[0],), dtype=x1.dtype)
        _, (x0, delta_logp) = self._integrate_pytree(
            (eval_self, (x1, init_delta)),
            _advance_aug,
            steps=steps,
            solver=cfg.solver,
            reverse=True,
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
