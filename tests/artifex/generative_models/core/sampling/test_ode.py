"""Tests for PyTree ODE steppers and ode_sampling in core.sampling.ode."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import pytest
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.sampling.ode import (
    euler_step,
    gauss_legendre2_step,
    midpoint_step,
    ode_sampling,
    ralston3_step,
    rk4_step,
)


ODEStepper = Callable[
    [
        dict[str, jax.Array],
        float | jax.Array,
        float | jax.Array,
        Callable[[dict[str, jax.Array], float | jax.Array], dict[str, jax.Array]],
    ],
    dict[str, jax.Array],
]


def _coupled_pytree_field(
    state: dict[str, jax.Array],
    t: float | jax.Array,
) -> dict[str, jax.Array]:
    """Non-autonomous PyTree ODE dx/dt = (1 + cos(pi*t))*[-x1, x0], dm/dt = 1 + cos(pi*t)."""
    rate = 1.0 + jnp.cos(jnp.pi * jnp.asarray(t, dtype=state["x"].dtype))
    x = state["x"]
    dx = rate * jnp.stack([-x[..., 1], x[..., 0]], axis=-1)
    dm = jnp.broadcast_to(rate, state["mass"].shape)
    return {"x": dx, "mass": dm}


class TestPyTreeODESteppers:
    """Verify algebraic order conditions, convergence orders, and PyTree support."""

    @pytest.mark.parametrize(
        ("stepper", "exact_degree"),
        [
            (euler_step, 1),
            (midpoint_step, 2),
            (ralston3_step, 3),
            (rk4_step, 4),
            (gauss_legendre2_step, 4),
        ],
    )
    def test_quadrature_algebraic_order_conditions(
        self,
        stepper: Callable[..., jax.Array],
        exact_degree: int,
    ) -> None:
        """Each Runge-Kutta tableau integrates polynomial quadratures t^(q-1) to exact degree p."""
        with jax.enable_x64(True):
            y0 = jnp.zeros((exact_degree,), dtype=jnp.float64)
            powers = jnp.arange(exact_degree, dtype=jnp.float64)
            exact_y1 = 1.0 / (powers + 1.0)
            y1 = stepper(
                y0,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(1.0, dtype=jnp.float64),
                lambda _s, t_s: jnp.power(jnp.asarray(t_s, dtype=jnp.float64), powers),
            )
        assert_forward_error(y1, exact_y1, condition=1.0, what="Runge-Kutta quadrature order")

    @pytest.mark.parametrize(
        ("stepper", "resolutions", "order"),
        [
            (euler_step, (128, 256, 512), 1),
            (midpoint_step, (32, 64, 128), 2),
            (ralston3_step, (16, 32, 64), 3),
            (rk4_step, (16, 32, 64), 4),
            (gauss_legendre2_step, (8, 16, 32), 4),
        ],
    )
    def test_pytree_stepper_convergence_order_with_roy_floor(
        self,
        stepper: ODEStepper,
        resolutions: tuple[int, int, int],
        order: int,
    ) -> None:
        """Each PyTree stepper achieves its theoretical global order under Roy 1% floor admission."""
        with jax.enable_x64(True):
            init = {
                "x": jnp.array([[1.1, -0.6], [-0.3, 1.4]], dtype=jnp.float64),
                "mass": jnp.zeros((2,), dtype=jnp.float64),
            }
            rot = jnp.array(
                [[math.cos(1.0), -math.sin(1.0)], [math.sin(1.0), math.cos(1.0)]],
                dtype=jnp.float64,
            )
            exact_x = init["x"] @ rot.T
            exact_mass = jnp.ones((2,), dtype=jnp.float64)

            def _integrate(chosen_stepper: ODEStepper, n_steps: int) -> float:
                dt = jnp.asarray(1.0 / n_steps, dtype=jnp.float64)
                times = jnp.arange(n_steps, dtype=jnp.float64) * dt
                out, _ = jax.lax.scan(
                    lambda carry, t_k: (
                        chosen_stepper(carry, t_k, dt, _coupled_pytree_field),
                        None,
                    ),
                    init,
                    times,
                )
                err_x = jnp.sum(jnp.abs(out["x"] - exact_x))
                err_m = jnp.sum(jnp.abs(out["mass"] - exact_mass))
                return float(err_x + err_m)

            errors = {n: _integrate(stepper, n) for n in resolutions}
            floor_err = _integrate(rk4_step, 4 * resolutions[-1])

        for n, err_n in errors.items():
            assert 100.0 * floor_err < err_n, (
                f"Roy 1% floor admission violated at N={n}: "
                f"100*F={100.0 * floor_err:.3e} >= {err_n:.3e}"
            )

        n0, n1, n2 = resolutions
        r_coarse = math.log2(errors[n0] / errors[n1])
        r_fine = math.log2(errors[n1] / errors[n2])
        bar_coarse = (floor_err / errors[n0] + floor_err / errors[n1]) / math.log(2.0)
        bar_fine = (floor_err / errors[n1] + floor_err / errors[n2]) / math.log(2.0)
        assert r_coarse >= order - 0.05, f"r_coarse={r_coarse:.4f} +/- {bar_coarse:.2e}"
        assert r_fine >= order - 0.025, f"r_fine={r_fine:.4f} +/- {bar_fine:.2e}"

    def test_gauss_legendre2_rejects_nonpositive_picard_iters(self) -> None:
        """gauss_legendre2_step refuses non-positive Picard iteration counts."""
        with pytest.raises(ValueError, match="num_picard_iters"):
            gauss_legendre2_step(
                jnp.ones((2,)),
                0.0,
                0.1,
                lambda s, _: s,
                num_picard_iters=0,
            )

    @pytest.mark.parametrize("method", ["euler", "midpoint", "rk4"])
    def test_ode_sampling_terminal_and_trajectory_modes(
        self,
        method: Literal["euler", "midpoint", "rk4"],
    ) -> None:
        """ode_sampling integrates across methods and optionally returns full trajectories."""
        x0 = jnp.array([[1.0, 0.0]], dtype=jnp.float32)
        vf = lambda x, _: jnp.stack([-x[:, 1], x[:, 0]], axis=-1)

        terminal = ode_sampling(vf, x0, (0.0, 0.5), method=method, n_steps=16)
        assert isinstance(terminal, jax.Array)
        assert terminal.shape == (1, 2)

        traj, grid = ode_sampling(
            vf,
            x0,
            (0.0, 0.5),
            method=method,
            n_steps=8,
            return_trajectory=True,
        )
        assert traj.shape == (9, 1, 2)
        assert grid.shape == (9,)
        assert jnp.array_equal(traj[0], x0)

    def test_ode_sampling_rejects_unknown_method(self) -> None:
        """ode_sampling raises ValueError for unsupported method names."""
        with pytest.raises(ValueError, match="Unknown method"):
            ode_sampling(
                lambda x, _: x,
                jnp.ones((2,)),
                (0.0, 1.0),
                method="heun",  # type: ignore[arg-type]  # intentional invalid literal to verify runtime rejection
            )
