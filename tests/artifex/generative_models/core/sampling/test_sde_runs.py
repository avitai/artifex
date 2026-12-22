"""``sde_sampling`` integrates a fixed grid in one scan, with one key per step.

A fixed-step solver may draw independent Brownian increments (Kidger et al. 2021, "Efficient and
accurate gradients for neural SDEs"); each step's key comes from the run's key in one split, and
the time of step ``i`` is ``t_start + i * dt``. The run is compared with that recursion
evaluated in float64, at the float32 limit for the recursion's condition, and its law with the
scheme's own: for ``dX = -theta X dt + sigma dW`` from a fixed start,
Euler-Maruyama gives exactly ``X_n ~ N(a^n x_0, sigma^2 h (1 - a^(2n)) / (1 - a^2))`` with
``a = 1 - theta h`` (a linear Gaussian recursion; valid for ``theta h`` not in ``{0, 2}``), so
the comparison needs no discretisation tolerance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from substrax.testing import by_package, counted_calls, per_iteration
from substrax.testing.accuracy import (
    assert_forward_error,
    forward_error_ratio,
    THRESHOLD,
    unit_roundoff,
)
from substrax.testing.compiles import expect_compiles
from substrax.testing.jax_calls import JAX_CALL_WEIGHTS

from artifex.generative_models.core.configuration.projection_config import (
    DynamicThresholdConfig,
    StaticThresholdConfig,
)
from artifex.generative_models.core.sampling.sde import (
    euler_maruyama_step,
    milstein_step,
    sde_sampling,
)
from tests.artifex.generative_models.core.sampling.law import dkw_bound, sup_distance


START = jnp.array([1.0, -0.5])
SPAN = (0.25, 1.0)


def drift(x: jax.Array, t: jax.Array) -> jax.Array:
    return -x * (1.0 + t)


def diffusion(x: jax.Array, t: jax.Array) -> jax.Array:
    return 0.3 * (1.0 + jnp.abs(x)) * (2.0 - t)


def diffusion_gradient(x: jax.Array, t: jax.Array) -> jax.Array:
    return 0.3 * jnp.sign(x) * (2.0 - t)


class Reference(NamedTuple):
    """The recursion evaluated in float64, and how sensitive each of its states is."""

    path: np.ndarray
    conditions: np.ndarray


def _reference(key: jax.Array, n_steps: int, *, milstein: bool) -> Reference:
    """The documented recursion in float64 NumPy, with the draws the run makes.

    One key per step from one split, the time of step ``i`` as ``t_start + i * dt``, and each
    increment ``sqrt(dt)`` times the standard normal that key gives. Nothing here calls the
    functions under test.

    The condition of state ``n`` is that of the recursion as a problem: a relative perturbation
    ``u`` of the terms added at step ``i`` (their summed magnitudes) reaches state ``n``
    multiplied by the later steps' derivatives, so the condition is the sum over ``i`` of
    ``magnitudes_i * prod_{j > i} |d x_{j+1} / d x_j|`` over the size of state ``n`` (the running
    condition of a recurrence; Higham, *Accuracy and Stability of Numerical Algorithms*, ch. 3).
    Every quantity in it comes from this float64 evaluation.

    The number of steps is in it because it is the size of the problem, as a matrix's
    dimension is: the problem is the n-step map the scheme defines, the reference is that map
    in float64, and what is tested is that each way of running it computes the map to the
    float32 limit. The condition is the same whichever implementation runs.
    """
    t_start, t_end = SPAN
    dt = (t_end - t_start) / n_steps
    keys = jax.random.split(key, n_steps)
    state = np.asarray(START, np.float64)
    path, carried, conditions = [state], np.zeros_like(state), [1.0]
    for index in range(n_steps):
        time = t_start + index * dt
        increment = math.sqrt(dt) * np.asarray(
            jax.random.normal(keys[index], START.shape), np.float64
        )
        slope = 0.3 * np.sign(state) * (2.0 - time)
        value = 0.3 * (1.0 + np.abs(state)) * (2.0 - time)
        terms = [state, -state * (1.0 + time) * dt, value * increment]
        derivative = 1.0 - (1.0 + time) * dt + slope * increment
        if milstein:
            terms.append(0.5 * value * slope * (increment**2 - dt))
            derivative = derivative + 0.5 * slope * slope * (increment**2 - dt)
        magnitudes = sum(np.abs(term) for term in terms)
        carried = carried * np.abs(derivative) + magnitudes
        state = sum(terms)
        path.append(state)
        condition = float(carried.sum() / np.abs(state).sum())
        # At least 1: the last step's own terms already sum to at least the state's size.
        assert condition > 1.0 - THRESHOLD * unit_roundoff(np.float64), condition
        conditions.append(max(1.0, condition))
    return Reference(np.stack(path), np.asarray(conditions))


def _eagerly(key: jax.Array, n_steps: int, *, milstein: bool) -> jax.Array:
    """The steps applied one by one from Python, each its own call."""
    t_start, t_end = SPAN
    dt = (t_end - t_start) / n_steps
    keys = jax.random.split(key, n_steps)
    state = START
    for index in range(n_steps):
        time = t_start + jnp.asarray(index) * dt
        if milstein:
            state = milstein_step(state, time, dt, drift, diffusion, key=keys[index])
        else:
            state = euler_maruyama_step(state, time, dt, drift, diffusion, key=keys[index])
    return state


SCHEMES = {
    "euler_maruyama": {"milstein": False, "gradient": None},
    "milstein": {"milstein": True, "gradient": None},
    "milstein with its derivative given": {"milstein": True, "gradient": diffusion_gradient},
}


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("n_steps", [7, 50])
def test_a_run_is_the_recursion_on_the_grid_with_one_key_per_step(
    scheme: str, n_steps: int
) -> None:
    """Every way of running it, against the float64 recursion, at the float32 limit.

    The scan, the scan under ``jax.jit``, a row of ``jax.vmap`` and the steps called one by one
    are each compared with the reference; none is compared with another.
    """
    milstein, gradient = SCHEMES[scheme]["milstein"], SCHEMES[scheme]["gradient"]
    method = "milstein" if milstein else "euler_maruyama"
    key = jax.random.key(2)
    reference = _reference(key, n_steps, milstein=milstein)

    def run(key: jax.Array) -> jax.Array:
        return sde_sampling(
            drift, diffusion, START, SPAN, key=key, n_steps=n_steps, method=method,
            diffusion_grad_fn=gradient,
        )  # fmt: skip

    path, times = sde_sampling(
        drift, diffusion, START, SPAN, key=key, n_steps=n_steps, method=method,
        diffusion_grad_fn=gradient, return_trajectory=True,
    )  # fmt: skip
    finals = {
        "the scan": run(key),
        "the scan under jit": jax.jit(run)(key),
        "a row of vmap": jax.vmap(run)(jnp.stack([key, jax.random.key(9)]))[0],
        "the steps one by one": _eagerly(key, n_steps, milstein=milstein),
    }
    for what, final in finals.items():
        assert_forward_error(
            final, reference.path[-1], condition=reference.conditions[-1], what=what
        )

    assert path.shape == (n_steps + 1, 2)
    np.testing.assert_array_equal(np.asarray(path[0]), np.asarray(START))
    np.testing.assert_array_equal(np.asarray(path[-1]), np.asarray(finals["the scan"]))
    for index in range(1, n_steps + 1):
        assert_forward_error(
            path[index],
            reference.path[index],
            condition=reference.conditions[index],
            what=f"state {index} of the path",
        )
    assert_forward_error(
        times,
        np.linspace(SPAN[0], SPAN[1], n_steps + 1),
        condition=1.0,
        what="the time grid",
    )


def test_a_run_with_another_keys_noise_fails_the_comparison() -> None:
    """Control: the comparison above refuses a run made with other keys."""
    n_steps = 7
    reference = _reference(jax.random.key(2), n_steps, milstein=False)
    other = sde_sampling(drift, diffusion, START, SPAN, key=jax.random.key(3), n_steps=n_steps)
    ratio = forward_error_ratio(other, reference.path[-1], condition=reference.conditions[-1])
    assert ratio > THRESHOLD


def test_a_run_whose_time_is_one_step_late_fails_the_comparison() -> None:
    """Control: the comparison refuses a run whose every step is given the next step's time."""
    n_steps = 50
    reference = _reference(jax.random.key(2), n_steps, milstein=False)
    dt = (SPAN[1] - SPAN[0]) / n_steps
    late = sde_sampling(
        drift, diffusion, START, (SPAN[0] + dt, SPAN[1] + dt), key=jax.random.key(2),
        n_steps=n_steps,
    )  # fmt: skip
    ratio = forward_error_ratio(late, reference.path[-1], condition=reference.conditions[-1])
    assert ratio > THRESHOLD


def test_the_same_key_repeats_a_run_and_another_key_changes_it() -> None:
    def run(seed: int) -> jax.Array:
        return sde_sampling(drift, diffusion, START, SPAN, key=jax.random.key(seed), n_steps=5)

    assert jnp.array_equal(run(1), run(1))
    assert not jnp.array_equal(run(1), run(2))


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown method"):
        sde_sampling(drift, diffusion, START, SPAN, key=jax.random.key(0), method="heun")  # pyright: ignore[reportArgumentType]


def test_a_run_compiles_maps_over_keys_and_differentiates() -> None:
    def run(key: jax.Array) -> jax.Array:
        return sde_sampling(drift, diffusion, START, SPAN, key=key, n_steps=6)

    key = jax.random.key(4)
    keys = jax.random.split(key, 3)
    # What a compiled or mapped run returns is compared with the float64 recursion above.
    assert jax.jit(run)(key).shape == (2,)
    mapped = jax.vmap(run)(keys)
    assert mapped.shape == (3, 2)
    assert not jnp.array_equal(mapped[0], mapped[1])

    def final_sum(rate: jax.Array) -> jax.Array:
        return sde_sampling(
            lambda x, t: -rate * x, diffusion, START, SPAN, key=key, n_steps=6
        ).sum()

    assert bool(jnp.isfinite(jax.grad(final_sum)(jnp.array(1.0))))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "first call under jit"])
def test_a_longer_run_adds_no_python_work_per_step(compiled: bool) -> None:
    """The loop is a ``lax.scan``: a step adds no dispatch of a compiled function from Python."""

    def count(n_steps: int) -> dict[str, int]:
        def run(key: jax.Array) -> jax.Array:
            return sde_sampling(drift, diffusion, START, SPAN, key=key, n_steps=n_steps)

        call = jax.jit(run) if compiled else run
        with counted_calls(by_package("artifex"), weights=JAX_CALL_WEIGHTS) as counts:
            jax.block_until_ready(call(jax.random.key(0)))
        return {name: counts[name] for name in ("jit_dispatch", "artifex")}

    # An eager ``lax.scan`` is compiled once per length; both lengths are run once first.
    count(4)
    count(12)
    assert per_iteration(count, short=4, long=12) == {}


def test_a_compiled_run_is_compiled_once_for_every_key() -> None:
    compiled = jax.jit(lambda key: sde_sampling(drift, diffusion, START, SPAN, key=key, n_steps=6))
    jax.block_until_ready(compiled(jax.random.key(0)))
    with expect_compiles(0):
        jax.block_until_ready(compiled(jax.random.key(1)))


# --------------------------------------------------------------------------------------
# The law of Euler-Maruyama on an Ornstein-Uhlenbeck process
# --------------------------------------------------------------------------------------

PATHS = 20_000
THETA, SIGMA, STEP, STEPS, X0 = 1.0, 0.7, 0.01, 100, 1.0


def _final_states() -> np.ndarray:
    keys = jax.random.split(jax.random.key(7), PATHS)

    def run(key: jax.Array) -> jax.Array:
        return sde_sampling(
            lambda x, t: -THETA * x,
            lambda x, t: SIGMA * jnp.ones_like(x),
            jnp.array([X0]),
            (0.0, STEPS * STEP),
            key=key,
            n_steps=STEPS,
        )

    return np.asarray(jax.jit(jax.vmap(run))(keys)[:, 0])


def _scheme_law(scale: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    contraction = 1.0 - THETA * STEP
    assert THETA * STEP not in (0.0, 2.0)
    mean = contraction**STEPS * X0
    variance = SIGMA**2 * STEP * (1 - contraction ** (2 * STEPS)) / (1 - contraction**2)
    return stats.norm(mean, scale * math.sqrt(variance)).cdf


def test_euler_maruyama_paths_follow_the_schemes_own_law() -> None:
    assert sup_distance(_final_states(), _scheme_law()) < dkw_bound(PATHS)


def test_a_law_a_fifth_too_wide_is_rejected() -> None:
    """Control: the comparison resolves a standard deviation 1.2 times off."""
    assert sup_distance(_final_states(), _scheme_law(scale=1.2)) > 2 * dkw_bound(PATHS)


def test_sde_sampling_gives_the_projector_both_scales_at_the_end_of_each_step() -> None:
    """``alpha_fn`` and ``sigma_fn`` are read at each step's end time, one value per row."""
    seen: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def record(
        x: jax.Array,
        *,
        t: jax.Array | None = None,
        alpha: jax.Array | None = None,
        sigma: jax.Array | None = None,
    ) -> jax.Array:
        jax.debug.callback(
            lambda tt, aa, ss: seen.append((np.asarray(tt), np.asarray(aa), np.asarray(ss))),
            t,
            alpha,
            sigma,
        )
        return x

    def signal(time: jax.Array) -> jax.Array:
        return jnp.exp(-time)

    def noise(time: jax.Array) -> jax.Array:
        return -jnp.expm1(-time)

    jax.block_until_ready(
        jax.jit(
            lambda key: sde_sampling(
                lambda x, t: -x,
                lambda x, t: jnp.full_like(x, 0.1),
                jnp.zeros((3, 2), dtype=jnp.float32),
                (0.0, 1.0),
                key=key,
                n_steps=4,
                state_projection=record,
                alpha_fn=signal,
                sigma_fn=noise,
            )
        )(jax.random.key(3))
    )
    assert [float(t[0]) for t, _, _ in seen] == [0.25, 0.5, 0.75, 1.0]
    for t, alpha, sigma in seen:
        assert t.shape == alpha.shape == sigma.shape == (3,)
        np.testing.assert_array_equal(alpha, signal(jnp.asarray(t[0])))
        np.testing.assert_array_equal(sigma, noise(jnp.asarray(t[0])))


def test_sde_sampling_state_projection_enforces_constraints_under_strict_and_jit() -> None:
    """sde_sampling enforces StaticThresholdConfig and callable state_projection."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        init = jnp.array([[2.0, -3.0], [-2.5, 1.5]], dtype=jnp.float64)
        key = jax.random.key(11)
        box = StaticThresholdConfig(min_value=-0.5, max_value=0.5)

        def drift_strict(x: jax.Array, t: jax.Array) -> jax.Array:
            return -x * (jnp.ones((), dtype=x.dtype) + t)

        def diff_strict(x: jax.Array, t: jax.Array) -> jax.Array:
            return (
                jnp.asarray(0.4, dtype=x.dtype)
                * (jnp.ones((), dtype=x.dtype) + jnp.abs(x))
                * (jnp.asarray(2.0, dtype=x.dtype) - t)
            )

        traj, _times = sde_sampling(
            drift_strict,
            diff_strict,
            init,
            (0.0, 1.0),
            key=key,
            n_steps=8,
            return_trajectory=True,
            state_projection=box,
        )
        assert traj.shape == (9, 2, 2)
        assert bool(jnp.all(traj[1:] >= -0.5 - 1e-12))
        assert bool(jnp.all(traj[1:] <= 0.5 + 1e-12))

        def nonneg_sum_proj(
            x: jax.Array,
            *,
            t: jax.Array | None = None,
            alpha: jax.Array | None = None,
            sigma: jax.Array | None = None,
        ) -> jax.Array:
            assert t is not None and alpha is None and sigma is not None
            assert t.shape == (2,) and sigma.shape == (2,)
            return jnp.maximum(x, jnp.zeros((), dtype=x.dtype))

        compiled = jax.jit(
            lambda k: sde_sampling(
                drift_strict,
                diff_strict,
                init,
                (0.0, 1.0),
                key=k,
                n_steps=6,
                state_projection=nonneg_sum_proj,
                sigma_fn=lambda t: jnp.ones((), dtype=t.dtype) - t,
            )
        )
        out1 = jax.block_until_ready(compiled(key))
        assert bool(jnp.all(out1 >= 0.0))
        with expect_compiles(0):
            out2 = jax.block_until_ready(compiled(jax.random.key(12)))
        assert bool(jnp.all(out2 >= 0.0))

        grad_init = jax.grad(
            lambda z: jnp.sum(
                sde_sampling(
                    drift_strict,
                    diff_strict,
                    z,
                    (0.0, 1.0),
                    key=key,
                    n_steps=6,
                    state_projection=nonneg_sum_proj,
                    sigma_fn=lambda t: jnp.ones((), dtype=t.dtype) - t,
                )
                ** 2
            )
        )(init)
        assert bool(jnp.all(jnp.isfinite(grad_init)))

        # Milstein scheme + state_projection stays feasible under strict + debug_nans.
        out_milstein = sde_sampling(
            drift_strict,
            diff_strict,
            init,
            (0.0, 1.0),
            key=key,
            n_steps=6,
            method="milstein",
            state_projection=box,
        )
        assert bool(jnp.all(out_milstein >= -0.5 - 1e-12))
        assert bool(jnp.all(out_milstein <= 0.5 + 1e-12))

        # Scalar 0D init_state with DynamicThresholdConfig preserves () shape inside lax.scan.
        out_scalar = sde_sampling(
            drift_strict,
            diff_strict,
            jnp.asarray(2.0, dtype=jnp.float64),
            (0.0, 1.0),
            key=key,
            n_steps=4,
            state_projection=DynamicThresholdConfig(percentile=95.0),
        )
        assert out_scalar.shape == ()
        assert bool(jnp.isfinite(out_scalar))
        assert abs(float(out_scalar)) <= 1.0 + 1e-12

    # Terminal t_next must never overshoot t_end=1.0 by 1 ULP in float32 (n_steps=7) under
    # boundary-defined sigma_fn(t) = sqrt(1 - t) with debug_nans(True).
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        out_f32 = sde_sampling(
            lambda x, t: -x,
            lambda x, t: jnp.asarray(0.2, dtype=x.dtype) * jnp.ones_like(x),
            jnp.array([[1.0, -1.0]], dtype=jnp.float32),
            (0.0, 1.0),
            key=jax.random.key(19),
            n_steps=7,
            state_projection=lambda x, *, t=None, alpha=None, sigma=None: (
                x / (jnp.ones((), dtype=x.dtype) + sigma[:, None])
            ),
            sigma_fn=lambda t: jnp.sqrt(jnp.ones((), dtype=t.dtype) - t),
        )
        assert out_f32.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(out_f32)))
