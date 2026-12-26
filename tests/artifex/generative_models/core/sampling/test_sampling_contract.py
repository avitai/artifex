"""What every sampling function asks of its caller: a key by keyword, and a scalar target.

* **Keys.** The run functions and the SDE steps are pure JAX functions, so each takes
  ``key`` by keyword, with no default and no second way to pass one. The key goes through
  ``substrax.rng.require_key``, the stack's one guard for a pure function's key, so whatever
  is not one key (an ``nnx.Rngs``, ``None``, a batch of keys) is refused with one ``TypeError``
  before any work is done.
* **Targets.** A target is a callable returning the scalar log-density of one position, in the
  space the kernel moves in (blackjax's ``logdensity_fn``). A distribution whose ``log_prob``
  reduces over its event dimensions is a target as ``dist.log_prob``; one that returns a value
  per coordinate or per batch member is refused with the library's own message, as is the
  distribution object itself.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import distrax
import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from artifex.generative_models.core import sampling
from artifex.generative_models.core.distributions.continuous import Normal
from artifex.generative_models.core.sampling import (
    euler_maruyama_step,
    hmc_sampling,
    mala_sampling,
    mcmc_sampling,
    milstein_step,
    nuts_sampling,
    sde_sampling,
)


START = jnp.array([0.5, -0.25])


def unit_log_density(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(x**2)


def drift(x: jax.Array, t: Any) -> jax.Array:
    del t
    return -x


def diffusion(x: jax.Array, t: Any) -> jax.Array:
    del t
    return 0.3 * jnp.ones_like(x)


Chain = Callable[..., jax.Array]

CHAINS: dict[str, Chain] = {
    "hmc": lambda target, start, **key: hmc_sampling(
        target, start, 3, n_burnin=2, step_size=0.3, num_integration_steps=3, **key
    ),
    "nuts": lambda target, start, **key: nuts_sampling(
        target, start, 3, n_burnin=2, step_size=0.3, **key
    ),
    "mala": lambda target, start, **key: mala_sampling(
        target, start, 3, n_burnin=2, step_size=0.3, **key
    ),
    "random walk": lambda target, start, **key: mcmc_sampling(
        target, start, 3, n_burnin=2, step_size=0.3, **key
    ),
}

KEYED: dict[str, Callable[..., Any]] = {
    **{
        name: (lambda run: lambda **key: run(unit_log_density, START, **key))(run)
        for name, run in CHAINS.items()
    },
    "sde": lambda **key: sde_sampling(drift, diffusion, START, (0.0, 1.0), n_steps=4, **key),
    "euler-maruyama step": lambda **key: euler_maruyama_step(
        START, 0.0, 0.1, drift, diffusion, **key
    ),
    "milstein step": lambda **key: milstein_step(START, 0.0, 0.1, drift, diffusion, **key),
}

FUNCTIONS = (
    hmc_sampling,
    nuts_sampling,
    mala_sampling,
    mcmc_sampling,
    sde_sampling,
    euler_maruyama_step,
    milstein_step,
)


# --------------------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda f: f.__name__)
def test_the_key_is_a_required_keyword(function: Callable[..., Any]) -> None:
    key = inspect.signature(function).parameters["key"]
    assert key.kind is inspect.Parameter.KEYWORD_ONLY
    assert key.default is inspect.Parameter.empty


@pytest.mark.parametrize("name", KEYED)
def test_a_call_without_a_key_is_refused(name: str) -> None:
    with pytest.raises(TypeError, match="required keyword-only argument: 'key'"):
        KEYED[name]()


@pytest.mark.parametrize("name", KEYED)
@pytest.mark.parametrize(
    ("not_a_key", "named"),
    [
        (nnx.Rngs(0), r"an nnx\.Rngs"),
        (None, "NoneType"),
        (3, "int"),
        (jnp.zeros(2), "an array of dtype float32"),
        (jax.random.split(jax.random.key(0), 2), "a batch of keys"),
    ],
    ids=["an nnx.Rngs", "None", "an int", "a float array", "a batch of keys"],
)
def test_what_is_not_one_key_is_refused_in_one_way(name: str, not_a_key: Any, named: str) -> None:
    with pytest.raises(TypeError, match=rf"key must be one JAX key.*got {named}"):
        KEYED[name](key=not_a_key)


@pytest.mark.parametrize("name", KEYED)
def test_a_legacy_key_is_a_key_as_it_is_for_jax(name: str) -> None:
    typed = KEYED[name](key=jax.random.key(4))
    legacy = KEYED[name](key=jax.random.PRNGKey(4))
    assert jnp.array_equal(typed, legacy)


def test_nuts_has_no_step_size_of_its_own() -> None:
    step_size = inspect.signature(nuts_sampling).parameters["step_size"]
    assert step_size.default is inspect.Parameter.empty
    with pytest.raises(TypeError, match="step_size"):
        nuts_sampling(unit_log_density, START, 3, key=jax.random.key(0))  # pyright: ignore[reportCallIssue]


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------

CONTRACT = "scalar log-density of one position"


@pytest.mark.parametrize("name", CHAINS)
def test_a_target_with_a_value_per_coordinate_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=CONTRACT) as refusal:
        CHAINS[name](lambda x: -0.5 * x**2, START, key=jax.random.key(0))
    assert "shape (2,)" in str(refusal.value)


@pytest.mark.parametrize("name", CHAINS)
def test_a_distribution_object_is_refused_and_its_log_prob_is_named(name: str) -> None:
    distribution = Normal(loc=jnp.zeros(2), scale=jnp.ones(2))
    with pytest.raises(TypeError, match=r"callable.*log_prob"):
        CHAINS[name](distribution, START, key=jax.random.key(0))


@pytest.mark.parametrize("name", CHAINS)
def test_a_per_coordinate_log_prob_is_refused_and_its_explicit_sum_accepted(name: str) -> None:
    distribution = Normal(loc=jnp.zeros(2), scale=jnp.ones(2))
    with pytest.raises(ValueError, match=CONTRACT):
        CHAINS[name](distribution.log_prob, START, key=jax.random.key(0))
    draws = CHAINS[name](lambda x: distribution.log_prob(x).sum(), START, key=jax.random.key(0))
    assert draws.shape == (3, 2)
    assert bool(jnp.all(jnp.isfinite(draws)))


@pytest.mark.parametrize("name", CHAINS)
def test_a_log_prob_that_reduces_over_its_event_is_a_target_as_it_is(name: str) -> None:
    """The form a distribution with event dimensions takes: no sampler change is needed."""
    event = distrax.Independent(distrax.Normal(jnp.zeros(2), jnp.ones(2)), 1)
    assert event.event_shape == (2,)
    draws = CHAINS[name](event.log_prob, START, key=jax.random.key(0))
    assert draws.shape == (3, 2)
    assert bool(jnp.all(jnp.isfinite(draws)))


@pytest.mark.parametrize("name", CHAINS)
def test_a_batch_of_distributions_is_not_one_target(name: str) -> None:
    batch = distrax.Normal(jnp.zeros(2), jnp.ones(2))
    assert batch.batch_shape == (2,)
    with pytest.raises(ValueError, match=CONTRACT):
        CHAINS[name](batch.log_prob, START, key=jax.random.key(0))


@pytest.mark.parametrize("name", CHAINS)
def test_an_integer_position_is_refused(name: str) -> None:
    with pytest.raises(TypeError, match="real floating-point.*int32"):
        CHAINS[name](lambda x: -0.5 * jnp.sum(x**2), jnp.array([1, 2]), key=jax.random.key(0))


@pytest.mark.parametrize("name", CHAINS)
def test_an_integer_valued_target_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=CONTRACT):
        CHAINS[name](lambda x: jnp.sum(x).astype(jnp.int32), START, key=jax.random.key(0))


@pytest.mark.parametrize("name", CHAINS)
def test_a_complex_position_is_refused_and_two_real_coordinates_are_named(name: str) -> None:
    start = jnp.array([0.5 + 0.1j, -0.25j])
    with pytest.raises(TypeError, match=r"real floating-point.*complex64.*two real coordinates"):
        CHAINS[name](lambda z: -0.5 * jnp.sum(jnp.abs(z) ** 2), start, key=jax.random.key(0))


@pytest.mark.parametrize("name", CHAINS)
def test_a_complex_valued_target_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=CONTRACT) as refusal:
        CHAINS[name](lambda x: jnp.sum(x) * (1.0 + 1.0j), START, key=jax.random.key(0))
    assert "complex64" in str(refusal.value)


def test_a_target_returning_a_python_float_is_a_scalar_target() -> None:
    draws = mcmc_sampling(lambda x: 0.0, START, 3, key=jax.random.key(0), n_burnin=0)
    assert draws.shape == (3, 2)


@pytest.mark.parametrize("name", CHAINS)
def test_a_constrained_variable_is_sampled_in_unconstrained_form(name: str) -> None:
    """A positive variable ``s = exp(z)``: the target is its density in ``z``, Jacobian included."""

    def log_density_of_z(z: jax.Array) -> jax.Array:
        s = jnp.exp(z)
        return jnp.sum(-s + z)  # Exponential(1) in s, plus log |ds/dz| = z

    draws = CHAINS[name](log_density_of_z, jnp.zeros(2), key=jax.random.key(0))
    assert bool(jnp.all(jnp.exp(draws) > 0))
    assert bool(jnp.all(jnp.isfinite(draws)))


@pytest.mark.parametrize("name", CHAINS)
def test_the_target_check_holds_inside_jit_and_vmap(name: str) -> None:
    run = CHAINS[name]
    keys = jax.random.split(jax.random.key(0), 2)
    draws = jax.jit(jax.vmap(lambda key: run(unit_log_density, START, key=key)))(keys)
    assert draws.shape == (2, 3, 2)
    with pytest.raises(ValueError, match=CONTRACT):
        jax.jit(lambda key: run(lambda x: -0.5 * x**2, START, key=key))(keys[0])


# --------------------------------------------------------------------------------------
# The surface
# --------------------------------------------------------------------------------------


def test_the_package_exports() -> None:
    assert sorted(sampling.__all__) == [
        "ClassifierFreeGuidance",
        "CleanEstimateProjector",
        "ContinuousTimeSchedule",
        "DDIMStep",
        "DDPMStep",
        "DPMSolver2MStep",
        "DiffusionSampler",
        "DiffusionSamplerWithEarlyStopping",
        "DiffusionStep",
        "DiscreteTimeSchedule",
        "EDMEulerStep",
        "EDMHeunStep",
        "EulerAncestralStep",
        "FlowEulerStep",
        "KarrasTimeSchedule",
        "SamplerStep",
        "StepInfo",
        "TimeSchedule",
        "VESDEStep",
        "build_diffusion_sampler",
        "convert_discrete_prediction",
        "convert_sigma_prediction",
        "decode_tokens",
        "discrete_timesteps",
        "effective_sample_size",
        "euler_maruyama_step",
        "hmc_sampling",
        "inference_view",
        "make_cfg_inference_fn",
        "make_scaled_sigma_inference_fn",
        "mala_sampling",
        "mcmc_sampling",
        "milstein_step",
        "nuts_sampling",
        "project_clean_estimate",
        "run_in_inference_mode",
        "sample_batch_normal",
        "sample_token",
        "scale_sigma_model_input",
        "sde_sampling",
    ]


@pytest.mark.parametrize("module", ["ancestral", "base"])
def test_the_removed_modules_are_gone(module: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        __import__(f"artifex.generative_models.core.sampling.{module}")
