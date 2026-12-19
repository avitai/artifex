"""Tests of classifier-free guidance (Ho and Salimans 2022, arXiv 2207.12598).

The guided prediction is ``u + s * (c - u)``, with ``c`` and ``u`` the model's predictions with
and without its condition; k-diffusion's ``make_cfg_model_fn`` and maxdiffusion compute it from
one forward pass on the doubled batch, as this one does.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.sampling import ClassifierFreeGuidance


BATCH = 3
FEATURES = 4
TIMES = jnp.array([0.1, 0.5, 0.9])
CONDITIONING = {
    "scale": jnp.array([0.5, 1.5, -1.0]),
    "shift": jax.random.normal(jax.random.key(1), (BATCH, FEATURES)),
}
UNCONDITIONAL = {"scale": jnp.ones((BATCH,)), "shift": jnp.zeros((BATCH, FEATURES))}


def _predict(x: jax.Array, t: jax.Array, *, conditioning: dict[str, jax.Array]) -> dict:
    """A nonlinear prediction with two outputs, so the combination is checked over a pytree."""
    hidden = jnp.tanh(x * conditioning["scale"][:, None] + t[:, None] + conditioning["shift"])
    return {"mean": hidden, "norm": jnp.sum(hidden**2, axis=-1)}


def _state() -> jax.Array:
    return jax.random.normal(jax.random.key(0), (BATCH, FEATURES))


def _guidance(scale: Any) -> ClassifierFreeGuidance:
    return ClassifierFreeGuidance(unconditional_conditioning=UNCONDITIONAL, scale=scale)


def _guided(guidance: ClassifierFreeGuidance, x: jax.Array) -> dict:
    return guidance(_predict, x, TIMES, conditioning=CONDITIONING)


def _as_float64(tree: Any) -> Any:
    return jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), tree)


def _assert_guides_accurately(result: Any, x: jax.Array, scale: float, what: str) -> None:
    """Hold a float32 guided prediction to the float64 combination's forward-error bound."""
    with jax.enable_x64(True):
        x_64, t_64 = _as_float64(x), _as_float64(TIMES)
        conditional = _predict(x_64, t_64, conditioning=_as_float64(CONDITIONING))
        unconditional = _predict(x_64, t_64, conditioning=_as_float64(UNCONDITIONAL))

        def combine(c: Any, u: Any) -> Any:
            return jax.tree.map(lambda c_leaf, u_leaf: u_leaf + scale * (c_leaf - u_leaf), c, u)

        reference = combine(conditional, unconditional)
        kappa = mixed_condition_number(combine, conditional, unconditional)
    assert_forward_error(result, reference, condition=kappa, what=what)


class TestCombination:
    """The guided prediction against its definition."""

    @pytest.mark.parametrize("scale", [0.0, 1.0, 2.5, 7.5])
    def test_matches_the_float64_combination(self, scale: float) -> None:
        """Every output leaf is ``u + s * (c - u)`` to the float64 combination's bound."""
        x = _state()

        _assert_guides_accurately(_guided(_guidance(scale), x), x, scale, f"scale {scale}")

    def test_scale_zero_is_the_unconditional_prediction(self) -> None:
        """At scale 0, ``u + 0 * (c - u)`` is ``u`` exactly."""
        x = _state()

        guided = _guided(_guidance(0.0), x)

        expected = _predict(x, TIMES, conditioning=UNCONDITIONAL)
        np.testing.assert_array_equal(guided["mean"], expected["mean"])
        np.testing.assert_array_equal(guided["norm"], expected["norm"])

    def test_a_per_sample_scale_guides_each_sample_with_its_own_scale(self) -> None:
        """A ``(batch,)`` scale gives each sample the result of a call at its own scale."""
        x = _state()
        scales = jnp.array([0.0, 1.5, 4.0])

        guided = _guided(_guidance(scales), x)

        for index, scale in enumerate(scales.tolist()):
            expected = _guided(_guidance(scale), x)
            for name in ("mean", "norm"):
                np.testing.assert_array_equal(guided[name][index], expected[name][index])

    def test_a_bfloat16_prediction_stays_in_bfloat16(self) -> None:
        """A float32 scale is cast to the prediction's dtype, never promoting it."""

        def predict_bfloat16(x: jax.Array, t: jax.Array, *, conditioning: Any) -> Any:
            return jax.tree.map(
                lambda leaf: leaf.astype(jnp.bfloat16), _predict(x, t, conditioning=conditioning)
            )

        guided = _guidance(jnp.asarray(2.0, jnp.float32))(
            predict_bfloat16, _state(), TIMES, conditioning=CONDITIONING
        )

        assert {leaf.dtype for leaf in jax.tree.leaves(guided)} == {jnp.dtype(jnp.bfloat16)}


class TestForwardPass:
    """One forward pass on the doubled batch, conditional half first."""

    def test_the_model_is_called_once_on_both_halves(self) -> None:
        """The model sees ``[x; x]``, ``[t; t]`` and ``[conditioning; unconditional]``."""
        x = _state()
        calls: list[tuple[jax.Array, jax.Array, Any]] = []

        def recording(x: jax.Array, t: jax.Array, *, conditioning: Any) -> Any:
            calls.append((x, t, conditioning))
            return _predict(x, t, conditioning=conditioning)

        _guidance(2.0)(recording, x, TIMES, conditioning=CONDITIONING)

        assert len(calls) == 1
        seen_x, seen_t, seen_conditioning = calls[0]
        np.testing.assert_array_equal(seen_x, jnp.concatenate([x, x]))
        np.testing.assert_array_equal(seen_t, jnp.concatenate([TIMES, TIMES]))
        for name in ("scale", "shift"):
            np.testing.assert_array_equal(
                seen_conditioning[name],
                jnp.concatenate([CONDITIONING[name], UNCONDITIONAL[name]]),
            )

    def test_a_scalar_time_is_shared_by_every_sample(self) -> None:
        """A 0-d time is broadcast over the doubled batch."""
        seen: list[jax.Array] = []

        def recording(x: jax.Array, t: jax.Array, *, conditioning: Any) -> Any:
            seen.append(t)
            return _predict(x, t, conditioning=conditioning)

        _guidance(2.0)(recording, _state(), jnp.asarray(0.25), conditioning=CONDITIONING)

        np.testing.assert_array_equal(seen[0], jnp.full((2 * BATCH,), 0.25))


class TestRefusals:
    """Inputs that cannot be guided are refused before the model is called."""

    def test_no_conditioning(self) -> None:
        """Guidance needs the condition it guides towards."""
        with pytest.raises(ValueError, match="conditioning"):
            _guidance(2.0)(_predict, _state(), TIMES, conditioning=None)

    def test_a_different_structure(self) -> None:
        """The unconditional input has the structure of the conditioning."""
        guidance = ClassifierFreeGuidance(
            unconditional_conditioning={"scale": UNCONDITIONAL["scale"]}, scale=2.0
        )

        with pytest.raises(ValueError, match="structure"):
            guidance(_predict, _state(), TIMES, conditioning=CONDITIONING)

    def test_a_different_shape(self) -> None:
        """Each unconditional leaf has the shape of its conditioning leaf."""
        guidance = ClassifierFreeGuidance(
            unconditional_conditioning={**UNCONDITIONAL, "shift": jnp.zeros((BATCH, 5))},
            scale=2.0,
        )

        with pytest.raises(ValueError, match="shape"):
            guidance(_predict, _state(), TIMES, conditioning=CONDITIONING)

    def test_conditioning_for_another_batch(self) -> None:
        """Every conditioning leaf has one entry per sample."""
        other = {"scale": jnp.ones((BATCH + 1,)), "shift": jnp.zeros((BATCH + 1, FEATURES))}
        guidance = ClassifierFreeGuidance(unconditional_conditioning=other, scale=2.0)

        with pytest.raises(ValueError, match="batch"):
            guidance(_predict, _state(), TIMES, conditioning=other)

    @pytest.mark.parametrize(
        "scale", [jnp.ones((BATCH + 1,)), jnp.ones((BATCH, 1))], ids=["length", "rank"]
    )
    def test_a_scale_neither_scalar_nor_per_sample(self, scale: jax.Array) -> None:
        """The scale is a scalar or holds one value per sample."""
        with pytest.raises(ValueError, match="scale"):
            _guided(_guidance(scale), _state())


class TestTransforms:
    """The guidance is a pytree of arrays, so jax transforms trace through it."""

    def test_a_new_scale_compiles_nothing(self) -> None:
        """The scale is traced: a second value reuses the program, as a draw over scales does."""
        x = _state()
        guided = jax.jit(_guided)
        first = guided(_guidance(1.5), x)

        with expect_compiles(0):
            second = guided(_guidance(4.0), x)

        _assert_guides_accurately(first, x, 1.5, "jit, first scale")
        _assert_guides_accurately(second, x, 4.0, "jit, second scale")

    def test_vmap_over_draws_guides_each_draw(self) -> None:
        """Mapping over a leading axis of draws guides each draw as a call on it would."""
        x = _state()
        draws = jnp.stack([x, 2.0 * x])

        mapped = jax.vmap(_guided, in_axes=(None, 0))(_guidance(2.0), draws)

        for index in range(draws.shape[0]):
            _assert_guides_accurately(
                jax.tree.map(lambda leaf, i=index: leaf[i], mapped),
                draws[index],
                2.0,
                f"vmap draw {index}",
            )

    def test_grad_in_x_combines_the_two_gradients(self) -> None:
        """The gradient in x is ``s`` times the conditional one plus ``1 - s`` times the other."""
        x = _state()
        scale = 2.5

        gradient = jax.grad(lambda x: jnp.sum(_guided(_guidance(scale), x)["mean"]))(x)

        with jax.enable_x64(True):

            def total(x: jax.Array, condition: Any) -> jax.Array:
                return jnp.sum(
                    _predict(x, _as_float64(TIMES), conditioning=_as_float64(condition))["mean"]
                )

            def gradient_64(x: jax.Array) -> jax.Array:
                return scale * jax.grad(total)(x, CONDITIONING) + (1.0 - scale) * jax.grad(total)(
                    x, UNCONDITIONAL
                )

            x_64 = _as_float64(x)
            reference = gradient_64(x_64)
            kappa = mixed_condition_number(gradient_64, x_64)
        assert_forward_error(gradient, reference, condition=kappa, what="grad in x")

    def test_inside_a_scan_over_steps(self) -> None:
        """A sampler's loop carries the state through guided steps under ``lax.scan``."""
        x = _state()
        steps = 3

        def step(guidance: ClassifierFreeGuidance, state: jax.Array) -> jax.Array:
            return state + 0.1 * _guided(guidance, state)["mean"]

        scanned, _ = jax.lax.scan(
            lambda state, _: (step(_guidance(2.0), state), None), x, None, length=steps
        )

        with jax.enable_x64(True):

            def loop_64(state: jax.Array) -> jax.Array:
                as_64 = ClassifierFreeGuidance(
                    unconditional_conditioning=_as_float64(UNCONDITIONAL), scale=2.0
                )
                for _ in range(steps):
                    state = (
                        state
                        + 0.1
                        * as_64(
                            _predict,
                            state,
                            _as_float64(TIMES),
                            conditioning=_as_float64(CONDITIONING),
                        )["mean"]
                    )
                return state

            x_64 = _as_float64(x)
            reference = loop_64(x_64)
            kappa = mixed_condition_number(loop_64, x_64)
        assert_forward_error(scanned, reference, condition=kappa, what="lax.scan of guided steps")
