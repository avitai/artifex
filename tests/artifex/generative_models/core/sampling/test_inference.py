"""Tests of the inference view of a model and of the compiled loop that runs over it."""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.testing.compiles import expect_compiles

from artifex.generative_models.core.sampling import inference_view, run_in_inference_mode


class _Net(nnx.Module):
    """A layer of each kind whose output depends on the mode."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 4, rngs=rngs)
        self.norm = nnx.BatchNorm(4, rngs=rngs)
        self.dropout = nnx.Dropout(0.5)

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        return self.dropout(self.norm(self.linear(x)), rngs=rngs)


def test_the_view_infers_and_the_model_keeps_its_mode() -> None:
    """The view needs no dropout keys, and the model still trains."""
    model = _Net(rngs=nnx.Rngs(0))
    view = inference_view(model)

    assert view.dropout.deterministic
    assert view.norm.use_running_average
    assert not model.dropout.deterministic
    assert not model.norm.use_running_average
    assert view.linear.kernel[...] is model.linear.kernel[...]


def test_calling_the_view_leaves_the_running_statistics() -> None:
    """A call in inference mode reads the batch statistics and does not update them."""
    model = _Net(rngs=nnx.Rngs(0))
    before = np.asarray(model.norm.mean[...])

    inference_view(model)(5.0 * jnp.ones((2, 3)))

    np.testing.assert_array_equal(np.asarray(model.norm.mean[...]), before)


def test_a_model_without_such_layers_has_a_view() -> None:
    """A model that behaves the same in both modes gives the same output."""
    model = nnx.Linear(3, 4, rngs=nnx.Rngs(0))
    x = jnp.ones((2, 3))

    np.testing.assert_array_equal(inference_view(model)(x), model(x))


class _Linear(nnx.Module):
    """A linear layer with a second method besides its forward pass."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(2, 2, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.linear(x)

    def halve(self, x: jax.Array) -> jax.Array:
        """Half the output; the scaling is exact, so compiled and eager results agree."""
        return 0.5 * self.linear(x)


class _Drawing(nnx.Module):
    """A layer that draws the next key of a stream of its own on every call."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.rngs = rngs

    def __call__(self) -> jax.Array:
        return jax.random.key_data(self.rngs.noise())


def _draw(model: _Drawing, *, steps: int) -> jax.Array:
    """Call the model ``steps`` times, carrying it, and so its stream, through the loop."""

    @nnx.scan(in_axes=(nnx.Carry, None), out_axes=(nnx.Carry, 0), length=steps)
    def step(model: _Drawing, _: None) -> tuple[_Drawing, jax.Array]:
        return model, model()

    return step(model, None)[1]


def _halve(model: _Linear, x: jax.Array) -> jax.Array:
    """Call a method of the model other than its forward pass."""
    return model.halve(x)


def _is_in_inference_mode(model: _Net, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Report the mode of the model the loop is given."""
    return jnp.asarray(model.dropout.deterministic), jnp.asarray(model.norm.use_running_average)


def test_the_loop_gets_the_model_in_inference_mode() -> None:
    """The loop sees dropout off and running statistics in use; the model keeps its mode."""
    model = _Net(rngs=nnx.Rngs(0))
    deterministic, running = run_in_inference_mode(_is_in_inference_mode, model, jnp.ones((2, 3)))
    assert bool(deterministic) and bool(running)
    assert not model.dropout.deterministic


def test_the_loop_calls_any_method_of_the_model() -> None:
    """The loop is given the model itself, with all of its methods."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    np.testing.assert_array_equal(run_in_inference_mode(_halve, model, x), model.halve(x))


def test_a_model_that_updates_its_state_runs_in_an_nnx_loop() -> None:
    """Each step draws the next key of the stream; the model's own stream is left as it was."""
    model = _Drawing(rngs=nnx.Rngs(noise=1))
    eager = nnx.clone(model)
    expected = jnp.stack([eager() for _ in range(3)])

    np.testing.assert_array_equal(run_in_inference_mode(_draw, model, steps=3), expected)
    assert int(model.rngs.noise.count[...]) == 0


def test_a_second_run_compiles_nothing_and_reads_its_own_weights() -> None:
    """A model of the same structure reuses the program; its weights give its own result."""
    x = jnp.ones((3, 2))
    run_in_inference_mode(_halve, _Linear(rngs=nnx.Rngs(0)), x)
    other = _Linear(rngs=nnx.Rngs(5))
    with expect_compiles(0):
        result = run_in_inference_mode(_halve, other, x)
    np.testing.assert_array_equal(result, other.halve(x))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _Shift:
    """A callable that holds per-call data as an array field."""

    offset: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.offset


class _Scale(nnx.Module):
    """A callable module with one parameter."""

    def __init__(self, value: float) -> None:
        self.scale = nnx.Param(jnp.asarray(value, dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.scale[...] * x


class _Noisy(nnx.Module):
    """A callable module whose output depends on its mode."""

    def __init__(self) -> None:
        self.dropout = nnx.Dropout(0.5)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dropout(x)


def _double(x: jax.Array) -> jax.Array:
    """A plain function passed as an option."""
    return 2.0 * x


def _shift_by(x: jax.Array, offset: jax.Array) -> jax.Array:
    """A module-level function whose bound argument is an array."""
    return x + offset


def _apply(
    model: _Linear, x: jax.Array, *, transform: Callable[[jax.Array], jax.Array]
) -> jax.Array:
    """Apply the option to the model's output."""
    return transform(model(x))


def _tile(model: _Linear, x: jax.Array, *, repeats: int) -> jax.Array:
    """Use an integer option to set the output's shape."""
    return jnp.tile(model(x), (repeats, 1))


def test_an_option_holding_arrays_is_traced() -> None:
    """New array values in an option give their own result and compile nothing."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    run_in_inference_mode(_apply, model, x, transform=_Shift(jnp.zeros(2)))
    offset = jnp.asarray([1.0, -2.0])
    with expect_compiles(0):
        result = run_in_inference_mode(_apply, model, x, transform=_Shift(offset))
    np.testing.assert_array_equal(result, model(x) + offset)


def test_a_module_option_reads_its_current_parameters() -> None:
    """A parameter changed between two runs changes the result; no program is compiled again."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    scale = _Scale(1.0)
    run_in_inference_mode(_apply, model, x, transform=scale)
    # A value of the parameter's own type: a weakly typed one is a new abstract type to jit.
    scale.scale[...] = jnp.asarray(3.0, dtype=jnp.float32)
    with expect_compiles(0):
        result = run_in_inference_mode(_apply, model, x, transform=scale)
        run_in_inference_mode(_apply, model, x, transform=_Scale(5.0))
    np.testing.assert_array_equal(result, 3.0 * model(x))


def test_a_module_option_runs_in_inference_mode() -> None:
    """A module passed as an option has dropout off, as the model does, and keeps its own mode."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    noisy = _Noisy()
    np.testing.assert_array_equal(
        run_in_inference_mode(_apply, model, x, transform=noisy), model(x)
    )
    assert not noisy.dropout.deterministic


def test_a_partial_traces_its_bound_arrays() -> None:
    """A ``Partial`` of a module-level function compiles once for new bound values."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    run_in_inference_mode(
        _apply, model, x, transform=jax.tree_util.Partial(_shift_by, offset=jnp.zeros(2))
    )
    offset = jnp.asarray([0.5, 4.0])
    with expect_compiles(0):
        result = run_in_inference_mode(
            _apply, model, x, transform=jax.tree_util.Partial(_shift_by, offset=offset)
        )
    np.testing.assert_array_equal(result, model(x) + offset)


def test_a_plain_function_option_is_compiled_in() -> None:
    """A function without arrays is part of the program; the same function compiles nothing."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    run_in_inference_mode(_apply, model, x, transform=_double)
    with expect_compiles(0):
        result = run_in_inference_mode(_apply, model, x, transform=_double)
    np.testing.assert_array_equal(result, 2.0 * model(x))


def test_an_integer_option_sets_shapes() -> None:
    """A Python integer stays a compile-time value, so it can set an output shape."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    assert run_in_inference_mode(_tile, model, x, repeats=2).shape == (6, 2)
    assert run_in_inference_mode(_tile, model, x, repeats=3).shape == (9, 2)


def test_grad_flows_through_an_array_option() -> None:
    """The derivative of the summed output in the offset is the number of rows, exactly."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))

    def total(offset: jax.Array) -> jax.Array:
        return run_in_inference_mode(_apply, model, x, transform=_Shift(offset)).sum()

    np.testing.assert_array_equal(jax.grad(total)(jnp.zeros(2)), jnp.full(2, 3.0))


def test_vmap_maps_over_an_array_option() -> None:
    """Mapping over offsets gives each offset's own run."""
    model = _Linear(rngs=nnx.Rngs(0))
    x = jnp.ones((3, 2))
    offsets = jnp.asarray([[0.0, 1.0], [2.0, -1.0]])

    def run(offset: jax.Array) -> jax.Array:
        return run_in_inference_mode(_apply, model, x, transform=_Shift(offset))

    mapped = jax.vmap(run)(offsets)
    for index, offset in enumerate(offsets):
        np.testing.assert_array_equal(mapped[index], run(offset))
