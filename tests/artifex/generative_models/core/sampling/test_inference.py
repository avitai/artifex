"""Tests of the inference view of a model."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from artifex.generative_models.core.sampling import inference_view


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
