"""Per-sample values broadcast over the trailing axes of batched data."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from artifex.generative_models.core.broadcasting import expand_dims_to_match


@pytest.mark.parametrize(
    ("shape", "target_ndim", "expected"),
    [
        ((), 3, (1, 1, 1)),
        ((2,), 4, (2, 1, 1, 1)),
        ((2, 3), 4, (2, 3, 1, 1)),
        ((2, 3, 4), 3, (2, 3, 4)),
        ((0,), 2, (0, 1)),
    ],
)
def test_size_one_axes_are_appended_on_the_right(
    shape: tuple[int, ...], target_ndim: int, expected: tuple[int, ...]
) -> None:
    assert expand_dims_to_match(jnp.zeros(shape), target_ndim).shape == expected


def test_each_sample_keeps_its_own_value() -> None:
    per_sample = jnp.array([1.0, 2.0])
    data = jnp.ones((2, 2, 3))

    scaled = expand_dims_to_match(per_sample, data.ndim) * data

    assert jnp.array_equal(scaled[0], jnp.full((2, 3), 1.0))
    assert jnp.array_equal(scaled[1], jnp.full((2, 3), 2.0))


@pytest.mark.parametrize("dtype", [jnp.bool_, jnp.int32, jnp.float16])
def test_the_dtype_is_kept(dtype: jnp.dtype) -> None:
    assert expand_dims_to_match(jnp.ones((2,), dtype=dtype), 3).dtype == dtype


def test_an_array_with_more_axes_than_the_target_is_refused() -> None:
    """Returning it unchanged would broadcast the data to the larger rank without an error."""
    with pytest.raises(ValueError, match=r"3 axes.*2"):
        expand_dims_to_match(jnp.ones((2, 1, 1)), 2)


def test_jit_grad_and_vmap() -> None:
    values = jnp.array([0.25, 0.5, 1.0])
    data = jnp.arange(12.0).reshape(3, 2, 2)

    def total(per_sample: jax.Array) -> jax.Array:
        return jnp.sum(expand_dims_to_match(per_sample, data.ndim) * data)

    assert jax.jit(total)(values) == total(values)
    assert jnp.array_equal(jax.grad(total)(values), data.sum(axis=(1, 2)))
    batched = jax.vmap(lambda row: expand_dims_to_match(row, 3))(values.reshape(3, 1))
    assert batched.shape == (3, 1, 1, 1)
