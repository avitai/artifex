"""Per-sample reduction of an element-wise loss with a mask and sample weights."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from artifex.generative_models.core.losses import reduce_masked_per_sample_loss


# Two samples of four elements, whose means are 2.5 and 6.5. Every value below is a small binary
# fraction, so each expected result is exact in float32.
ELEMENT_LOSS = jnp.arange(1.0, 9.0).reshape(2, 2, 2)


def test_without_a_mask_every_element_counts() -> None:
    assert reduce_masked_per_sample_loss(ELEMENT_LOSS) == 4.5


def test_masked_elements_leave_their_sample_mean() -> None:
    mask = jnp.array([[[1, 1], [0, 0]], [[1, 1], [1, 1]]])

    assert reduce_masked_per_sample_loss(ELEMENT_LOSS, mask) == (1.5 + 6.5) / 2


def test_a_sample_masked_out_entirely_leaves_the_batch_mean() -> None:
    assert reduce_masked_per_sample_loss(ELEMENT_LOSS, jnp.array([0, 1])) == 6.5


def test_a_batch_masked_out_entirely_is_zero() -> None:
    assert reduce_masked_per_sample_loss(ELEMENT_LOSS, jnp.zeros((2,))) == 0.0


def test_fractional_mask_values_weight_the_elements() -> None:
    mask = jnp.array([[[1.0, 1.0], [0.0, 0.0]], [[0.5, 0.5], [0.5, 0.5]]])

    assert reduce_masked_per_sample_loss(ELEMENT_LOSS, mask) == (1.5 + 6.5) / 2


def test_sample_weights_scale_each_sample() -> None:
    weights = jnp.array([2.0, 0.5])

    loss = reduce_masked_per_sample_loss(ELEMENT_LOSS, sample_weights=weights)

    assert loss == (2.0 * 2.5 + 0.5 * 6.5) / 2


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_the_loss_dtype_is_kept(dtype: jnp.dtype) -> None:
    loss = reduce_masked_per_sample_loss(
        ELEMENT_LOSS.astype(dtype),
        jnp.array([1, 1]),
        sample_weights=jnp.ones((2,), dtype=jnp.float32),
    )

    assert loss.dtype == dtype


def test_jit_grad_and_vmap() -> None:
    mask = jnp.array([1, 0])

    def loss(elements: jax.Array) -> jax.Array:
        return reduce_masked_per_sample_loss(elements, mask)

    assert jax.jit(loss)(ELEMENT_LOSS) == loss(ELEMENT_LOSS)
    expected = jnp.stack([jnp.full((2, 2), 0.25), jnp.zeros((2, 2))])
    assert jnp.array_equal(jax.grad(loss)(ELEMENT_LOSS), expected)
    assert jnp.array_equal(
        jax.vmap(loss)(jnp.stack([ELEMENT_LOSS, 2.0 * ELEMENT_LOSS])), jnp.array([2.5, 5.0])
    )


def test_a_fully_masked_batch_has_a_finite_gradient() -> None:
    gradient = jax.grad(lambda e: reduce_masked_per_sample_loss(e, jnp.zeros((2,))))(ELEMENT_LOSS)

    assert jnp.array_equal(gradient, jnp.zeros_like(ELEMENT_LOSS))
