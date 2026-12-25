"""Tests for RL masked utility helpers backed by ``substrax.math.masked_mean``."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from artifex.generative_models.training.rl.utils import (
    compute_masked_clipped_surrogate_loss,
    compute_masked_kl_divergence,
    compute_masked_policy_entropy,
    masked_normalize,
)


def test_rl_masked_helpers_exclude_nonfinite_padding_under_jit_vmap_grad() -> None:
    """Inactive positions holding NaN must not poison values or gradients."""
    values = jnp.array([1.0, 3.0, jnp.nan], dtype=jnp.float32)
    batched_values = jnp.stack([values, values])
    mask = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float32)
    zero_mask = jnp.zeros((3,), dtype=jnp.float32)
    finite_values = jnp.array([1.0, 3.0, 5.0], dtype=jnp.float32)

    with jax.numpy_dtype_promotion("strict"):
        norm = masked_normalize(values, mask, eps=0.0)
        norm_jit = jax.jit(lambda v, m: masked_normalize(v, m, eps=0.0))(values, mask)
        norm_vmap = jax.vmap(lambda v: masked_normalize(v, mask, eps=0.0))(batched_values)
        norm_grad = jax.grad(lambda v: jnp.sum(masked_normalize(v, mask, eps=1e-8)))(values)

        assert jnp.array_equal(norm, jnp.array([-1.0, 1.0, 0.0], dtype=jnp.float32))
        assert jnp.array_equal(norm_jit, norm)
        assert jnp.array_equal(norm_vmap, jnp.stack([norm, norm]))
        assert bool(jnp.all(jnp.isfinite(norm_grad)))
        assert float(norm_grad[2]) == 0.0

        lp = jnp.array([-0.5, -0.5, jnp.nan], dtype=jnp.float32)
        old_lp = jnp.array([-0.5, -0.5, jnp.nan], dtype=jnp.float32)
        adv = jnp.array([2.0, 4.0, jnp.nan], dtype=jnp.float32)
        surr_loss = compute_masked_clipped_surrogate_loss(lp, old_lp, adv, mask, clip_param=0.2)
        surr_grad = jax.grad(
            lambda x: compute_masked_clipped_surrogate_loss(x, old_lp, adv, mask, clip_param=0.2)
        )(lp)
        assert float(surr_loss) == -3.0
        assert jnp.array_equal(surr_grad, jnp.array([-1.0, -2.0, 0.0], dtype=jnp.float32))

        log_p = jnp.log(jnp.array([[0.5, 0.5], [0.5, 0.5], [jnp.nan, jnp.nan]], dtype=jnp.float32))
        log_q = jnp.log(jnp.array([[0.5, 0.5], [0.5, 0.5], [jnp.nan, jnp.nan]], dtype=jnp.float32))
        ent = compute_masked_policy_entropy(log_p, mask)
        kl = compute_masked_kl_divergence(log_p, log_q, mask)
        assert bool(jnp.isfinite(ent))
        assert float(kl) == 0.0

    # All-zero mask with finite inputs stays exact 0.0 with exact 0.0 grad under debug_nans(True).
    finite_lp = jnp.array([-0.5, -0.5, -0.5], dtype=jnp.float32)
    finite_adv = jnp.array([2.0, 4.0, 6.0], dtype=jnp.float32)
    with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
        zero_norm = masked_normalize(finite_values, zero_mask, eps=1e-8)
        zero_norm_grad = jax.grad(lambda v: jnp.sum(masked_normalize(v, zero_mask, eps=1e-8)))(
            finite_values
        )
        zero_surr = compute_masked_clipped_surrogate_loss(
            finite_lp, finite_lp, finite_adv, zero_mask, clip_param=0.2
        )
        zero_surr_grad = jax.grad(
            lambda x: compute_masked_clipped_surrogate_loss(
                x, finite_lp, finite_adv, zero_mask, clip_param=0.2
            )
        )(finite_lp)
    assert jnp.array_equal(zero_norm, jnp.zeros((3,), dtype=jnp.float32))
    assert jnp.array_equal(zero_norm_grad, jnp.zeros((3,), dtype=jnp.float32))
    assert float(zero_surr) == 0.0
    assert jnp.array_equal(zero_surr_grad, jnp.zeros((3,), dtype=jnp.float32))


def test_fractional_mask_entries_count_as_fully_active() -> None:
    """Masks follow boolean (mask > 0) semantics; a 0.5 entry matches 1.0 unweighted."""
    values = jnp.array([1.0, 3.0, 99.0], dtype=jnp.float32)
    frac_mask = jnp.array([1.0, 0.5, 0.0], dtype=jnp.float32)
    bin_mask = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float32)

    assert jnp.array_equal(
        masked_normalize(values, frac_mask, eps=0.0),
        jnp.array([-1.0, 1.0, 0.0], dtype=jnp.float32),
    )
    assert jnp.array_equal(
        masked_normalize(values, frac_mask, eps=1e-8),
        masked_normalize(values, bin_mask, eps=1e-8),
    )

    lp = jnp.array([-0.4, -0.8, -0.2], dtype=jnp.float32)
    old_lp = jnp.array([-0.5, -0.7, -0.2], dtype=jnp.float32)
    adv = jnp.array([2.0, 6.0, 100.0], dtype=jnp.float32)
    assert jnp.array_equal(
        compute_masked_clipped_surrogate_loss(lp, old_lp, adv, frac_mask, clip_param=0.2),
        compute_masked_clipped_surrogate_loss(lp, old_lp, adv, bin_mask, clip_param=0.2),
    )

    log_p = jnp.log(jnp.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]], dtype=jnp.float32))
    log_q = jnp.log(jnp.array([[0.5, 0.5], [0.25, 0.75], [0.5, 0.5]], dtype=jnp.float32))
    assert jnp.array_equal(
        compute_masked_policy_entropy(log_p, frac_mask),
        compute_masked_policy_entropy(log_p, bin_mask),
    )
    assert jnp.array_equal(
        compute_masked_kl_divergence(log_p, log_q, frac_mask),
        compute_masked_kl_divergence(log_p, log_q, bin_mask),
    )
