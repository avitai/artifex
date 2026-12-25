"""RNG hygiene tests for normalizing flows, benchmarks, metrics, datasets, and models (#168)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import (
    CouplingNetworkConfig,
    RealNVPConfig,
)
from artifex.generative_models.models.flow.made import create_made
from artifex.generative_models.models.flow.real_nvp import RealNVP


def _make_real_nvp() -> RealNVP:
    config = RealNVPConfig(
        name="rng_hygiene_realnvp",
        coupling_network=CouplingNetworkConfig(
            name="coupling",
            hidden_dims=(16, 16),
            activation="relu",
            network_type="mlp",
        ),
        input_dim=4,
        num_coupling_layers=2,
    )
    return RealNVP(config, rngs=nnx.Rngs(0))


def test_flow_methods_reject_unused_rngs_and_transform_cleanly() -> None:
    """Deterministic flow methods reject unused rngs and preserve accuracy across transforms."""
    flow = _make_real_nvp()
    x = jax.random.normal(jax.random.key(7), (4, 4), dtype=jnp.float32)
    z, log_det = flow.forward(x)

    with pytest.raises(TypeError):
        flow.forward(x, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        flow.inverse(z, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        flow.log_prob(x, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        flow.loss_fn(x, {}, rngs=nnx.Rngs(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        create_made(input_dim=4, hidden_dims=(8,))  # type: ignore[call-arg]

    @nnx.jit
    def jit_log_prob(mod: RealNVP, arr: jax.Array) -> jax.Array:
        return mod.log_prob(arr)

    lp_eager = flow.log_prob(x)
    lp_jit = jit_log_prob(flow, x)
    lp_view = nnx.view(flow, deterministic=True, raise_if_not_found=False).log_prob(x)
    assert jnp.all(jnp.isfinite(lp_eager))
    assert jnp.all(jnp.isfinite(log_det))
    assert jnp.array_equal(lp_eager, lp_view)

    # Derive forward-error condition numbers at x for float32 transform parity.
    graphdef, state = nnx.split(flow)
    state_f64 = jax.tree.map(
        lambda leaf: (
            jnp.asarray(np.asarray(leaf, dtype=np.float64))
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
            else leaf
        ),
        state,
    )
    x_f64 = jnp.asarray(np.asarray(x, dtype=np.float64))
    with jax.enable_x64(True):
        flow_f64 = nnx.merge(graphdef, state_f64)
        ref_lp = flow_f64.log_prob(x_f64)
        lp_kappa = float(mixed_condition_number(flow_f64.log_prob, x_f64))
        ref_grad = jax.grad(lambda arr: jnp.mean(flow_f64.log_prob(arr)))(x_f64)
        grad_kappa = float(
            mixed_condition_number(
                lambda arr: jax.grad(lambda v: jnp.mean(flow_f64.log_prob(v)))(arr),
                x_f64,
            )
        )

    assert_forward_error(lp_eager, ref_lp, condition=lp_kappa, what="RealNVP eager log_prob")
    assert_forward_error(lp_jit, ref_lp, condition=lp_kappa, what="RealNVP nnx.jit log_prob")

    grads = nnx.grad(lambda m, arr: jnp.mean(m.log_prob(arr)), argnums=1)(flow, x)
    assert grads.shape == x.shape
    assert_forward_error(grads, ref_grad, condition=grad_kappa, what="RealNVP nnx.grad log_prob")

    def single_lp(arr: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, state).log_prob(arr[None, :])[0]

    vmapped_lp = jax.jit(jax.vmap(single_lp))(x)
    assert_forward_error(vmapped_lp, ref_lp, condition=lp_kappa, what="RealNVP vmap log_prob")
