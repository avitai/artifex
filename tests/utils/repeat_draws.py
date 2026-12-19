"""Checks that a sampler compiles its loop once and reads the weights of the model it is given.

A sampler runs its loop through ``run_in_inference_mode``, which compiles one program for every
model of the same structure. ``build(seed)`` makes a model whose weights depend on ``seed`` and
``draw(model)`` draws from it with fixed keys.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.testing.compiles import expect_compiles


Build = Callable[[int], nnx.Module]
Draw = Callable[[Any], Any]


def _equal(first: Any, second: Any) -> bool:
    return all(jax.tree.leaves(jax.tree.map(jnp.array_equal, first, second)))


def assert_a_second_draw_compiles_nothing(build: Build, draw: Draw) -> None:
    """A model of the same structure reuses the program and draws the same values."""
    model, twin = build(0), build(0)
    first = draw(model)
    with expect_compiles(0):
        second = draw(twin)
    assert _equal(second, first)


def assert_a_draw_reads_the_weights_of_its_own_model(build: Build, draw: Draw) -> None:
    """Weights loaded into a model change its draw to that of the model they came from."""
    model, other = build(0), build(7)
    before = draw(model)
    nnx.update(model, nnx.state(other, nnx.Param))
    after = draw(model)
    assert not _equal(after, before)
    assert _equal(after, draw(other))


def assert_a_new_guidance_scale_compiles_nothing(
    build: Build, guided_draw: Callable[[Any, float], Any]
) -> None:
    """A draw guided at a new scale reuses the program, because the scale is traced."""
    model = build(0)
    first = guided_draw(model, 2.0)
    with expect_compiles(0):
        second = guided_draw(model, 3.5)
    assert not _equal(second, first)
