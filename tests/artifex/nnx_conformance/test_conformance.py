"""artifex's ``nnx.Module`` classes against substrax's NNX conformance checks.

The ``cases`` package says how to build and call each class, one module per family, and attaches
co-located :class:`substrax.testing.nnx_conformance.CaseExpectations` directly on each ``Case``
for tracked expected failures (strict xfail with issue and ``ConformanceError`` match pattern)
and checks a module does not owe by design. The shared registry validation and parametrization
live in :mod:`substrax.testing.conformance_registry`.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from flax import nnx
from substrax.rng import rngs_from_seed
from substrax.testing.conformance_registry import (
    assert_conformance_registry_valid,
    build_conformance_params,
)
from substrax.testing.nnx_conformance import Case, CHECKS, STREAMS

import artifex
from tests.artifex.nnx_conformance.cases import all_cases, EXEMPT


CASES = all_cases()
DURATIONS = Path(__file__).resolve().parents[3] / ".test_durations"

ALLOWED_NESTED_MODULES = (
    "artifex.generative_models.inference.optimization.production."
    "ProductionOptimizer._apply_compilation_optimization.<locals>.CompiledModel",
    "artifex.generative_models.models.geometric.voxel.VoxelModel.__init__.<locals>.Reshape",
)
ALLOWED_MISSING_INIT_DIRS = (
    "artifex.configs.utils",
    "artifex.visualization",
)


@pytest.mark.parametrize(("name", "case", "check"), build_conformance_params(CASES))
def test_module_conforms(name: str, case: Case, check: str) -> None:
    """The case's module has the property the check requires."""
    run, _ = CHECKS[check]
    run(case)


def test_conformance_registry_is_complete_and_valid() -> None:
    """Every concrete nnx.Module is covered or exempted, and all annotations/claims are valid."""
    assert_conformance_registry_valid(
        artifex,
        CASES,
        exempt=EXEMPT,
        allowed_nested=ALLOWED_NESTED_MODULES,
        allowed_missing_init=ALLOWED_MISSING_INIT_DIRS,
        check_live_claims=True,
    )


def test_every_recorded_duration_names_a_case_and_a_check_that_runs() -> None:
    """A duration whose case is gone stays in the file: no test id of it is ever run again."""
    ids = Counter(parameter.id for parameter in build_conformance_params(CASES))
    runs = {
        f"{name}{index}" if count > 1 else name
        for name, count in ids.items()
        for index in range(count)
    }
    marker = "::test_module_conforms["
    recorded = [
        test_id.partition(marker)[2].removesuffix("]")
        for test_id in json.loads(DURATIONS.read_text(encoding="utf-8"))
        if marker in test_id
    ]

    assert recorded, "no duration is recorded"
    assert sorted(set(recorded) - runs) == []


def _holds_dropout(module: nnx.Module) -> bool:
    return any(
        isinstance(node, nnx.Dropout)
        or (isinstance(node, nnx.MultiHeadAttention) and node.dropout_rate > 0)
        for _, node in nnx.iter_graph(module)
    )


def test_a_module_with_dropout_takes_its_dropout_key_at_call_time() -> None:
    """Dropout follows the caller's key, so the checks can tell a leaf the key never reaches.

    The built module is asked, not its class name: a dropout leaf reached through a child a
    factory builds counts too.
    """
    owed = [
        name
        for name, case in sorted(CASES.items())
        if case.has_dropout or _holds_dropout(case.build(rngs_from_seed(0, streams=STREAMS)))
    ]
    undeclared = [name for name in owed if "dropout" not in CASES[name].rng_streams]

    assert "artifex.generative_models.core.layers.mlp.MLP" in owed
    assert undeclared == []


def _held_dropout_streams(module: nnx.Module) -> list[str]:
    """Paths of the dropout and attention layers in ``module`` that hold a stream of their own.

    flax's ``nnx.Dropout`` keeps one when built with ``rngs`` and ``nnx.MultiHeadAttention`` when
    built with ``keep_rngs=True`` and a nonzero rate (flax 0.12.12 ``stochastic.py:85-90``,
    ``attention.py:731``). Either then draws silently whenever a caller omits the key.
    """
    return [
        "/".join(map(str, path))
        for path, node in nnx.iter_graph(module)
        if isinstance(node, nnx.Dropout | nnx.MultiHeadAttention) and node.rngs is not None
    ]


def test_no_dropout_or_attention_layer_holds_a_key_of_its_own() -> None:
    """A training call without a key raises instead of drawing from a held stream.

    With a held stream, a forgotten or misspelled key, or a composite that does not pass it
    down, goes unnoticed; without one, flax raises (``stochastic.py:140-145``,
    ``attention.py:891-896``).
    """
    holders = {
        name: held
        for name, case in sorted(CASES.items())
        if (held := _held_dropout_streams(case.build(rngs_from_seed(0, streams=STREAMS))))
    }

    assert holders == {}
