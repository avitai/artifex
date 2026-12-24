"""Shared ``CaseExpectations`` factories for co-located NNX conformance annotations.

Each factory builds a :class:`substrax.testing.nnx_conformance.CaseExpectations` instance
pinned to a tracked GitHub issue and a ``ConformanceError`` match pattern. No central
failure dictionary lives here: expectations are attached directly to each ``Case``.
"""

from __future__ import annotations

from substrax.testing.nnx_conformance import CaseExpectations, ExpectedFailure


def glow_lazy_state(
    *,
    include_actnorm_grad: bool = False,
    include_coupling_grad: bool = False,
) -> CaseExpectations:
    """Expect Glow lazy first-call parameter/state creation failures (#141)."""
    failures: dict[str, ExpectedFailure] = {
        "state_structure": ExpectedFailure(
            issue="#141",
            reason="initializes or reshapes Glow layer state lazily on the first forward call",
            match=r"changed the state's structure",
        ),
        "jit_matches_eager": ExpectedFailure(
            issue="#141",
            reason="lazy first-call Glow state initialization triggers nnx.jit retracing",
            match=r"traced again",
        ),
    }
    if include_actnorm_grad:
        failures["gradient_finite"] = ExpectedFailure(
            issue="#141",
            reason="lazy first-call ActNorm calibration produces zero parameter gradient",
            match=r"gradient is zero everywhere",
        )
        failures["gradient_matches_finite_differences"] = ExpectedFailure(
            issue="#141",
            reason="lazy first-call ActNorm calibration produces zero parameter gradient",
            match=r"gradient is zero everywhere",
        )
    if include_coupling_grad:
        failures["gradient_finite"] = ExpectedFailure(
            issue="#141",
            reason="lazy coupling network has no nnx.Param before the first forward call",
            match=r"has no nnx\.Param",
        )
        failures["gradient_matches_finite_differences"] = ExpectedFailure(
            issue="#141",
            reason="lazy coupling network has no nnx.Param before the first forward call",
            match=r"wrt must select nonempty state",
        )
    return CaseExpectations(expected_failures=failures)
