"""Shared ``CaseExpectations`` factories for co-located NNX conformance annotations.

Each factory builds a :class:`substrax.testing.nnx_conformance.CaseExpectations` instance
pinned to a tracked GitHub issue and a ``ConformanceError`` match pattern. No central
failure dictionary lives here: expectations are attached directly to each ``Case``.
"""

from __future__ import annotations

from collections.abc import Mapping

from substrax.testing.nnx_conformance import CaseExpectations, ExpectedFailure


_VIEW_STORED_RNGS_REASON = (
    "stores nnx.Rngs on the module; nnx.view invokes set_view on Rngs and advances"
    " its stream relative to .eval()"
)

_EVAL_DRAWS_STORED_RNGS = {
    "eval_deterministic": ExpectedFailure(
        issue="#140",
        reason="draws sampling noise from stored self.rngs during .eval()",
        match=r"two \.eval\(\) calls differ",
    ),
    "gradient_finite": ExpectedFailure(
        issue="#140",
        reason="mutates stored self.rngs state inside jax.grad trace",
        match=r"TraceContextError",
    ),
    "gradient_matches_finite_differences": ExpectedFailure(
        issue="#140",
        reason="mutates stored self.rngs state inside float64 gradient trace",
        match=r"TraceContextError",
    ),
    "rows_independent": ExpectedFailure(
        issue="#140",
        reason="draws sampling noise from stored self.rngs across batched vs single-row calls",
        match=r"rows mapped one at a time:",
    ),
}


def stored_rngs_view(
    *,
    not_applicable: Mapping[str, str] | None = None,
) -> CaseExpectations:
    """Expect ``view_matches_modes`` to fail due to stored ``nnx.Rngs`` (#140)."""
    return CaseExpectations(
        expected_failures={
            "view_matches_modes": ExpectedFailure(
                issue="#140",
                reason=_VIEW_STORED_RNGS_REASON,
                match=r"RNG streams advanced apart",
            )
        },
        not_applicable=dict(not_applicable) if not_applicable else {},
    )


def eval_draws_stored_rngs(*, view_outputs_differ: bool = False) -> CaseExpectations:
    """Expect ``.eval()`` and ``nnx.view`` checks to fail due to stored-key sampling (#140)."""
    view_match = r"outputs differ" if view_outputs_differ else r"RNG streams advanced apart"
    return CaseExpectations(
        expected_failures={
            "view_matches_modes": ExpectedFailure(
                issue="#140",
                reason=_VIEW_STORED_RNGS_REASON,
                match=view_match,
            ),
            **_EVAL_DRAWS_STORED_RNGS,
        }
    )


def glow_lazy_state(
    *,
    include_actnorm_grad: bool = False,
    include_coupling_grad: bool = False,
    include_stored_rngs_view: bool = False,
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
    if include_stored_rngs_view:
        failures["view_matches_modes"] = ExpectedFailure(
            issue="#140",
            reason=_VIEW_STORED_RNGS_REASON,
            match=r"RNG streams advanced apart",
        )
    return CaseExpectations(expected_failures=failures)


def shared_rngs_pipeline() -> CaseExpectations:
    """Expect shared ``nnx.Rngs`` tree-split (#133) and stored-Rngs view (#140) failures."""
    return CaseExpectations(
        expected_failures={
            "view_matches_modes": ExpectedFailure(
                issue="#140",
                reason=_VIEW_STORED_RNGS_REASON,
                match=r"RNG streams advanced apart",
            ),
            "tree_mode_split": ExpectedFailure(
                issue="#133",
                reason="shares one nnx.Rngs instance between pipeline.rngs and pipeline.model.rngs",
                match=r"Duplicate .*RngCount",
            ),
            "gradient_matches_finite_differences": ExpectedFailure(
                issue="#133",
                reason="shares one nnx.Rngs instance between pipeline.rngs and pipeline.model.rngs",
                match=r"Duplicate .*RngCount",
            ),
        }
    )
