"""PR-diff monotonic ratchet for NNX conformance expected failures, skips, and exemptions.

Usage:
    uv run python scripts/check_conformance_ratchet.py --dump
    uv run python scripts/check_conformance_ratchet.py --base origin/main
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

from substrax.testing.conformance_registry import check_conformance_ratchet, conformance_inventory


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _extract_current_inventory() -> dict[str, list[str]]:
    """Return the conformance inventory for the current working tree."""
    from tests.artifex.nnx_conformance.cases import all_cases, EXEMPT  # noqa: PLC0415

    cases = all_cases()
    inv = conformance_inventory(cases, exempt=EXEMPT)
    # Fallback for base revisions that predate co-located CaseExpectations.
    legacy_kf = REPO_ROOT / "tests/artifex/nnx_conformance/known_failures.py"
    if not inv["expected_failures"] and legacy_kf.exists():
        from tests.artifex.nnx_conformance.cases import NOT_APPLICABLE  # noqa: PLC0415
        from tests.artifex.nnx_conformance.known_failures import KNOWN_FAILURES  # noqa: PLC0415

        inv = {
            "expected_failures": sorted(f"{n}::{c}" for n, c in KNOWN_FAILURES),
            "not_applicable": sorted(f"{n}::{c}" for n, c in NOT_APPLICABLE),
            "exempt": sorted(set(EXEMPT)),
        }
    return inv


def _extract_inventory_at_rev(rev: str) -> tuple[dict[str, list[str]], bool]:
    """Extract the conformance inventory from ``rev`` using an isolated temporary worktree."""
    probe = (
        "import json\n"
        "from substrax.testing.conformance_registry import conformance_inventory\n"
        "from tests.artifex.nnx_conformance.cases import all_cases, EXEMPT\n"
        "cases = all_cases()\n"
        "inv = conformance_inventory(cases, exempt=EXEMPT)\n"
        "is_legacy = False\n"
        "if not inv['expected_failures']:\n"
        "    try:\n"
        "        from tests.artifex.nnx_conformance.cases import NOT_APPLICABLE\n"
        "        from tests.artifex.nnx_conformance.known_failures import KNOWN_FAILURES\n"
        "        inv = {\n"
        "            'expected_failures': sorted(f'{n}::{c}' for n, c in KNOWN_FAILURES),\n"
        "            'not_applicable': sorted(f'{n}::{c}' for n, c in NOT_APPLICABLE),\n"
        "            'exempt': sorted(set(EXEMPT)),\n"
        "        }\n"
        "        is_legacy = True\n"
        "    except ImportError:\n"
        "        pass\n"
        "print(json.dumps({'inventory': inv, 'is_legacy': is_legacy}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="artifex-conformance-ratchet-") as tmpdir:
        subprocess.run(  # nosec B603 B607
            ["git", "worktree", "add", "--detach", tmpdir, rev],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            sub_env = dict(os.environ)
            existing_pp = sub_env.get("PYTHONPATH", "")
            prefix = f"{tmpdir}/src:{tmpdir}"
            sub_env["PYTHONPATH"] = f"{prefix}:{existing_pp}" if existing_pp else prefix
            proc = subprocess.run(  # nosec B603
                [sys.executable, "-c", probe],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                env=sub_env,
            )
            payload = json.loads(proc.stdout)
            return payload["inventory"], bool(payload["is_legacy"])
        finally:
            subprocess.run(  # nosec B603 B607
                ["git", "worktree", "remove", "--force", tmpdir],
                cwd=REPO_ROOT,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def main() -> int:
    """CLI entrypoint for dumping or ratcheting conformance inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", action="store_true", help="Print current inventory as JSON")
    parser.add_argument("--base", type=str, default=None, help="Git ref to ratchet against")
    args = parser.parse_args()

    head_inv = _extract_current_inventory()
    if args.dump or args.base is None:
        sys.stdout.write(json.dumps(head_inv, indent=2) + "\n")
        return 0

    base_inv, base_is_legacy = _extract_inventory_at_rev(args.base)
    if base_is_legacy:
        # One-time migration off legacy known_failures.py: entries already tracked in legacy
        # KNOWN_FAILURES that are genuinely design-level ReLU kinks may move into not_applicable.
        reclassified = set(base_inv["expected_failures"]) & set(head_inv["not_applicable"])
        base_inv["not_applicable"] = sorted(set(base_inv["not_applicable"]) | reclassified)
    check_conformance_ratchet(base_inv, head_inv)
    sys.stdout.write(
        "Conformance ratchet OK: "
        f"expected_failures {len(base_inv['expected_failures'])} -> "
        f"{len(head_inv['expected_failures'])}, "
        f"not_applicable {len(base_inv['not_applicable'])} -> {len(head_inv['not_applicable'])}, "
        f"exempt {len(base_inv['exempt'])} -> {len(head_inv['exempt'])}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
