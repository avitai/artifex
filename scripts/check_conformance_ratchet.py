"""PR-diff monotonic ratchet for NNX conformance expected failures, skips, and exemptions.

Usage:
    uv run python scripts/check_conformance_ratchet.py --dump
    uv run python scripts/check_conformance_ratchet.py --base origin/main
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

from substrax.testing.conformance_registry import check_conformance_ratchet, conformance_inventory


REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_inventory(root: Path) -> dict[str, list[str]]:
    """Return the conformance inventory for the checkout rooted at ``root``."""
    resolved_root = root.resolve()
    root_str = str(resolved_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    conformance_cases = importlib.import_module("tests.artifex.nnx_conformance.cases")
    cases = conformance_cases.all_cases()
    exempt = conformance_cases.EXEMPT
    inv = conformance_inventory(cases, exempt=exempt)
    legacy_kf = resolved_root / "tests/artifex/nnx_conformance/known_failures.py"
    if not inv["expected_failures"] and legacy_kf.exists():
        known_failures = importlib.import_module(
            "tests.artifex.nnx_conformance.known_failures"
        ).KNOWN_FAILURES
        not_applicable = conformance_cases.NOT_APPLICABLE
        return {
            "expected_failures": sorted(f"{name}::{check}" for name, check in known_failures),
            "not_applicable": sorted(f"{name}::{check}" for name, check in not_applicable),
            "exempt": sorted(set(exempt)),
        }
    return inv


def _extract_inventory_at_rev(rev: str, repo_root: Path = REPO_ROOT) -> dict[str, list[str]]:
    """Extract the conformance inventory from ``rev`` using an isolated temporary worktree."""
    script_path = Path(__file__).resolve()
    with tempfile.TemporaryDirectory(prefix="artifex-conformance-ratchet-") as tmpdir:
        subprocess.run(  # nosec B603 B607
            ["git", "worktree", "add", "--detach", tmpdir, rev],
            cwd=repo_root,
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
                [sys.executable, str(script_path), "--root", tmpdir, "--dump"],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                env=sub_env,
            )
            return json.loads(proc.stdout)
        finally:
            subprocess.run(  # nosec B603 B607
                ["git", "worktree", "remove", "--force", tmpdir],
                cwd=repo_root,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def main() -> int:
    """CLI entrypoint for dumping or ratcheting conformance inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root to inspect (defaults to this script's repository root)",
    )
    parser.add_argument("--dump", action="store_true", help="Print current inventory as JSON")
    parser.add_argument("--base", type=str, default=None, help="Git ref to ratchet against")
    args = parser.parse_args()

    root = args.root.resolve()
    head_inv = _extract_inventory(root)
    if args.dump or args.base is None:
        sys.stdout.write(json.dumps(head_inv, indent=2) + "\n")
        return 0

    base_inv = _extract_inventory_at_rev(args.base, repo_root=root)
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
