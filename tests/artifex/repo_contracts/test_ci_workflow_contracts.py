from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
SETUP_ACTION = "./.github/actions/setup-artifex"
REUSABLE_WORKFLOW = re.compile(r"^avitai/substrax/\.github/workflows/[\w-]+\.yml@[0-9a-f]{40}$")
# A workflow of this repository called from another one of them, at the caller's commit.
LOCAL_WORKFLOW = re.compile(r"^\./(?P<path>\.github/workflows/[\w-]+\.yml)$")
# substrax's examples workflow takes the gate's answer as an input and stands its job down only
# on 'true' (`if: ${{ inputs.already-tested != 'true' }}`), the rule this file holds ci.yml to.
GATE_PASSTHROUGH = "${{ needs.already_tested.outputs.skip }}"


def _load_pyproject() -> dict[str, object]:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())


def _load_yaml(relative_path: str) -> dict[str, object]:
    with (REPO_ROOT / relative_path).open() as handle:
        return yaml.load(handle, Loader=yaml.BaseLoader)


def _read(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text()


def _ci_policy() -> dict[str, object]:
    pyproject = _load_pyproject()
    tool = pyproject["tool"]
    artifex = tool["artifex"]
    return artifex["ci"]


def test_pyproject_declares_reviewed_ci_roles() -> None:
    """The CI role split should live in pyproject; advisory ignores live in audit-lock's table."""
    policy = _ci_policy()

    assert policy["tooling_python"] == "3.12"
    assert policy["compatibility_python"] == ["3.12", "3.13"]
    assert policy["pyright_enforcement"] == "blocking"
    assert policy["smoke_package"] == "artifex"
    assert policy["smoke_exports"] == ["generative_models"]
    assert policy["blocking_workflows"] == [
        ".github/workflows/ci.yml",
        ".github/workflows/build-verification.yml",
        ".github/workflows/security.yml",
    ]
    assert policy["informational_workflows"] == [
        ".github/workflows/codspeed.yml",
        ".github/workflows/examples-nightly.yml",
        ".github/workflows/macos.yml",
        ".github/workflows/quality-checks.yml",
        ".github/workflows/upstream-compat.yml",
    ]
    # The audit and its ignores are substrax's audit-lock action and its table.
    assert "security" not in policy


def test_security_audits_the_whole_lock_through_substrax_audit_lock() -> None:
    """Security runs the stack's shared lock audit, pinned by commit, and no pip-audit of its own.

    An audit of the installed environment sees only the extras installed there; audit-lock
    exports every extra and dependency group from the lock and audits each export against
    PyPI and OSV. The scans after it run whatever it found, so a red job names every failure.
    """
    steps = _load_yaml(".github/workflows/security.yml")["jobs"]["security-audit"]["steps"]
    audit = [step for step in steps if "audit-lock@" in step.get("uses", "")]

    assert len(audit) == 1
    assert re.fullmatch(
        r"avitai/substrax/\.github/actions/audit-lock@[0-9a-f]{40}", audit[0]["uses"]
    )
    assert not [step for step in steps if "pip-audit" in step.get("run", "")]
    scans = [step for step in steps if "bandit" in step.get("run", "")]
    assert len(scans) == 1
    assert scans[0].get("if") == "${{ !cancelled() }}"


def test_policy_workflows_use_checked_in_setup_action_instead_of_inline_bootstrap() -> None:
    """Tracked CI workflows should reuse one setup owner instead of copy-pasting bootstrap."""
    policy = _ci_policy()

    for relative_path in policy["blocking_workflows"] + policy["informational_workflows"]:
        workflow = _load_yaml(relative_path)
        contents = _read(relative_path)

        assert "actions/setup-python@" not in contents
        assert "astral-sh/setup-uv@" not in contents
        assert "uv pip install -e" not in contents

        for name, job in workflow["jobs"].items():
            if "steps" not in job:
                # A job calling a reusable workflow sets up in that workflow: substrax's, pinned
                # by commit as every other shared action here is, or one of this repository's
                # own, which this loop holds to the same rule when it reaches it.
                called = job.get("uses", "")
                local = LOCAL_WORKFLOW.match(called)
                assert REUSABLE_WORKFLOW.match(called) or local, f"{relative_path}: {name}"
                if local:
                    assert local["path"] in policy["blocking_workflows"], f"{relative_path}: {name}"
                continue
            setup_steps = [step for step in job["steps"] if step.get("uses") == SETUP_ACTION]
            runs_uv = any("uv " in step.get("run", "") for step in job["steps"])
            # A job that needs no Python (the already-tested gate reads git and gh) sets up none.
            assert len(setup_steps) == (1 if runs_uv else 0), f"{relative_path}: {name}"


def test_the_upstream_compatibility_job_upgrades_through_the_setup_action() -> None:
    """The newest JAX stack is resolved with the project's requirements by the one setup owner.

    An inline ``uv pip install --upgrade <name>`` does not hold the installed packages' bounds:
    it put protobuf 7 beside wandb, whose release requires protobuf below 7.
    """
    job = _load_yaml(".github/workflows/upstream-compat.yml")["jobs"]["latest-jax-stack"]
    setup = [step for step in job["steps"] if step.get("uses") == SETUP_ACTION]

    assert len(setup) == 1
    assert setup[0]["with"]["upgrade-packages"].split() == [
        "jax",
        "jaxlib",
        "flax",
        "optax",
        "orbax-checkpoint",
    ]
    assert not [step for step in job["steps"] if "uv pip install" in step.get("run", "")]


UPSTREAM_WORKFLOW = ".github/workflows/upstream-compat.yml"
# A shard's limit, a decision of 2026-11-30. One job ran the whole selection under 90 minutes
# until the suite outgrew it (47, 55 and 72 minutes over three weeks, then cancelled at 90
# minutes 98% through 8,764 tests, the longest of which took 154 s). No per-shard limit keeps
# the total at 90, so the total allowance is now four times this: 240 minutes. Over 152
# ubuntu-latest shard jobs of the same split in ci.yml (19 runs, 2026-11-20 to 30, with
# coverage) a shard took 15.5 to 43.5 minutes, median 27.6, and each run's slowest took 25.9
# to 43.5, so 60 is 38% over the slowest shard observed. The band is not stationary: tests
# were added over those ten days, and a shard's mean went from 24.8 minutes (first six runs)
# to 30.4 (last six). A shard reaching this limit therefore means the suite grew, which is
# a reason to divide it further or to find what slowed, never to raise the figure. Those
# figures are of four shards split by count; the selection now runs in six balanced by
# .test_durations, and the limit is derived again from the first runs of that split.
UPSTREAM_TIMEOUT_MINUTES = "60"


def test_the_upstream_compatibility_job_runs_the_unit_selection_in_shards() -> None:
    """The newest JAX stack runs ci.yml's unit selection, split as ci.yml splits it.

    Each shard takes its group of one collection in one order (the run's id is every shard's
    seed), so each test runs in exactly one shard, and a red shard does not stop the others.
    """
    ci = _load_yaml(".github/workflows/ci.yml")
    workflow = _load_yaml(UPSTREAM_WORKFLOW)
    job = workflow["jobs"]["latest-jax-stack"]
    command = next(
        step["run"] for step in job["steps"] if step.get("name") == "Run the unit test subset"
    )
    ci_command = next(
        step["run"]
        for step in ci["jobs"]["unit_tests"]["steps"]
        if step.get("name") == "Run unit tests with coverage"
    )
    selection = re.compile(r'pytest tests/ (?:-v )?-m "([^"]+)"')
    shards = int(workflow["env"]["UNIT_TEST_SHARDS"])

    assert shards == int(ci["env"]["UNIT_TEST_SHARDS"])
    assert job["strategy"]["matrix"] == {"group": [str(group) for group in range(1, shards + 1)]}
    assert job["strategy"]["fail-fast"] == "false"
    assert selection.search(command)[1] == selection.search(ci_command)[1]
    assert '--splits "$UNIT_TEST_SHARDS"' in command
    assert "--group ${{ matrix.group }}" in command
    assert "--splitting-algorithm least_duration" in command
    assert "--randomly-seed=${{ github.run_id }}" in command
    assert "--no-cov" in command
    assert job["timeout-minutes"] == UPSTREAM_TIMEOUT_MINUTES


def test_the_setup_action_upgrades_named_packages_with_the_project_s_requirements() -> None:
    """Each named package is upgraded in one resolution of the editable target, then checked."""
    action = _load_yaml(".github/actions/setup-artifex/action.yml")
    install = next(
        step
        for step in action["runs"]["steps"]
        if step.get("name") == "Install Artifex environment"
    )

    assert action["inputs"]["upgrade-packages"]["default"] == ""
    assert install["env"]["UPGRADE_PACKAGES"] == "${{ inputs.upgrade-packages }}"
    assert "--exclude-newer false" in install["run"]
    assert '--upgrade-package "$package"' in install["run"]
    assert 'uv pip install -e "$editable_target" "${upgrade_args[@]}"' in install["run"]
    assert "uv pip check" in install["run"]


def test_shared_setup_action_uses_current_pinned_uv_toolchain() -> None:
    """The shared setup action should not regress to an old uv that rejects uv.lock."""
    action = _load_yaml(".github/actions/setup-artifex/action.yml")
    install_uv = next(step for step in action["runs"]["steps"] if step.get("name") == "Install uv")

    assert install_uv["uses"] == "astral-sh/setup-uv@v10.2.0"
    assert install_uv["with"]["version"] == "0.13.4"


def test_pyproject_configures_uv_version_floor_and_external_cooldown() -> None:
    """``pyproject.toml`` enforces ``uv>=0.13.4`` and a 7-day cooldown with Avitai siblings exempt."""
    uv_cfg = _load_pyproject()["tool"]["uv"]
    assert uv_cfg["required-version"] == ">=0.13.4"
    assert uv_cfg["exclude-newer"] == "7 days"
    exempt = uv_cfg["exclude-newer-package"]
    for package in ("avitai-artifex", "calibrax", "datarax", "substrax"):
        assert exempt[package] is False


def test_build_verification_locks_wheel_install_to_uv_lock_constraints() -> None:
    """PR build verification constrains wheel installs via ``uv export --frozen`` + ``-c``."""
    workflow = _load_yaml(".github/workflows/build-verification.yml")
    steps = workflow["jobs"]["build"]["steps"]
    install_runs = [step["run"] for step in steps if "uv pip install" in step.get("run", "")]
    assert len(install_runs) >= 1
    for run_script in install_runs:
        assert "uv export --frozen" in run_script
        assert " -c " in run_script


def test_upstream_compat_tests_fresh_pypi_wheel_without_cooldown() -> None:
    """Weekly upstream compatibility canary verifies unpinned PyPI wheel installs."""
    workflow = _load_yaml(UPSTREAM_WORKFLOW)
    fresh_job = workflow["jobs"]["fresh-pypi-install"]
    runs = "\n".join(step.get("run", "") for step in fresh_job["steps"])
    assert "--refresh --exclude-newer false" in runs


def test_workflow_roles_and_blocking_quality_commands_are_explicit() -> None:
    """Blocking checks should stay explicit, and security should run on the automatic gate."""
    ci_workflow = _load_yaml(".github/workflows/ci.yml")
    build_workflow = _load_yaml(".github/workflows/build-verification.yml")
    quality_workflow = _load_yaml(".github/workflows/quality-checks.yml")
    security_workflow = _load_yaml(".github/workflows/security.yml")

    ci_contents = _read(".github/workflows/ci.yml")
    build_contents = _read(".github/workflows/build-verification.yml")
    quality_contents = _read(".github/workflows/quality-checks.yml")
    security_contents = _read(".github/workflows/security.yml")

    assert set(ci_workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert set(build_workflow["on"]) == {
        "push",
        "pull_request",
        "workflow_dispatch",
        "workflow_call",
    }
    assert set(quality_workflow["on"]) == {"workflow_dispatch"}
    assert set(security_workflow["on"]) == {"push", "pull_request", "schedule", "workflow_dispatch"}

    assert "uv run ruff check --output-format=github" in ci_contents
    assert "uv run ruff format --check" in ci_contents
    assert "uv run pyright --warnings" not in ci_contents

    for contents in (build_contents, quality_contents, security_contents):
        assert "uv run ruff check --output-format=github" not in contents
        assert "uv run ruff format --check" not in contents
        assert "continue-on-error" not in contents

    assert "uv run pyright --warnings" not in build_contents
    assert "uv run pyright --warnings --outputjson" in quality_contents
    assert "uv run pyright --warnings" not in security_contents
    assert "Advisory Security Audit" not in security_contents
    assert security_workflow["jobs"]["security-audit"]["name"] == "Security Audit"
    assert "scheduled and manual by design" not in security_contents


def test_partial_ci_coverage_jobs_defer_threshold_to_combined_report() -> None:
    """Partial coverage producers should not apply the repo-wide fail-under threshold."""
    workflow = _load_yaml(".github/workflows/ci.yml")

    for job_name, step_name in (
        ("integration_tests", "Run integration tests"),
        ("e2e_tests", "Run end-to-end tests"),
    ):
        step = next(
            step for step in workflow["jobs"][job_name]["steps"] if step.get("name") == step_name
        )
        command = step["run"]

        assert "--cov=src/artifex" in command
        assert "--cov-fail-under=0" in command

    coverage_step = next(
        step
        for step in workflow["jobs"]["coverage"]["steps"]
        if step.get("name") == "Combine coverage reports"
    )

    assert "uv run coverage report" in coverage_step["run"]


CAP_OVERRIDES = ("--cov-fail-under", "--no-cov", "-o addopts", "--override-ini")


def coverage_cap_violations(workflow: dict, pyproject: dict) -> list[str]:
    """Return why CI would not fail below the coverage cap, if it would not."""
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    addopts = " ".join(addopts) if isinstance(addopts, list) else addopts
    caps = [int(cap) for cap in re.findall(r"--cov-fail-under[= ](\d+)", addopts)]
    report_cap = pyproject["tool"]["coverage"]["report"].get("fail_under")
    unit_job = workflow["jobs"]["unit_tests"]
    unit_command = next(
        step["run"]
        for step in unit_job["steps"]
        if step.get("name") == "Run unit tests with coverage"
    )
    coverage_job = workflow["jobs"]["coverage"]
    combine_command = next(
        step["run"]
        for step in coverage_job["steps"]
        if step.get("name") == "Combine coverage reports"
    )

    problems = []
    if not caps or min(caps) < 80:
        problems.append(f"pytest addopts cap is {caps}, not at least 80")
    if report_cap is None or float(report_cap) < 80:
        problems.append(f"[tool.coverage.report] fail_under is {report_cap}, not at least 80")
    if not {"push", "pull_request"} <= set(workflow["on"]):
        problems.append(f"CI runs on {sorted(workflow['on'])}, not on both push and pull_request")
    # A merge whose tree its pull request already tested (and so already held to the cap)
    # may stand the combined report down; no other condition may.
    problems += [
        f"job {name} only runs when {job['if']}"
        for name, job in (("unit_tests", unit_job), ("coverage", coverage_job))
        if job.get("if", GATE_CONDITION) != GATE_CONDITION
    ]
    # A shard runs part of the suite, so it does not hold the cap itself (--cov-fail-under=0);
    # the unit coverage job holds each leg's shards, combined, to it instead.
    problems += [
        f"the unit test command overrides the cap with {override}"
        for override in CAP_OVERRIDES
        if override in unit_command.replace("--cov-fail-under=0", "")
    ]
    problems += unit_coverage_violations(workflow)
    if "uv run coverage report" not in combine_command or "--fail-under=0" in combine_command:
        problems.append("the combined coverage job does not run coverage report against fail_under")
    return problems


UNIT_COVERAGE_STEP = "Hold the leg's combined shards to the coverage cap"


def unit_coverage_violations(workflow: dict) -> list[str]:
    """Return why a unit test leg could pass below the coverage cap, if it could."""
    jobs = workflow["jobs"]
    gate = jobs.get("unit_coverage")
    if gate is None:
        return ["no unit_coverage job holds each unit test leg's combined shards to the cap"]
    unit_legs = {
        axis: values
        for axis, values in jobs["unit_tests"]["strategy"]["matrix"].items()
        if axis != "group"
    }
    command = next(
        (step["run"] for step in gate["steps"] if step.get("name") == UNIT_COVERAGE_STEP), ""
    )

    problems = []
    if gate["strategy"]["matrix"] != unit_legs:
        problems.append("unit_coverage does not run once per unit test leg")
    if "unit_tests" not in _needs(gate):
        problems.append("unit_coverage does not wait on the unit tests")
    # As for the unit tests: only a merge of a tree its pull request already held to the cap
    # may stand the leg's report down.
    if gate.get("if", GATE_CONDITION) != GATE_CONDITION:
        problems.append(f"unit_coverage only runs when {gate['if']}")
    if "uv run coverage report" not in command or "--fail-under" in command:
        problems.append("unit_coverage does not run coverage report against fail_under")
    if "UNIT_TEST_SHARDS" not in command:
        problems.append("unit_coverage does not check that every shard's data arrived")
    return problems


def test_ci_fails_below_the_coverage_cap() -> None:
    """Unit tests and the combined report both fail below pyproject's floor on every change."""
    pyproject = _load_pyproject()

    assert coverage_cap_violations(_load_yaml(".github/workflows/ci.yml"), pyproject) == []


def _without_the_unit_coverage_job(workflow: dict) -> None:
    del workflow["jobs"]["unit_coverage"]


def _unit_coverage_overriding_the_cap(workflow: dict) -> None:
    step = next(
        step
        for step in workflow["jobs"]["unit_coverage"]["steps"]
        if step.get("name") == UNIT_COVERAGE_STEP
    )
    step["run"] = step["run"].replace("coverage report", "coverage report --fail-under=0")


def _unit_coverage_over_one_python_only(workflow: dict) -> None:
    workflow["jobs"]["unit_coverage"]["strategy"]["matrix"]["python-version"] = ["3.12"]


def _a_shard_without_coverage(workflow: dict) -> None:
    step = next(
        step
        for step in workflow["jobs"]["unit_tests"]["steps"]
        if step.get("name") == "Run unit tests with coverage"
    )
    step["run"] += " --no-cov"


@pytest.mark.parametrize(
    "weaken",
    [
        _without_the_unit_coverage_job,
        _unit_coverage_overriding_the_cap,
        _unit_coverage_over_one_python_only,
        _a_shard_without_coverage,
    ],
)
def test_the_coverage_cap_check_fails_a_workflow_that_lets_a_leg_pass_below_it(
    weaken: Callable[[dict], None],
) -> None:
    """The control: each way of letting a unit test leg pass below the cap is reported."""
    workflow = _load_yaml(".github/workflows/ci.yml")
    weaken(workflow)

    assert coverage_cap_violations(workflow, _load_pyproject()) != []


def test_every_shard_of_a_run_takes_its_group_of_one_collection_in_one_order() -> None:
    """Each test runs in exactly one shard: one group per shard, one seed for every shard.

    pytest-split assigns the collection after pytest-randomly orders it, and tests with the same
    name keep that order, so shards seeded differently could each run or each skip one of them.
    """
    workflow = _load_yaml(".github/workflows/ci.yml")
    shards = int(workflow["env"]["UNIT_TEST_SHARDS"])
    job = workflow["jobs"]["unit_tests"]
    command = next(
        step["run"] for step in job["steps"] if step.get("name") == "Run unit tests with coverage"
    )

    assert job["strategy"]["matrix"]["group"] == [str(group) for group in range(1, shards + 1)]
    assert '--splits "$UNIT_TEST_SHARDS"' in command
    assert "--group ${{ matrix.group }}" in command
    assert "--randomly-seed=${{ github.run_id }}" in command


def test_ci_uploads_no_coverage_to_codecov() -> None:
    """coverage.py in CI is the coverage gate; no workflow uploads to Codecov."""
    uses = [
        str(step.get("uses", ""))
        for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
        for job in _load_yaml(str(path.relative_to(REPO_ROOT))).get("jobs", {}).values()
        for step in job.get("steps", [])
    ]

    assert any(action.startswith("actions/checkout@") for action in uses)
    assert [action for action in uses if action.startswith("codecov/")] == []


def test_ci_coverage_artifacts_include_hidden_coverage_data_files() -> None:
    """Coverage aggregation needs the raw hidden .coverage files, not just XML reports."""
    workflow = _load_yaml(".github/workflows/ci.yml")

    for job_name in ("unit_tests", "integration_tests", "e2e_tests"):
        upload_step = next(
            step
            for step in workflow["jobs"][job_name]["steps"]
            if step.get("name") == "Upload test results"
        )

        assert ".coverage" in upload_step["with"]["path"]
        assert upload_step["with"]["include-hidden-files"] == "true"


def test_build_verification_matches_compatibility_matrix_and_install_smoke_policy() -> None:
    """Build verification should cover the reviewed compatibility matrix and a clean import contract."""
    policy = _ci_policy()
    workflow = _load_yaml(".github/workflows/build-verification.yml")
    job = workflow["jobs"]["build"]
    smoke_step = next(
        step for step in job["steps"] if step.get("name") == "Run install smoke contract"
    )
    smoke_command = smoke_step["run"]

    assert job["strategy"]["matrix"]["python-version"] == policy["compatibility_python"]
    assert f"from {policy['smoke_package']} import generative_models" in smoke_command
    assert "Successfully imported artifex" not in smoke_command
    assert "uv run pyright" not in _read(".github/workflows/build-verification.yml")


MACOS_WORKFLOW = ".github/workflows/macos.yml"
CODSPEED_WORKFLOW = ".github/workflows/codspeed.yml"
# The stack's one CodSpeed workflow, pinned by commit: the job holds id-token: write, and a tag
# can be moved to other code.
CODSPEED_CALL = re.compile(r"^avitai/substrax/\.github/workflows/codspeed\.yml@[0-9a-f]{40}$")
BENCHMARKS = "tests/artifex/benchmarks/performance/"
MACOS_RUNNER = "macos-15"
INPUT_RUNNER = "${{ inputs.os || 'ubuntu-latest' }}"
MAIN_MOVED = re.compile(r"^avitai/substrax/\.github/actions/main-moved@[0-9a-f]{40}$")
NIGHT_RUNS = "needs.main_moved.outputs.unchanged != 'true'"


def macos_on_push_violations(workflow: dict) -> list[str]:
    """Return the jobs of a push or pull-request workflow that could take a macOS runner."""
    if not set(workflow["on"]) & {"push", "pull_request"}:
        return []
    called_with_a_runner = "os" in (workflow["on"].get("workflow_call") or {}).get("inputs", {})
    problems = []
    for name, job in workflow["jobs"].items():
        if "steps" not in job:
            continue
        runner = job.get("runs-on")
        allowed = {"ubuntu-latest", "ubuntu-slim"}
        if called_with_a_runner:
            allowed.add(INPUT_RUNNER)
        if runner not in allowed:
            problems.append(f"{name} runs on {runner}")
        if "macos" in json.dumps(job.get("strategy", {})):
            problems.append(f"{name} has a macOS matrix leg")
    return problems


@pytest.mark.parametrize(
    "path",
    sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")),
    ids=lambda path: path.name,
)
def test_no_push_or_pull_request_takes_a_macos_runner(path: Path) -> None:
    """macOS runners are scarce and queue for hours, so a push or pull request never waits on one.

    The suite and the build run there nightly, on demand and before a release (macos.yml). A
    workflow that macos.yml calls takes its runner as an input that defaults to ubuntu.
    """
    workflow = _load_yaml(str(path.relative_to(REPO_ROOT)))

    assert macos_on_push_violations(workflow) == []


def _a_macos_leg_on_main(workflow: dict) -> None:
    workflow["jobs"]["unit_tests"]["strategy"]["matrix"]["os"] = (
        "${{ fromJSON(github.ref == 'refs/heads/main' && '[\"ubuntu-latest\", \"macos-15\"]'"
        " || '[\"ubuntu-latest\"]') }}"
    )


def _a_job_on_a_macos_runner(workflow: dict) -> None:
    workflow["jobs"]["unit_tests"]["runs-on"] = MACOS_RUNNER


def _a_runner_input_nothing_declares(workflow: dict) -> None:
    workflow["jobs"]["unit_tests"]["runs-on"] = INPUT_RUNNER


@pytest.mark.parametrize(
    "weaken",
    [_a_macos_leg_on_main, _a_job_on_a_macos_runner, _a_runner_input_nothing_declares],
)
def test_the_macos_check_fails_a_push_workflow_that_takes_a_macos_runner(
    weaken: Callable[[dict], None],
) -> None:
    """The control: each way of putting a push or pull request on macOS is reported."""
    workflow = _load_yaml(".github/workflows/ci.yml")
    weaken(workflow)

    assert macos_on_push_violations(workflow) != []


def test_macos_runs_nightly_when_main_has_moved_and_on_demand() -> None:
    """The macOS workflow runs on a schedule and by hand, and stands down on a quiet night.

    The compare is substrax's main-moved action, pinned by commit: only a scheduled run compares,
    so the release's manual run always measures.
    """
    workflow = _load_yaml(MACOS_WORKFLOW)
    jobs = workflow["jobs"]
    compare = jobs["main_moved"]["steps"]

    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert len(compare) == 1
    assert MAIN_MOVED.match(compare[0]["uses"]), compare[0]["uses"]
    assert compare[0]["with"] == {"workflow": "macos.yml"}
    assert jobs["main_moved"]["outputs"]["unchanged"] == (
        f"${{{{ steps.{compare[0]['id']}.outputs.unchanged }}}}"
    )
    assert workflow["permissions"]["actions"] == "read", "main-moved reads this workflow's runs"
    for name in ("unit_tests", "build"):
        assert "main_moved" in _needs(jobs[name]), name
        assert NIGHT_RUNS in jobs[name]["if"], name


def test_the_macos_night_runs_the_unit_selection_and_the_build_under_a_runner_cap() -> None:
    """macOS measures what a pull request measures on ubuntu, two runners at a time.

    The unit tests take the same selection and the same sharding as ci.yml's; coverage is the
    ubuntu legs' job. The build is build-verification.yml itself, called with the macOS runner
    after the tests, so the night never holds more than the cap.
    """
    ci = _load_yaml(".github/workflows/ci.yml")
    workflow = _load_yaml(MACOS_WORKFLOW)
    unit, build = workflow["jobs"]["unit_tests"], workflow["jobs"]["build"]
    step_name = "Run unit tests"
    command = next(step["run"] for step in unit["steps"] if step.get("name") == step_name)
    ci_command = next(
        step["run"]
        for step in ci["jobs"]["unit_tests"]["steps"]
        if step.get("name") == "Run unit tests with coverage"
    )
    selection = re.compile(r'pytest tests/ -v -m "([^"]+)"')
    shards = int(workflow["env"]["UNIT_TEST_SHARDS"])

    assert unit["runs-on"] == MACOS_RUNNER
    assert unit["strategy"]["max-parallel"] == "2"
    assert unit["strategy"]["fail-fast"] == "false"
    assert unit["strategy"]["matrix"]["python-version"] == _ci_policy()["compatibility_python"]
    assert unit["strategy"]["matrix"]["group"] == [str(group) for group in range(1, shards + 1)]
    assert selection.search(command)[1] == selection.search(ci_command)[1]
    assert '--splits "$UNIT_TEST_SHARDS"' in command
    assert "--group ${{ matrix.group }}" in command
    assert "--randomly-seed=${{ github.run_id }}" in command
    assert "--no-cov" in command
    assert build["uses"] == "./.github/workflows/build-verification.yml"
    assert build["with"] == {"os": MACOS_RUNNER}
    assert "unit_tests" in _needs(build)
    assert "!cancelled()" in build["if"], "a red test leg still reports the build"


def test_benchmarks_are_measured_by_the_stacks_codspeed_workflow() -> None:
    """Speed is measured by substrax's CodSpeed workflow, never gated on seconds here.

    That workflow owns the runner (CodSpeed's bare-metal machine, one type for every run), the
    walltime mode, the fork guard and the run of the benchmarks as tests while the repository has
    no CodSpeed credentials. This repository names its benchmarks, grants the OIDC upload its
    permission and passes its secrets on.
    """
    workflow = _load_yaml(CODSPEED_WORKFLOW)
    job = workflow["jobs"]["benchmarks"]

    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert list(workflow["jobs"]) == ["benchmarks"]
    assert CODSPEED_CALL.match(job["uses"]), job["uses"]
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert job["with"] == {"benchmarks": BENCHMARKS}
    assert job["secrets"] == "inherit"
    assert "steps" not in job


def test_the_codspeed_job_installs_the_performance_extra() -> None:
    """pytest-codspeed comes from the ``performance`` extra, which only this job installs.

    The shared workflow syncs ``--extra test --extra performance`` from the lock unless its
    caller says otherwise, and this caller does not.
    """
    extras = _load_pyproject()["project"]["optional-dependencies"]
    job = _load_yaml(CODSPEED_WORKFLOW)["jobs"]["benchmarks"]

    assert [name for name in extras["performance"] if name.startswith("pytest-codspeed")]
    assert not [name for name in extras["test"] if name.startswith("pytest-codspeed")]
    assert "sync-args" not in job["with"]


def test_the_benchmark_directory_holds_benchmarks_that_wait_and_assert() -> None:
    """CodSpeed times every test in the directory that takes ``benchmark`` or carries its marker.

    With ``--codspeed`` a test marked ``benchmark`` has its whole body timed and every other
    test is deselected (pytest-codspeed's ``should_benchmark_item``), so the marker is not used
    here: a benchmark takes the fixture and times one call.
    """
    directory = REPO_ROOT / BENCHMARKS
    sources = {path: path.read_text(encoding="utf-8") for path in sorted(directory.glob("*.py"))}
    with_fixture = [path.name for path, text in sources.items() if "(self, benchmark)" in text]

    assert with_fixture == ["test_model_performance.py"]
    assert not [path.name for path, text in sources.items() if "mark.benchmark" in text]


def test_ci_has_no_performance_leg_and_keeps_no_benchmark_data() -> None:
    """Speed is measured by ``codspeed.yml`` on its own runner; ``ci.yml`` times nothing.

    The performance leg ran the benchmarks on ``ubuntu-latest``, where the same benchmark code
    read up to 2.25 times apart between runs, and kept none of the data: pytest-benchmark saved
    under ``.benchmarks/`` while an upload step read ``benchmark-results/``, so each of 27 jobs
    on main (2026-10-10 to 11-30) logged "No files were found with the provided path". Its tests
    with a pass or fail limit in seconds are gone, the benchmarks run in ``codspeed.yml``, and
    every other test it selected also runs in the unit leg.
    """
    jobs = _ci_jobs()
    steps = [step for job in jobs.values() for step in job.get("steps", [])]
    commands = " ".join(step.get("run", "") for step in steps)

    assert "performance_tests" not in jobs
    assert "benchmark or performance" not in commands
    assert "--benchmark-autosave" not in commands
    assert "pytest-benchmark" not in _load_pyproject()["tool"]


def test_the_build_takes_its_runner_from_the_caller() -> None:
    """build-verification.yml builds on ubuntu unless macos.yml calls it with another runner."""
    workflow = _load_yaml(".github/workflows/build-verification.yml")
    runner = workflow["on"]["workflow_call"]["inputs"]["os"]
    job = workflow["jobs"]["build"]

    assert runner["default"] == "ubuntu-latest"
    assert job["runs-on"] == INPUT_RUNNER
    assert "os" not in job["strategy"]["matrix"]


def test_macos_workflow_is_nightly_and_on_demand_not_release_blocking() -> None:
    """macOS runs nightly and on demand without blocking release tagging."""
    releasing = _read("RELEASING.md")
    assert "gh workflow run macos.yml --ref main" not in releasing
    assert ".github/workflows/macos.yml" in releasing


GATE_JOB = "already_tested"
# The quality gate is not gated: every other job waits on it, including the main-only
# performance job, and GitHub skips a job whose dependency skipped.
UNGATED_JOBS = frozenset({GATE_JOB, "quality"})
GATE_CONDITION = f"needs.{GATE_JOB}.outputs.skip != 'true'"


def _ci_jobs() -> dict[str, dict]:
    return _load_yaml(".github/workflows/ci.yml")["jobs"]


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _runs_only_on_main(job: dict) -> bool:
    """Whether the job's own condition confines it to a push to main."""
    return "refs/heads/main" in str(job.get("if", ""))


def _consults_the_gate(job: dict) -> bool:
    return f"needs.{GATE_JOB}.outputs.skip" in yaml.safe_dump(job)


def _skipped_by_the_gate(job: dict) -> bool:
    return f"needs.{GATE_JOB}.outputs.skip" in str(job.get("if", ""))


def _transitive_needs(name: str, jobs: dict[str, dict]) -> set[str]:
    """Every job ``name`` waits on, directly or through another."""
    pending, seen = [name], set()
    while pending:
        for dependency in _needs(jobs.get(pending.pop(), {})):
            if dependency not in seen:
                seen.add(dependency)
                pending.append(dependency)
    return seen


REQUIRED_JOB = "required"
ALLS_GREEN = re.compile(r"^re-actors/alls-green@[0-9a-f]{40}$")
ALLOWED_SKIPS = re.compile(
    r"^\$\{\{ github\.event_name != 'pull_request' && '([^']*)' \|\| '([^']*)' \}\}$"
)


def _job_names(listed: str) -> set[str]:
    return {name.strip() for name in listed.split(",") if name.strip()}


def test_one_required_check_reports_every_ci_job() -> None:
    """Branch protection names one check, and that check answers for every job of the run.

    A ruleset that listed jobs would miss a job added later and would wait for ever on a
    matrix leg that was renamed. ``required`` runs whatever the others did, needs each of
    them, and hands their results to alls-green, pinned by commit.
    """
    jobs = _ci_jobs()
    required = jobs[REQUIRED_JOB]
    report = required["steps"]

    assert required.get("name") == REQUIRED_JOB, "the ruleset matches the check by this name"
    assert required.get("if") == "always()", "a failed or skipped job must still be reported"
    assert set(_needs(required)) == set(jobs) - {REQUIRED_JOB}
    assert [bool(ALLS_GREEN.match(step.get("uses", ""))) for step in report] == [True]
    assert report[0]["with"]["jobs"] == "${{ toJSON(needs) }}"


def test_a_pull_request_may_skip_only_what_runs_on_main() -> None:
    """On a pull request a skipped job is a failure, unless the job never runs there.

    A push to main may also skip what the gate stands down. The names are derived from each
    job's own condition, so a job that gains or loses one changes what the check accepts.
    """
    jobs = _ci_jobs()
    main_only = {name for name, job in jobs.items() if _runs_only_on_main(job)}
    stood_down = {
        name
        for name, job in jobs.items()
        if _skipped_by_the_gate(job)
        or (REUSABLE_WORKFLOW.match(job.get("uses", "")) and _consults_the_gate(job))
    }

    expression = ALLOWED_SKIPS.match(jobs[REQUIRED_JOB]["steps"][0]["with"]["allowed-skips"])

    assert expression, jobs[REQUIRED_JOB]["steps"][0]["with"]["allowed-skips"]
    assert _job_names(expression.group(2)) == main_only, "what a pull request may skip"
    assert _job_names(expression.group(1)) == main_only | stood_down, "what a push may skip"


def test_the_gate_reports_a_skip_only_for_a_push() -> None:
    """A manual run re-measures the tree on purpose and must not be skipped."""
    gate = _ci_jobs()[GATE_JOB]
    reported_by = gate["outputs"]["skip"]
    writers = [step for step in gate["steps"] if f"steps.{step.get('id')}.outputs" in reported_by]

    assert [step.get("if") for step in writers] == ["github.event_name == 'push'"]


GATE_ACTION = re.compile(r"^avitai/substrax/\.github/actions/already-tested@[0-9a-f]{40}$")


def test_the_gate_is_the_shared_action_pinned_to_a_commit() -> None:
    """The compare is substrax's already-tested action, pinned by commit, not a copy of it.

    The action finds the pull request a push merged (squash or rebase) and skips only when that
    pull request tested this tree and every one of its checks succeeded; its rules are tested
    in substrax. A full commit SHA pins exactly the code that runs.
    """
    compare = next(step for step in _ci_jobs()[GATE_JOB]["steps"] if step.get("id") == "compare")

    assert GATE_ACTION.match(compare.get("uses", "")), compare.get("uses")
    assert "run" not in compare, "the gate runs the shared action, not an inline script"


def test_a_job_that_repeats_the_pull_request_consults_the_gate() -> None:
    """Work a pull request already did over the same tree does not run again on the merge."""
    jobs = _ci_jobs()
    repeated = {
        name
        for name, job in jobs.items()
        if name not in UNGATED_JOBS | {REQUIRED_JOB} and not _runs_only_on_main(job)
    }

    ungated = sorted(name for name in repeated if not _consults_the_gate(jobs[name]))

    assert repeated >= {"unit_tests", "unit_coverage", "integration_tests", "e2e_tests", "coverage"}
    assert ungated == [], f"these repeat the pull request without consulting the gate: {ungated}"


def test_no_ci_job_is_confined_to_main() -> None:
    """Every job of ``ci.yml`` can run on a pull request, so a pull request may skip none.

    A job confined to main is first measured after the merge, and it must not wait on anything
    the already-tested gate stands down.
    """
    jobs = _ci_jobs()

    assert [name for name, job in jobs.items() if _runs_only_on_main(job)] == []


def test_an_unanswered_gate_leaves_the_work_running() -> None:
    """Where the gate answers nothing, every job runs as it would without it.

    The compare step does not run for a pull request or a manual run, and its lookups answer
    ``unknown`` rather than failing, so an empty output is ordinary. A consumer may only stand
    work down on ``'true'``.
    """
    for name, job in _ci_jobs().items():
        if name == GATE_JOB or not _consults_the_gate(job):
            continue
        assert GATE_JOB in _needs(job), name
        assert job.get("if") in (None, GATE_CONDITION), f"{name} runs only when {job.get('if')}"
        if REUSABLE_WORKFLOW.match(job.get("uses", "")):
            # The gate's answer passes through unchanged; the called workflow compares it.
            assert job.get("with", {}).get("already-tested") == GATE_PASSTHROUGH, name
            continue

        pattern = rf"needs\.{GATE_JOB}\.outputs\.skip\s*(==|!=)\s*'([a-z]+)'"
        compared = set(re.findall(pattern, yaml.safe_dump(job, width=10_000)))
        assert {value for _, value in compared} == {"true"}, f"{name} compares against {compared}"


def test_every_uv_cache_is_pruned_before_it_is_saved() -> None:
    """A saved uv cache holds only what uv built, not every wheel it downloaded.

    setup-uv prunes only when asked (``prune-cache`` defaults to false from v9); unpruned, the
    caches of the heavy extras grow to gigabytes each and evict the repository's other caches.
    """
    github = REPO_ROOT / ".github"
    documents = [
        *sorted(github.glob("workflows/*.yml")),
        *sorted(github.glob("actions/*/action.yml")),
    ]
    checked = 0
    unpruned: list[str] = []
    for path in documents:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        owners = {**document.get("jobs", {}), "runs": document.get("runs") or {}}
        for owner, body in owners.items():
            for step in body.get("steps", []):
                if not str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
                    continue
                checked += 1
                if (step.get("with") or {}).get("prune-cache") is not True:
                    unpruned.append(f"{path.relative_to(REPO_ROOT)}:{owner}")

    assert checked, "no setup-uv step found; the contract is reading the wrong files"
    assert unpruned == [], f"setup-uv steps saving an unpruned cache: {unpruned}"


PULL_REQUEST_RUNS_ONLY = "${{ github.event_name == 'pull_request' }}"
CODSPEED_GROUP = (
    "${{ github.workflow }}-${{ github.event_name == 'push' && github.sha || github.ref }}"
)


def _workflow_paths() -> list[Path]:
    return sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))


@pytest.mark.parametrize("path", _workflow_paths(), ids=lambda path: path.name)
def test_a_newer_push_cancels_the_run_it_supersedes(path: Path) -> None:
    """A newer push to a pull request cancels that pull request's superseded run.

    The group is keyed on the workflow and the ref, so only a run of the same workflow for the
    same pull request is cancelled. A push to main is never cancelled: each main commit keeps
    its main-only jobs, such as the performance measurement.
    """
    workflow = _load_yaml(f".github/workflows/{path.name}")
    if not set(workflow["on"]) & {"push", "pull_request"}:
        return
    concurrency = workflow.get("concurrency")
    assert isinstance(concurrency, dict), f"{path.name} declares no concurrency group"
    # In a called workflow github.workflow names the caller, so the group of one that is also
    # called carries its own name: it would otherwise be its caller's group, and the call would
    # be cancelled as a deadlock.
    own = f"-{path.stem}" if "workflow_call" in workflow["on"] else ""
    if path.name == "codspeed.yml":
        # CodSpeed reports a pull request against its base commit's measurement, so a push to
        # main is a group of its own commit: a burst of merges never replaces a pending run.
        assert concurrency == {"group": CODSPEED_GROUP, "cancel-in-progress": "true"}
        return
    assert concurrency.get("group") == f"${{{{ github.workflow }}}}{own}-${{{{ github.ref }}}}", (
        path.name
    )
    assert concurrency.get("cancel-in-progress") == PULL_REQUEST_RUNS_ONLY, path.name


MATRIX_PYTHON = "${{ matrix.python-version }}"
INPUT_PYTHON = "${{ inputs.python-version }}"
REQUIRE_PYTHON = "scripts/require_python.py"
SETUP_ACTION_FILE = ".github/actions/setup-artifex/action.yml"


def _runs(step: dict, command: str) -> bool:
    """Whether the step's script runs ``uv <command>``."""
    return re.search(rf"\buv {command}\b", str(step.get("run", ""))) is not None


def _python_matrix_jobs() -> dict[str, dict]:
    """Every job, by ``workflow:job``, whose own steps run once per matrix Python version."""
    return {
        f"{path.name}:{name}": job
        for path in _workflow_paths()
        for name, job in _load_yaml(f".github/workflows/{path.name}")["jobs"].items()
        if "python-version" in job.get("strategy", {}).get("matrix", {}) and "steps" in job
    }


def setup_action_python_violations(action: dict) -> list[str]:
    """Why the setup action could install or run another Python than it was asked for, if so."""
    steps = action["runs"]["steps"]
    syncs = [index for index, step in enumerate(steps) if _runs(step, "sync")]
    guards = [
        index
        for index, step in enumerate(steps)
        if REQUIRE_PYTHON in str(step.get("run", "")) and INPUT_PYTHON in str(step.get("run", ""))
    ]

    problems = [
        f"step {steps[index].get('name')!r} runs uv sync without UV_PYTHON={INPUT_PYTHON}"
        for index in syncs
        if (steps[index].get("env") or {}).get("UV_PYTHON") != INPUT_PYTHON
    ]
    if not syncs:
        problems.append("no step runs uv sync")
    if not guards or max(guards) < max(syncs, default=0):
        problems.append(f"no step after the last uv sync runs {REQUIRE_PYTHON} {INPUT_PYTHON}")
    return problems


def matrix_job_python_violations(name: str, job: dict) -> list[str]:
    """Why a leg of a Python version matrix could run another interpreter, if it could."""
    passed = [
        (step.get("with") or {}).get("python-version")
        for step in job["steps"]
        if step.get("uses") == SETUP_ACTION
    ]
    problems = []
    if passed != [MATRIX_PYTHON]:
        problems.append(f"{name} passes {passed} to the setup action, not [{MATRIX_PYTHON}]")
    problems += [
        f"{name}: step {step.get('name')!r} makes a venv and never checks it runs {MATRIX_PYTHON}"
        for step in job["steps"]
        if _runs(step, "venv") and f"{REQUIRE_PYTHON} {MATRIX_PYTHON}" not in step["run"]
    ]
    return problems


def test_every_python_matrix_leg_runs_its_matrix_version() -> None:
    """A leg named for a Python version runs that version, or fails.

    ``uv sync`` is a project command and takes its interpreter from ``.python-version`` (3.12)
    unless told otherwise. ``setup-python`` putting 3.13 first on the path does not change
    that, and neither does ``uv venv --python 3.13`` before it: the sync replaces that venv with
    one satisfying ``.python-version``. The "Python 3.13" legs ran CPython 3.12. ``UV_PYTHON``
    on the sync holds it to the version asked for, and ``scripts/require_python.py`` fails a
    leg whose interpreter is another version all the same, including the wheel's test venv.
    """
    jobs = _python_matrix_jobs()

    assert {"ci.yml:unit_tests", "macos.yml:unit_tests", "build-verification.yml:build"} <= set(
        jobs
    )
    assert setup_action_python_violations(_load_yaml(SETUP_ACTION_FILE)) == []
    assert [
        problem for name, job in jobs.items() for problem in matrix_job_python_violations(name, job)
    ] == []


UNIT_SHARDS = 12
DURATIONS = REPO_ROOT / ".test_durations"


def test_the_unit_selection_runs_in_twelve_shards_balanced_by_recorded_durations() -> None:
    """A run waits for its slowest unit shard, so the shards are balanced by duration.

    Split by test count, the slowest of four shards took 1.24 times the average (median of 38
    shard sets, 2026-11-20 to 11-30; 34.3 minutes against 28.1). pytest-split balances by the
    durations in ``.test_durations``, which it reads by default, and gives a test the file does
    not name the average. Setting up a shard takes seconds, so twelve shards cut wall-clock
    time per leg roughly in half relative to six shards.
    """
    workflow = _load_yaml(".github/workflows/ci.yml")
    (step,) = [
        step
        for step in workflow["jobs"]["unit_tests"]["steps"]
        if "--splits" in step.get("run", "")
    ]
    durations = json.loads(DURATIONS.read_text(encoding="utf-8"))

    assert int(workflow["env"]["UNIT_TEST_SHARDS"]) == UNIT_SHARDS
    assert "--splitting-algorithm least_duration" in step["run"]
    assert "--durations-path" not in step["run"]
    assert len(durations) > 5000, "the file names too few tests to balance the selection"
    assert [name for name in durations if not name.startswith("tests/")] == []
    assert [name for name, seconds in durations.items() if not seconds >= 0] == []


def test_integration_and_end_to_end_start_with_the_unit_tests() -> None:
    """Neither reads anything the unit tests produce, so neither waits for them.

    Run after the unit tests, the two added about four and a half minutes to the end of every
    run (run 46512079815: integration at +40.8 minutes, end-to-end at +42.8).
    """
    jobs = _ci_jobs()

    for name in ("integration_tests", "e2e_tests"):
        assert set(_needs(jobs[name])) == {"quality", GATE_JOB}, name
        assert "unit_tests" not in _transitive_needs(name, jobs), name


def test_publish_workflow_verifies_unlocked_fresh_wheel_install() -> None:
    """Publish must test the built wheel in an isolated, lockfile-free environment before upload."""
    workflow = _load_yaml(".github/workflows/publish.yml")
    jobs = workflow["jobs"]
    verify = jobs["verify-fresh-install"]

    assert set(_needs(verify)) == {"build"}
    assert not any(step.get("uses", "").startswith("actions/checkout@") for step in verify["steps"])
    run_scripts = "\n".join(step.get("run", "") for step in verify["steps"])
    assert "uv run --isolated --no-project --no-config" in run_scripts
    assert "import artifex" in run_scripts
    assert "from flax import nnx" in run_scripts

    for downstream in ("create-github-release", "publish-testpypi", "publish-pypi"):
        assert "verify-fresh-install" in set(_needs(jobs[downstream])), downstream
