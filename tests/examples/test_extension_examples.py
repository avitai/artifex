"""What the three extension examples show, read from the run their pages come from."""

from typing import TypedDict

from substrax.testing.example_suite import ExampleRunner


DIRECTORY = "generative_models/extensions"


class Smoothing(TypedDict):
    """The results of ``custom_loss_extension``."""

    data: float
    without: float
    with_term: float
    smoothness: float


class Violations(TypedDict):
    """The violation metrics of one output of ``constraint_extension``."""

    violation_rate: float
    max_violation: float


class Constraint(TypedDict):
    """The results of ``constraint_extension``."""

    without: Violations
    constrained: Violations
    projected: Violations


class Schedule(TypedDict):
    """The results of ``scheduled_loss_extension``."""

    first_term: float
    last_term: float
    first_weight: float
    last_weight: float


def test_the_smoothness_term_smooths_the_reconstructions(example_run: ExampleRunner) -> None:
    """The registered term reaches the loss and lowers what it penalises."""
    results = example_run(f"{DIRECTORY}/custom_loss_extension.py").returned_as(Smoothing)

    assert results["smoothness"] > 0.0
    assert results["with_term"] < results["without"] < results["data"]


def test_the_penalty_lowers_the_violations_and_the_projection_ends_them(
    example_run: ExampleRunner,
) -> None:
    """Training moves the output towards the bounds; only the projection guarantees them."""
    results = example_run(f"{DIRECTORY}/constraint_extension.py").returned_as(Constraint)

    assert results["constrained"]["violation_rate"] < results["without"]["violation_rate"]
    assert results["constrained"]["max_violation"] < results["without"]["max_violation"]
    assert results["projected"] == {"violation_rate": 0.0, "max_violation": 0.0}


def test_the_term_is_off_at_the_start_and_on_at_the_end(example_run: ExampleRunner) -> None:
    """The objective evaluates the weight at the trainer's step."""
    results = example_run(f"{DIRECTORY}/scheduled_loss_extension.py").returned_as(Schedule)

    assert results["first_weight"] == results["first_term"] == 0.0
    assert results["last_weight"] == 0.5
    assert results["last_term"] > 0.0
