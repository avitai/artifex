from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def normalized_text(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def test_core_runtime_docs_publish_explicit_estimation_and_sampling_contracts() -> None:
    trainer = normalized_text(REPO_ROOT / "docs/training/diffusion_trainer.md")

    trainer_fragments = [
        "`t` must have shape `(batch,)` or `(1,)`",
        "must match the data batch size or contain one element",
    ]
    for fragment in trainer_fragments:
        assert fragment in trainer


def test_blackjax_docs_and_examples_only_publish_live_wrapper_controls() -> None:
    explicit_rng_docs = [
        REPO_ROOT / "docs/core/blackjax_samplers.md",
        REPO_ROOT / "docs/tutorials/sampling/blackjax-example.md",
        REPO_ROOT / "docs/tutorials/sampling/blackjax-integration-examples.md",
        REPO_ROOT / "docs/tutorials/sampling/blackjax-sampling-examples.md",
    ]
    for path in explicit_rng_docs:
        contents = normalized_text(path)
        assert "`key=`" in contents, f"{path} must show the keyword key every run takes"
        assert "nnx.Rngs" not in contents, f"{path} still offers an nnx.Rngs to a pure function"

    dead_wrapper_control_paths = [
        REPO_ROOT / "docs/core/blackjax_samplers.md",
        REPO_ROOT / "docs/tutorials/sampling/blackjax-example.md",
        REPO_ROOT / "docs/tutorials/sampling/blackjax-integration-examples.md",
        REPO_ROOT / "docs/tutorials/sampling/blackjax-sampling-examples.md",
        REPO_ROOT / "examples/generative_models/sampling/blackjax_sampling_examples.py",
    ]
    for path in dead_wrapper_control_paths:
        contents = path.read_text(encoding="utf-8")
        assert "max_num_doublings" not in contents, (
            f"{path} still publishes dead NUTS wrapper controls"
        )
        assert "max_depth" not in contents, f"{path} still publishes dead NUTS wrapper controls"
