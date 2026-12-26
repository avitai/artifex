"""Contracts for the RL training surface and public docs."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_rl_api_reference_pages_render_live_symbols_via_mkdocstrings() -> None:
    """RL API reference pages should render configs, trainers, and batch types from source."""
    required_directives = {
        PROJECT_ROOT / "docs" / "training" / "reinforce.md": (
            "::: artifex.generative_models.training.rl.configs.REINFORCEConfig",
            "::: artifex.generative_models.training.rl.reinforce.REINFORCETrainer",
            "::: artifex.generative_models.training.rl.types.SequenceRolloutBatch",
        ),
        PROJECT_ROOT / "docs" / "training" / "ppo.md": (
            "::: artifex.generative_models.training.rl.configs.PPOConfig",
            "::: artifex.generative_models.training.rl.ppo.PPOTrainer",
        ),
        PROJECT_ROOT / "docs" / "training" / "grpo.md": (
            "::: artifex.generative_models.training.rl.configs.GRPOConfig",
            "::: artifex.generative_models.training.rl.grpo.GRPOTrainer",
            "::: artifex.generative_models.training.rl.types.GroupRolloutBatch",
        ),
        PROJECT_ROOT / "docs" / "training" / "dpo.md": (
            "::: artifex.generative_models.training.rl.configs.DPOConfig",
            "::: artifex.generative_models.training.rl.dpo.DPOTrainer",
            "::: artifex.generative_models.training.rl.types.PreferenceBatch",
        ),
    }

    for path, directives in required_directives.items():
        text = path.read_text(encoding="utf-8")
        for directive in directives:
            assert directive in text, f"{path} should render live API via mkdocstrings: {directive}"


def test_rl_docs_use_typed_rollout_batches_for_policy_gradient_trainers() -> None:
    """Policy-gradient RL docs should teach the typed rollout contracts."""
    per_file_contracts = {
        PROJECT_ROOT / "docs" / "training" / "reinforce.md": (
            "SequenceRolloutBatch",
            "GeneratedSequenceBatch",
            "GeneratedBatch",
        ),
        PROJECT_ROOT / "docs" / "training" / "ppo.md": (
            "SequenceRolloutBatch",
            "old_log_probs=",
            "advantages=",
            "returns=",
        ),
        PROJECT_ROOT / "docs" / "training" / "grpo.md": (
            "GroupRolloutBatch",
            "SequenceRolloutBatch",
            "group_size=",
            "sequence_rewards=",
        ),
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "rl-training.md": (
            "SequenceRolloutBatch",
            "GroupRolloutBatch",
            "GeneratedSequenceBatch",
            "PreferenceBatch",
        ),
    }

    for path, required_tokens in per_file_contracts.items():
        text = path.read_text(encoding="utf-8")
        for token in required_tokens:
            assert token in text, f"{path} should document the typed RL rollout contract: {token}"


def test_dpo_docs_use_typed_preference_batches_and_response_masks() -> None:
    """DPO docs should teach typed preference batches and response masks."""
    docs_to_check = [
        PROJECT_ROOT / "docs" / "training" / "dpo.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "rl-training.md",
    ]
    required_tokens = (
        "PreferenceBatch",
        "GeneratedSequenceBatch",
        "response_mask",
        "chosen_loss_mask",
        "rejected_loss_mask",
    )

    for path in docs_to_check:
        text = path.read_text(encoding="utf-8")
        for token in required_tokens:
            assert token in text, (
                f"{path} should document the typed DPO preference contract: {token}"
            )


def test_grpo_docs_document_reference_model_and_group_rollout_contract() -> None:
    """GRPO docs should document the current reference-model and rollout contract."""
    docs_to_check = [
        PROJECT_ROOT / "docs" / "training" / "grpo.md",
        PROJECT_ROOT / "docs" / "user-guide" / "training" / "rl-training.md",
    ]
    required_tokens = (
        "reference_model",
        "GroupRolloutBatch",
        "old_log_probs=",
    )

    for path in docs_to_check:
        text = path.read_text(encoding="utf-8")
        for token in required_tokens:
            assert token in text, f"{path} should document the current GRPO contract: {token}"


def test_rl_docs_reference_public_training_package() -> None:
    """Fine-tuning docs should point to the public RL package."""
    path = PROJECT_ROOT / "docs" / "fine_tuning" / "index.md"
    text = path.read_text(encoding="utf-8")
    required_tokens = (
        "artifex.generative_models.training",
        "DPOTrainer",
        "PPOTrainer",
        "GRPOTrainer",
        "REINFORCETrainer",
    )

    for token in required_tokens:
        assert token in text, f"{path} should point to the public RL training surface: {token}"


def test_rl_guide_describes_rl_trainers_as_standalone_helpers() -> None:
    """The RL guide should explain the standalone RL trainer surface."""
    path = PROJECT_ROOT / "docs" / "user-guide" / "training" / "rl-training.md"
    text = path.read_text(encoding="utf-8")
    required_tokens = (
        "standalone optimizer helpers",
        "CallbackList",
        "SequenceRolloutBatch",
    )

    for token in required_tokens:
        assert token in text, f"{path} should explain the real RL trainer shape: {token}"
