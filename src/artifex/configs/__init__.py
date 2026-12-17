"""Public convenience surface for the typed configuration runtime."""

from artifex.configs.utils.config_loader import (
    get_config_path,
    get_data_config,
    get_inference_config,
    get_protein_extensions_config,
    get_training_config,
    load_experiment_config,
)
from artifex.generative_models.core.configuration import (
    ArchitectureExtensionConfig,
    BaseConfig,
    BoxConstraintConfig,
    CategoricalDistribution,
    ChoiceDistribution,
    ConstraintExtensionConfig,
    DataConfig,
    DiffusionInferenceConfig,
    DistributedBackend,
    DistributedConfig,
    EvaluationExtensionConfig,
    ExperimentConfig,
    ExperimentTemplateConfig,
    ExperimentTemplateOverrides,
    ExtensionConfig,
    FlatBottomConstraintConfig,
    HyperparamSearchConfig,
    InferenceConfig,
    LossExtensionConfig,
    ModalityExtensionConfig,
    OptimizerConfig,
    ParameterDistribution,
    PotentialGuidanceConfig,
    ProteinDiffusionInferenceConfig,
    ProteinExtensionConfig,
    ProteinExtensionsConfig,
    ProteinMixinConfig,
    SamplingExtensionConfig,
    SchedulerConfig,
    SearchType,
    TrainingConfig,
    UniformDistribution,
)
from artifex.generative_models.core.configuration.management.templates import (
    ConfigTemplateManager,
    DISTRIBUTED_TEMPLATE,
    SIMPLE_TRAINING_TEMPLATE,
    template_manager,
)
from artifex.generative_models.core.configuration.management.versioning import (
    compute_config_hash,
    ConfigVersion,
    ConfigVersionRegistry,
)


__all__ = [
    # Base configs
    "BaseConfig",
    "ExperimentConfig",
    "ExperimentTemplateConfig",
    "ExperimentTemplateOverrides",
    # Data configs
    "DataConfig",
    # Training configs
    "TrainingConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    # Extension configs
    "ExtensionConfig",
    "ConstraintExtensionConfig",
    "BoxConstraintConfig",
    "FlatBottomConstraintConfig",
    "PotentialGuidanceConfig",
    "ProteinExtensionConfig",
    "ProteinExtensionsConfig",
    "ProteinMixinConfig",
    "ArchitectureExtensionConfig",
    "SamplingExtensionConfig",
    "LossExtensionConfig",
    "EvaluationExtensionConfig",
    "ModalityExtensionConfig",
    # Inference configs
    "InferenceConfig",
    "DiffusionInferenceConfig",
    "ProteinDiffusionInferenceConfig",
    # Distributed training
    "DistributedBackend",
    "DistributedConfig",
    # Hyperparameter search
    "SearchType",
    "ParameterDistribution",
    "CategoricalDistribution",
    "UniformDistribution",
    "ChoiceDistribution",
    "HyperparamSearchConfig",
    # Utility functions
    "get_config_path",
    "get_data_config",
    "get_inference_config",
    "get_protein_extensions_config",
    "get_training_config",
    "load_experiment_config",
    # Configuration versioning
    "ConfigVersion",
    "ConfigVersionRegistry",
    "compute_config_hash",
    # Configuration templates
    "ConfigTemplateManager",
    "template_manager",
    "SIMPLE_TRAINING_TEMPLATE",
    "DISTRIBUTED_TEMPLATE",
]
