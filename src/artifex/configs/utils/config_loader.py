"""Utilities for loading and processing configuration files."""

from pathlib import Path
from typing import Any, TypeVar

import yaml

from artifex.configs.utils.error_handling import (
    ConfigNotFoundError,
    safe_load_config,
)
from artifex.generative_models.core.configuration import (
    DataConfig,
    DiffusionInferenceConfig,
    DistributedConfig,
    ExperimentConfig,
    ExperimentTemplateConfig,
    HyperparamSearchConfig,
    InferenceConfig,
    ProteinDiffusionInferenceConfig,
    ProteinExtensionsConfig,
    TrainingConfig,
)
from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument
from artifex.generative_models.core.configuration.model_creation import (
    materialize_model_creation_config,
)


# Define paths
DEFAULT_CONFIG_DIR = Path(__file__).parent.parent / "defaults"
EXPERIMENT_CONFIG_DIR = Path(__file__).parent.parent / "experiments"
# The directories of the shipped configs, searched in this order for a name without a directory.
_SHIPPED_CONFIG_TYPES = (
    "experiments",
    "training",
    "data",
    "inference",
    "extensions",
    "distributed",
    "hyperparam",
    "models",
)
# The keys that tell which inference config a mapping holds: the first class with one of them.
_INFERENCE_CONFIG_KEYS: tuple[tuple[frozenset[str], type[InferenceConfig]], ...] = (
    (
        frozenset(
            {
                "target_seq_length",
                "backbone_atom_indices",
                "calculate_metrics",
                "visualize_structures",
                "save_as_pdb",
            }
        ),
        ProteinDiffusionInferenceConfig,
    ),
    (
        frozenset(
            {
                "sampler",
                "timesteps",
                "temperature",
                "sample_with_classifier_guidance",
                "guidance_scale",
                "save_intermediate_steps",
                "intermediate_step_interval",
                "seed",
            }
        ),
        DiffusionInferenceConfig,
    ),
)
# The same for every config document. A model config is not listed: it names its own type.
# The inference classes come last, because other classes have a ``seed`` too.
_DOCUMENT_KEYS: tuple[tuple[frozenset[str], type[ConfigDocument]], ...] = (
    (
        frozenset({"experiment_name", "model_config", "data_config", "training_config"}),
        ExperimentTemplateConfig,
    ),
    (frozenset({"model_cfg", "training_cfg", "data_cfg"}), ExperimentConfig),
    (frozenset({"optimizer", "scheduler", "num_epochs"}), TrainingConfig),
    (frozenset({"dataset_name", "data_dir", "split"}), DataConfig),
    (
        frozenset(
            {
                "backend",
                "world_size",
                "rank",
                "local_rank",
                "num_nodes",
                "num_processes_per_node",
            }
        ),
        DistributedConfig,
    ),
    (frozenset({"search_type", "search_space", "num_trials"}), HyperparamSearchConfig),
    (frozenset({"bond_length", "bond_angle", "backbone", "mixin"}), ProteinExtensionsConfig),
    *_INFERENCE_CONFIG_KEYS,
    (frozenset({"checkpoint_path"}), InferenceConfig),
)
TConfigDocument = TypeVar("TConfigDocument", bound=ConfigDocument)


def get_config_path(config_name: str, config_type: str | None = None) -> Path:
    """Get the full path to a configuration file.

    Args:
        config_name: Name of the configuration file or relative path
        config_type: Optional type of configuration (models, data, etc.)

    Returns:
        Path to the configuration file

    Raises:
        ConfigNotFoundError: If the configuration file cannot be found
    """
    search_paths: list[str] = []

    if Path(config_name).is_absolute():
        path = Path(config_name)
        if path.exists():
            return path
        search_paths.append(str(path))
    else:
        if config_name.endswith(".yaml") or config_name.endswith(".yml"):
            if config_type:
                path = DEFAULT_CONFIG_DIR / config_type / config_name
                search_paths.append(str(path))
                if path.exists():
                    return path

            if config_type:
                path = DEFAULT_CONFIG_DIR / config_type / config_name
            else:
                path = DEFAULT_CONFIG_DIR / config_name
            search_paths.append(str(path))
            if path.exists():
                return path

            path = EXPERIMENT_CONFIG_DIR / config_name
            search_paths.append(str(path))
            if path.exists():
                return path

        if config_type:
            path = DEFAULT_CONFIG_DIR / config_type / f"{config_name}.yaml"
            search_paths.append(str(path))
            if path.exists():
                return path

        path = DEFAULT_CONFIG_DIR / f"{config_name}.yaml"
        search_paths.append(str(path))
        if path.exists():
            return path

        path = EXPERIMENT_CONFIG_DIR / f"{config_name}.yaml"
        search_paths.append(str(path))
        if path.exists():
            return path

    raise ConfigNotFoundError(config_name, search_paths)


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file with error handling.

    Args:
        config_path: Path to the configuration file

    Returns:
        dictionary containing the configuration

    Raises:
        ConfigError: If the configuration cannot be loaded or is invalid
    """

    def _load_yaml(path: str | Path) -> dict[str, Any]:
        with open(path, encoding="utf-8") as f:
            payload = yaml.safe_load(f)
        if payload is None:
            raise ValueError("configuration file is empty")
        if not isinstance(payload, dict):
            raise ValueError(
                f"configuration file must contain a YAML mapping, got {type(payload).__name__}"
            )
        return payload

    return safe_load_config(_load_yaml, config_path)


def _load_typed_config_document(
    config_path: str | Path,
    config_dict: dict[str, Any],
    config_class: type[TConfigDocument],
) -> TConfigDocument:
    """Materialize a typed config document behind the canonical loader boundary."""

    def _build_typed_config(path: str | Path) -> TConfigDocument:
        del path
        return config_class.from_dict(config_dict)

    return safe_load_config(_build_typed_config, config_path)


def get_data_config(config_name: str) -> DataConfig:
    """Get a data configuration with error handling.

    Args:
        config_name: Name of the data configuration file

    Returns:
        Data configuration object

    Raises:
        ConfigError: If the configuration cannot be loaded or is invalid
    """
    config_path = get_config_path(config_name, "data")
    config_dict = load_yaml_config(config_path)
    return _load_typed_config_document(config_path, config_dict, DataConfig)


def get_training_config(config_name: str) -> TrainingConfig:
    """Get a training configuration with error handling.

    Args:
        config_name: Name of the training configuration file

    Returns:
        Training configuration object

    Raises:
        ConfigError: If the configuration cannot be loaded or is invalid
    """
    config_path = get_config_path(config_name, "training")
    config_dict = load_yaml_config(config_path)
    return _load_typed_config_document(config_path, config_dict, TrainingConfig)


def get_inference_config(config_name: str) -> InferenceConfig:
    """Get an inference configuration with error handling.

    Args:
        config_name: Name of the inference configuration file

    Returns:
        Inference configuration object

    Raises:
        ConfigError: If the configuration cannot be loaded or is invalid
    """
    config_path = get_config_path(config_name, "inference")
    config_dict = load_yaml_config(config_path)
    config_class = _select_inference_config_class(config_dict)
    return _load_typed_config_document(config_path, config_dict, config_class)


def get_protein_extensions_config(config_name: str = "protein") -> ProteinExtensionsConfig:
    """Get a typed protein extension bundle from the shipped extension defaults.

    Args:
        config_name: Name of the protein extension bundle under ``defaults/extensions``.

    Returns:
        Typed protein extension bundle.

    Raises:
        ConfigError: If the configuration cannot be loaded or is invalid.
    """
    config_path = get_config_path(config_name, "extensions")
    config_dict = load_yaml_config(config_path)
    return _load_typed_config_document(config_path, config_dict, ProteinExtensionsConfig)


def load_experiment_config(experiment_name: str) -> ExperimentTemplateConfig:
    """Load a retained experiment template as a typed reference config.

    The shipped experiment YAMLs under ``src/artifex/configs/experiments`` are
    reference templates. They point at other config files and carry optional
    override mappings; they are not direct ``ExperimentConfig`` payloads.

    Args:
        experiment_name: Name of the experiment template

    Returns:
        Typed experiment template config
    """
    experiment_path = get_config_path(experiment_name, "experiments")
    experiment_dict = load_yaml_config(experiment_path)
    return _load_typed_config_document(
        experiment_path,
        experiment_dict,
        ExperimentTemplateConfig,
    )


def _select_inference_config_class(config_dict: dict[str, Any]) -> type[InferenceConfig]:
    """Choose the narrowest supported inference config class for a raw payload."""
    for keys, config_class in _INFERENCE_CONFIG_KEYS:
        if keys & config_dict.keys():
            return config_class
    return InferenceConfig


def load_config_document(config_ref: str | Path) -> ConfigDocument:
    """Load a config file, or a shipped config by name, as the class it holds.

    The content tells the class: ``model_type`` names a model config, and any other document is
    known by the keys only its class has. A ``ConfigError`` says that nothing has that path or
    name, or what is wrong with the content.

    Args:
        config_ref: Path of a config file, or the name of a shipped config. A file is used
            before a shipped config of the same name.

    Returns:
        The typed config document.
    """
    path = _find_config(config_ref)
    return safe_load_config(lambda _: _build_config_document(load_yaml_config(path)), path)


def _find_config(config_ref: str | Path) -> Path:
    """Return the path of a config file, or of the shipped config with that name."""
    path = Path(config_ref)
    if path.is_file():
        return path
    for config_type in _SHIPPED_CONFIG_TYPES:
        try:
            return get_config_path(str(config_ref), config_type)
        except ConfigNotFoundError:
            continue
    raise ConfigNotFoundError(str(config_ref))


def _build_config_document(config_dict: dict[str, Any]) -> ConfigDocument:
    """Build the config document that a mapping holds."""
    if "model_type" in config_dict:
        return materialize_model_creation_config(config_dict)
    for keys, config_class in _DOCUMENT_KEYS:
        if keys & config_dict.keys():
            return config_class.from_dict(config_dict)
    raise ValueError("expected a supported typed config document, not an arbitrary YAML mapping")
