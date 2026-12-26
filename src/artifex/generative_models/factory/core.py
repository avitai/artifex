"""Core factory implementation using dataclass configs.

This factory ONLY accepts dataclass-based configurations.
Model type is determined by config type, not a model_class string field.
"""

import dataclasses
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, TypeVar

from flax import nnx

from artifex.generative_models.core.configuration.autoregressive_config import (
    AutoregressiveConfig,
    PixelCNNConfig,
    TransformerConfig,
    WaveNetConfig,
)
from artifex.generative_models.core.configuration.diffusion_config import (
    DDIMConfig,
    DDPMConfig,
    DiffusionConfig,
    DiTConfig,
    LatentDiffusionConfig,
    ScoreDiffusionConfig,
    StableDiffusionConfig,
)
from artifex.generative_models.core.configuration.energy_config import (
    DeepEBMConfig,
    EBMConfig,
)
from artifex.generative_models.core.configuration.extension_config import ExtensionConfig
from artifex.generative_models.core.configuration.flow_config import (
    FlowConfig,
)
from artifex.generative_models.core.configuration.gan_config import (
    DCGANConfig,
    GANConfig,
    LSGANConfig,
    WGANConfig,
)
from artifex.generative_models.core.configuration.geometric_config import (
    GeometricConfig,
    GraphConfig,
    MeshConfig,
    PointCloudConfig,
    VoxelConfig,
)
from artifex.generative_models.core.configuration.model_creation import ModelCreationConfig
from artifex.generative_models.core.configuration.vae_config import (
    BetaVAEConfig,
    ConditionalVAEConfig,
    VAEConfig,
    VQVAEConfig,
)
from artifex.generative_models.extensions.base import (
    Extension,
    LossExtension,
    model_extensions,
)
from artifex.generative_models.extensions.registry import get_extensions_registry
from artifex.generative_models.factory.builders.autoregressive import AutoregressiveBuilder
from artifex.generative_models.factory.builders.diffusion import DiffusionBuilder
from artifex.generative_models.factory.builders.ebm import EBMBuilder
from artifex.generative_models.factory.builders.flow import FlowBuilder
from artifex.generative_models.factory.builders.gan import GANBuilder
from artifex.generative_models.factory.builders.geometric import GeometricBuilder
from artifex.generative_models.factory.builders.vae import VAEBuilder
from artifex.generative_models.factory.registry import BuilderNotFoundError, ModelTypeRegistry
from artifex.generative_models.modalities.registry import get_modality


T = TypeVar("T")

# Type aliases for all supported dataclass configs
VAEConfigs = VAEConfig | BetaVAEConfig | ConditionalVAEConfig | VQVAEConfig
GANConfigs = GANConfig | DCGANConfig | WGANConfig | LSGANConfig
DiffusionConfigs = (
    DiffusionConfig
    | DDPMConfig
    | DDIMConfig
    | LatentDiffusionConfig
    | StableDiffusionConfig
    | ScoreDiffusionConfig
    | DiTConfig
)
EBMConfigs = EBMConfig | DeepEBMConfig
AutoregressiveConfigs = AutoregressiveConfig | TransformerConfig | PixelCNNConfig | WaveNetConfig
GeometricConfigs = GeometricConfig | PointCloudConfig | MeshConfig | VoxelConfig | GraphConfig


class ModelFactory:
    """Centralized factory for all generative models.

    This factory accepts dataclass-based configurations. Model type is
    determined by config type, not by a model_class string field.

    Example:
        >>> from artifex.generative_models.factory import create_model
        >>> config = DDPMConfig(
        ...     name="my_model", backbone=..., noise_schedule=..., input_shape=(32, 32, 3)
        ... )
        >>> model = create_model(config, rngs=rngs)
    """

    def __init__(self):
        """Initialize the factory."""
        self.registry = ModelTypeRegistry()
        self._register_default_builders()

    def _register_default_builders(self):
        """Register all default builders."""
        self.registry.register("autoregressive", AutoregressiveBuilder())
        self.registry.register("diffusion", DiffusionBuilder())
        self.registry.register("ebm", EBMBuilder())
        self.registry.register("flow", FlowBuilder())
        self.registry.register("gan", GANBuilder())
        self.registry.register("geometric", GeometricBuilder())
        self.registry.register("vae", VAEBuilder())

    def create(
        self,
        config: ModelCreationConfig,
        *,
        modality: str | None = None,
        rngs: nnx.Rngs,
        **kwargs,
    ) -> Any:
        """Create a model from dataclass configuration.

        This is the single entry point for all model creation.

        Args:
            config: Dataclass model configuration (DDPMConfig, VAEConfig, etc.)
            modality: Optional post-build modality adaptation.
                The typed config still selects the base model family.
            rngs: Random number generators
            **kwargs: Additional arguments

        Returns:
            Created model instance

        Raises:
            TypeError: If config is not a supported dataclass config
            ValueError: If builder not found for model type
        """
        # Validate configuration type
        self._validate_config(config)

        # Extract model type from config type
        model_type = self._extract_model_type(config)

        # Get builder for model type
        try:
            builder = self.registry.get_builder(model_type)
        except BuilderNotFoundError as e:
            raise ValueError(str(e)) from e

        # Build the model
        model = builder.build(config, rngs=rngs, **kwargs)

        # Apply modality as a post-build adapter step; the config type still
        # owns the base model family.
        if modality:
            modality_handler = get_modality(modality, rngs=rngs)
            if modality_handler is not None:
                adapter = modality_handler.get_adapter(model_type)
                if adapter is not None:
                    model = adapter.adapt(model, config)

        return model

    def _extract_model_type(self, config: ModelCreationConfig) -> str:
        """Extract model type from config type.

        Args:
            config: Dataclass config instance

        Returns:
            Model type identifier (vae, gan, diffusion, ebm, flow, autoregressive, geometric)
        """
        # VAE configs
        if isinstance(config, (VAEConfig, BetaVAEConfig, ConditionalVAEConfig, VQVAEConfig)):
            return "vae"

        # GAN configs
        if isinstance(config, (GANConfig, DCGANConfig, WGANConfig, LSGANConfig)):
            return "gan"

        # Diffusion configs
        if isinstance(
            config,
            (
                DiffusionConfig,
                DDPMConfig,
                DDIMConfig,
                LatentDiffusionConfig,
                StableDiffusionConfig,
                ScoreDiffusionConfig,
                DiTConfig,
            ),
        ):
            return "diffusion"

        # EBM configs
        if isinstance(config, (EBMConfig, DeepEBMConfig)):
            return "ebm"

        # Flow configs
        if isinstance(config, FlowConfig):
            return "flow"

        # Autoregressive configs
        autoregressive_types = (
            AutoregressiveConfig,
            TransformerConfig,
            PixelCNNConfig,
            WaveNetConfig,
        )
        if isinstance(config, autoregressive_types):
            return "autoregressive"

        # Geometric configs
        geometric_types = (
            GeometricConfig,
            PointCloudConfig,
            MeshConfig,
            VoxelConfig,
            GraphConfig,
        )
        if isinstance(config, geometric_types):
            return "geometric"

        raise TypeError(
            f"Unknown config type: {type(config).__name__}. "
            f"Use a supported dataclass config (DDPMConfig, VAEConfig, PointCloudConfig, etc.)"
        )

    def _validate_config(self, config: ModelCreationConfig) -> None:
        """Validate that config is a supported dataclass config.

        Args:
            config: Config to validate

        Raises:
            TypeError: If config is not a supported type
        """
        # Reject None
        if config is None:
            raise TypeError("config cannot be None")

        # Reject dict configs
        if isinstance(config, dict):
            raise TypeError(
                "Expected dataclass config, got dict. "
                "Use a dataclass config (DDPMConfig, VAEConfig, PointCloudConfig, etc.) instead."
            )

        # Accept dataclass configs only
        if dataclasses.is_dataclass(config):
            return

        # Reject everything else
        raise TypeError(
            f"Expected dataclass config, got {type(config).__name__}. "
            "Use a dataclass config (DDPMConfig, VAEConfig, PointCloudConfig, etc.) instead."
        )


@lru_cache(maxsize=1)
def _get_default_factory() -> ModelFactory:
    """Build the canonical default factory on first use."""
    return ModelFactory()


def create_model(
    config: ModelCreationConfig, *, modality: str | None = None, rngs: nnx.Rngs, **kwargs
) -> Any:
    """Create a model from configuration.

    This is the main public API for model creation.

    Args:
        config: Dataclass model configuration (DDPMConfig, VAEConfig, etc.)
        modality: Modality for adaptation
        rngs: Random number generators
        **kwargs: Additional arguments

    Returns:
        Created model instance

    Raises:
        TypeError: If config is not a supported dataclass config
    """
    return _get_default_factory().create(config, modality=modality, rngs=rngs, **kwargs)


def create_model_with_extensions(
    config: ModelCreationConfig,
    *,
    extensions_config: Mapping[str, ExtensionConfig] | None = None,
    modality: str | None = None,
    rngs: nnx.Rngs,
    **kwargs,
) -> tuple[Any, dict[str, Extension]]:
    """Create a model and its extensions from configuration.

    The loss and model extensions are assigned to ``model.extensions``, so an optimizer
    built afterwards trains their parameters, a checkpoint of the model holds their state,
    and a family objective reads their losses there.

    Args:
        config: Dataclass model configuration (DDPMConfig, VAEConfig, etc.)
        extensions_config: The config of each extension, by its registered name.
            Extension names should match registered extensions in the registry.
        modality: Modality for adaptation
        rngs: Random number generators
        **kwargs: Additional arguments

    Returns:
        Tuple of (model, extensions_dict) where:
        - model: The created model instance
        - extensions_dict: Dictionary mapping extension names to extension instances

    Raises:
        TypeError: If config is not a supported dataclass config
        ValueError: If an extension name is not found in the registry, or the model
            already has an extension of that name

    Example:
        >>> model, extensions = create_model_with_extensions(
        ...     config, extensions_config={"box_constraint": box_config}, rngs=rngs
        ... )
        >>> vae = VAETrainer(VAETrainingConfig())
        >>> trainer = Trainer(model, training_config, loss_fn=vae.create_loss_fn())
    """
    model = _get_default_factory().create(config, modality=modality, rngs=rngs, **kwargs)

    registry = get_extensions_registry()
    extensions = {
        name: registry.create_extension(name, extension_config, rngs=rngs)
        for name, extension_config in (extensions_config or {}).items()
    }
    _assign_to_model(model, extensions)
    return model, extensions


def _assign_to_model(model: Any, extensions: dict[str, Extension]) -> None:
    """Add the extensions that take part in the loss or the forward pass to the model."""
    owned = {name: ext for name, ext in extensions.items() if isinstance(ext, LossExtension)}
    if not owned:
        return
    present = dict(model_extensions(model))
    taken = sorted(owned.keys() & present.keys())
    if taken:
        raise ValueError(f"the model already has extensions named {taken}")
    model.extensions = nnx.Dict({**present, **owned})
