"""Diffusion model builder with dataclass configs.

This builder accepts dataclass-based diffusion configs (DDPMConfig, DiffusionConfig, etc.)
and creates the appropriate diffusion model instances.

The builder follows Principle #4: Methods Take Configs, NOT Individual Parameters.
Model class is determined by config type, not a model_class string field.
"""

from typing import Any

from flax import nnx

from artifex.generative_models.core.configuration.diffusion_config import (
    DDIMConfig,
    DDPMConfig,
    DiffusionConfig,
    DiTConfig,
    LatentDiffusionConfig,
    ScoreDiffusionConfig,
    StableDiffusionConfig,
)
from artifex.generative_models.models.diffusion.base import DiffusionModel
from artifex.generative_models.models.diffusion.ddim import DDIMModel
from artifex.generative_models.models.diffusion.ddpm import DDPMModel
from artifex.generative_models.models.diffusion.dit import DiTModel
from artifex.generative_models.models.diffusion.latent import LDMModel
from artifex.generative_models.models.diffusion.score import ScoreDiffusionModel
from artifex.generative_models.models.diffusion.stable_diffusion import StableDiffusionModel


# Type alias for all supported diffusion configs
DiffusionConfigTypes = (
    DiffusionConfig
    | DDPMConfig
    | DDIMConfig
    | LatentDiffusionConfig
    | StableDiffusionConfig
    | ScoreDiffusionConfig
    | DiTConfig
)


class DiffusionBuilder:
    """Builder for diffusion models using dataclass configs.

    This builder accepts dataclass-based diffusion configs and creates
    the appropriate model instances. The model class is determined by
    the most specific config type:

    - StableDiffusionConfig -> StableDiffusionModel
    - LatentDiffusionConfig -> LDMModel
    - DDIMConfig -> DDIMModel
    - DiTConfig -> DiTModel
    - DDPMConfig -> DDPMModel
    - ScoreDiffusionConfig -> ScoreDiffusionModel
    - DiffusionConfig -> DiffusionModel

    All configs must have a polymorphic BackboneConfig (with backbone_type field)
    where applicable.
    """

    def build(
        self,
        config: DiffusionConfigTypes,
        *,
        rngs: nnx.Rngs,
        **kwargs: Any,
    ) -> Any:
        """Build a diffusion model from config.

        Args:
            config: Dataclass diffusion config (DDPMConfig, DiffusionConfig, etc.)
            rngs: Random number generators
            **kwargs: Additional keyword arguments passed to model constructor

        Returns:
            Instantiated diffusion model

        Raises:
            TypeError: If config is not a supported diffusion config type
        """
        # Validate config type
        if config is None:
            raise TypeError("config cannot be None")

        if isinstance(config, dict):
            raise TypeError(
                "config must be a dataclass config (DDPMConfig, DiffusionConfig, etc.), "
                "not a dict. Use DDPMConfig(...) or similar to create the config."
            )

        # Reject unsupported catch-all config objects
        if hasattr(config, "model_class"):
            raise TypeError(
                "config must be a dataclass config (DDPMConfig, DiffusionConfig, etc.), "
                "not an unsupported catch-all config object with a model_class field."
            )

        # Get model class based on config type
        model_class = self._get_model_class(config)

        # Build and return the model
        return model_class(config=config, rngs=rngs, **kwargs)

    # Order matters: check more specific subclasses before their parents
    # (StableDiffusionConfig -> LatentDiffusionConfig -> DDPMConfig -> DiffusionConfig;
    # DDIMConfig -> DDPMConfig -> DiffusionConfig).
    _CONFIG_MODEL_DISPATCH: tuple[tuple[type, type], ...] = (
        (StableDiffusionConfig, StableDiffusionModel),
        (LatentDiffusionConfig, LDMModel),
        (DDIMConfig, DDIMModel),
        (DiTConfig, DiTModel),
        (DDPMConfig, DDPMModel),
        (ScoreDiffusionConfig, ScoreDiffusionModel),
        (DiffusionConfig, DiffusionModel),
    )

    def _get_model_class(self, config: DiffusionConfigTypes) -> type:
        """Get the model class based on config type.

        Args:
            config: Diffusion config instance

        Returns:
            Model class to instantiate

        Raises:
            TypeError: If config type is not supported
        """
        for config_type, model_class in self._CONFIG_MODEL_DISPATCH:
            if isinstance(config, config_type):
                return model_class
        raise TypeError(
            f"Unsupported config type: {type(config).__name__}. "
            "Expected one of: StableDiffusionConfig, LatentDiffusionConfig, "
            "DDIMConfig, DiTConfig, DDPMConfig, ScoreDiffusionConfig, DiffusionConfig"
        )
