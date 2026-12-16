"""Base class for geometric generative models."""

import dataclasses
from collections.abc import Mapping
from typing import Any

import jax
from flax import nnx

from artifex.generative_models.core.base import GenerativeModel
from artifex.generative_models.core.configuration.geometric_config import (
    GeometricConfig,
)
from artifex.generative_models.extensions.base import (
    ConstraintExtension,
    Extension,
    ModelExtension,
)


class GeometricModel(GenerativeModel):
    """Base class for geometric generative models.

    Geometric models generate 3D structures like point clouds, meshes, or
    voxels.
    """

    def __init__(
        self,
        config: GeometricConfig,
        *,
        extensions: Mapping[str, Extension] | None = None,
        rngs: nnx.Rngs,
    ):
        """Initialize the geometric model.

        Args:
            config: GeometricConfig dataclass with model parameters.
            extensions: Optional dictionary of extension modules.
            rngs: Random number generator keys.

        Raises:
            TypeError: If config is not a dataclass config
        """
        # Validate config is a dataclass
        if not dataclasses.is_dataclass(config):
            raise TypeError(
                f"config must be a dataclass config (GeometricConfig or subclass), "
                f"got {type(config).__name__}"
            )
        self.config = config

        super().__init__(rngs=rngs)
        self.extensions: nnx.Dict[Extension] = nnx.Dict(extensions or {})

    def __call__(
        self,
        x: jax.Array,
    ) -> dict[str, Any]:
        """Forward pass through the model.

        Args:
            x: Input array.

        Returns:
            dictionary of model outputs.
        """
        raise NotImplementedError("Must be implemented by subclass")

    def sample(self, n_samples: int, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Generate samples from the model.

        Args:
            n_samples: Number of samples to generate.
            rngs: Optional random number generator keys.

        Returns:
            Generated samples.
        """
        raise NotImplementedError("Must be implemented by subclass")

    def get_loss_fn(self, auxiliary: dict[str, Any] | None = None) -> Any:
        """Get the loss function for the model.

        Args:
            auxiliary: Optional auxiliary outputs to use in the loss.

        Returns:
            Loss function.
        """
        raise NotImplementedError("Must be implemented by subclass")

    def _sync_after_projection(self, previous: Any, updated: Any) -> Any:
        """Keep derived coordinate views aligned after an extension projects outputs.

        Args:
            previous: Output payload before ``extension.project``.
            updated: Output payload returned by ``extension.project``.

        Returns:
            Synchronized output payload for downstream extensions and callers.
        """
        del previous
        return updated

    def apply_extensions(self, inputs: Any, outputs: Any) -> tuple[Any, dict[str, Any]]:
        """Apply the model extensions to the outputs; a pure loss extension adds nothing here.

        Args:
            inputs: Original inputs to the model.
            outputs: Outputs from the model.

        Returns:
            Tuple of processed outputs and extension outputs dictionary.
        """
        processed_outputs = outputs
        extension_outputs = {}

        for name, extension in self.extensions.items():
            if not isinstance(extension, ModelExtension):
                continue
            ext_result = extension(inputs, processed_outputs)
            extension_outputs[name] = ext_result

            if isinstance(extension, ConstraintExtension):
                previous_outputs = processed_outputs
                project_input = (
                    dict(processed_outputs)
                    if isinstance(processed_outputs, dict)
                    else processed_outputs
                )
                projected = extension.project(project_input)
                if isinstance(previous_outputs, dict) and isinstance(projected, dict):
                    projected = {**previous_outputs, **projected}
                processed_outputs = self._sync_after_projection(previous_outputs, projected)

        return processed_outputs, extension_outputs

    def get_extension_losses(
        self, batch: dict[str, Any], model_outputs: Any, **kwargs
    ) -> dict[str, jax.Array]:
        """Get losses from all registered extensions.

        Args:
            batch: Batch of data.
            model_outputs: Outputs from the model.
            **kwargs: Additional keyword arguments.

        Returns:
            dictionary of extension losses.
        """
        extension_losses = {}

        for name, extension in self.extensions.items():
            if isinstance(extension, ModelExtension):
                extension_losses[name] = extension.loss_fn(batch, model_outputs, **kwargs)

        return extension_losses
