"""Training callbacks for generative models.

The callback protocol, the base class, the callback list and the early-stopping
callback are substrax's; this package re-exports them next to the checkpoint,
logging, progress and profiling callbacks that are specific to artifex trainers.
The TensorBoard callback needs the ``logging`` extra and is imported from
``artifex.generative_models.training.callbacks.tensorboard``.
"""

from substrax.callbacks import (
    BaseCallback,
    CallbackList,
    EarlyStoppingCallback,
    EarlyStoppingConfig,
    TrainerLike,
    TrainingCallback,
)

from artifex.generative_models.training.callbacks.checkpoint import (
    CheckpointConfig,
    ModelCheckpoint,
)
from artifex.generative_models.training.callbacks.logging import (
    LoggerCallback,
    LoggerCallbackConfig,
    ScalarLogger,
    WandbLoggerCallback,
    WandbLoggerConfig,
)
from artifex.generative_models.training.callbacks.profiling import (
    JAXProfiler,
    MemoryProfileConfig,
    MemoryProfiler,
    ProfilingConfig,
)
from artifex.generative_models.training.callbacks.progress import (
    ProgressBarCallback,
    ProgressBarConfig,
)
from artifex.generative_models.training.callbacks.trainer import SteppedTrainer


__all__ = [
    # Base classes
    "TrainerLike",
    "SteppedTrainer",
    "TrainingCallback",
    "BaseCallback",
    "CallbackList",
    # Early stopping
    "EarlyStoppingCallback",
    "EarlyStoppingConfig",
    # Checkpointing
    "ModelCheckpoint",
    "CheckpointConfig",
    # Logging
    "LoggerCallback",
    "LoggerCallbackConfig",
    "WandbLoggerCallback",
    "WandbLoggerConfig",
    "ScalarLogger",
    # Progress
    "ProgressBarCallback",
    "ProgressBarConfig",
    # Profiling
    "ProfilingConfig",
    "JAXProfiler",
    "MemoryProfileConfig",
    "MemoryProfiler",
]
