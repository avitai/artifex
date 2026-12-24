"""The optimizer factory: from ``OptimizerConfig`` to the optimizer substrax builds.

``OptimizerConfig`` stays artifex's validated, user-facing configuration; the factory maps it
onto :class:`substrax.optim.OptimizerConfig` and returns the transformation
:func:`substrax.optim.create_transformation` builds for the model, with the schedule (or the
configured rate) as the optimizer's learning rate.
"""

from __future__ import annotations

from collections import OrderedDict

import optax
from flax import nnx
from substrax.optim import (
    create_transformation,
    DECOUPLED_DECAY_TYPES,
    MOMENTUM_TYPES,
    OptimizerConfig as OptimizerSpec,
    weight_decay_mask,
)

from artifex.generative_models.core.configuration import OptimizerConfig


_TRANSFORMATION_CACHE_MAXSIZE = 64
_TRANSFORMATION_CACHE: OrderedDict[OptimizerSpec, optax.GradientTransformation] = OrderedDict()


def create_optimizer(
    model: nnx.Module,
    config: OptimizerConfig,
    schedule: optax.Schedule | float | None = None,
) -> optax.GradientTransformation:
    """Create the optax transformation ``config`` describes for ``model``.

    Stateless optax transformations are cached by their resolved ``substrax.optim.OptimizerConfig``
    specification after validating ``model`` so structurally identical trainers receive the same
    ``GradientTransformation`` instance and share one compiled ``nnx.jit`` training step.

    Args:
        model: The model the optimizer will update; substrax reads its parameter tree.
        config: Optimizer configuration specifying type and hyperparameters.
        schedule: Optional learning rate, a float or an ``optax.Schedule``, that replaces
            ``config.learning_rate`` as the optimizer's learning rate.

    Returns:
        Optax gradient transformation (optimizer).

    Raises:
        ValueError: If substrax refuses the specification, for instance a weight decay on an
            optimizer without decoupled decay.
    """
    spec = optimizer_spec(config, schedule)
    if spec.optimizer_type in DECOUPLED_DECAY_TYPES:
        weight_decay_mask(model, spec)
    try:
        cached = _TRANSFORMATION_CACHE.get(spec)
    except TypeError:
        return create_transformation(model, spec)
    if cached is not None:
        _TRANSFORMATION_CACHE.move_to_end(spec)
        return cached
    transformation = create_transformation(model, spec)
    _TRANSFORMATION_CACHE[spec] = transformation
    if len(_TRANSFORMATION_CACHE) > _TRANSFORMATION_CACHE_MAXSIZE:
        _TRANSFORMATION_CACHE.popitem(last=False)
    return transformation


def optimizer_spec(
    config: OptimizerConfig, schedule: optax.Schedule | float | None = None
) -> OptimizerSpec:
    """Map ``config`` onto substrax's optimizer specification.

    ``momentum`` reaches only the optimizers that take it (``sgd``, ``rmsprop``), and a zero
    momentum means none.

    Args:
        config: Optimizer configuration specifying type and hyperparameters.
        schedule: Optional learning rate that replaces ``config.learning_rate``.

    Returns:
        The specification substrax builds.
    """
    momentum = (
        config.momentum
        if config.optimizer_type in MOMENTUM_TYPES and config.momentum > 0.0
        else None
    )
    return OptimizerSpec(
        optimizer_type=config.optimizer_type,  # type: ignore[arg-type]
        learning_rate=config.learning_rate if schedule is None else schedule,
        b1=config.beta1,
        b2=config.beta2,
        eps=config.eps,
        momentum=momentum,
        weight_decay=config.weight_decay,
        gradient_clip_norm=config.gradient_clip_norm,
        gradient_clip_value=config.gradient_clip_value,
    )
