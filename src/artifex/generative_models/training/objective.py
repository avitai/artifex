"""Gradients and evaluation of a training objective that may hold state.

An objective is ``loss_fn(model, batch, rng, step) -> (loss, metrics)``. A plain function
holds no state. An ``nnx.Module`` may hold some: a running average, a random stream, or an
extension with either. Its state has to enter and leave a compiled step as the model's does,
so the functions here take the model and the objective together.

The gradient is taken with respect to the model's parameters only. A loss term with trained
parameters is therefore one object that the model and the objective both hold, and a network
only the objective holds, such as a reference model, stays fixed.
"""

from collections.abc import Callable
from typing import Any, Concatenate, ParamSpec

import jax
from flax import nnx

from artifex.generative_models.extensions.base import Extension


LossFn = Callable[
    [nnx.Module, dict[str, Any], jax.Array, jax.Array],
    tuple[jax.Array, dict[str, Any]],
]

_P = ParamSpec("_P")


class _ModelAndObjective(nnx.Module):
    """The model and the objective as one argument, so a Variable both hold stays one."""

    def __init__(self, model: nnx.Module, objective: nnx.Module | None) -> None:
        self.model = model
        self.objective = objective


# The trained part of the pair. Attributes are visited in name order, so a parameter that the
# model and the objective share has its path under ``model``.
_MODEL_PARAMETERS = nnx.All(nnx.Param, lambda path, _: path[0] == "model")


def objective_module(loss_fn: Callable[..., Any]) -> nnx.Module | None:
    """Return the objective when it is a module, whose state a compiled step must receive.

    Args:
        loss_fn: The objective.

    Returns:
        ``loss_fn`` itself when it is an ``nnx.Module``, else ``None``.
    """
    return loss_fn if isinstance(loss_fn, nnx.Module) else None


def _parameters(node: nnx.Module) -> dict[int, str]:
    """Return the path of each parameter below ``node``, by the identity of its Variable."""
    return {
        id(value): ".".join(str(part) for part in path)
        for path, value in nnx.iter_graph(node)
        if isinstance(value, nnx.Param)
    }


def require_trained_extensions(model: nnx.Module, loss_fn: Callable[..., Any]) -> None:
    """Refuse an extension of the objective whose parameters no optimizer would update.

    Args:
        model: The model that is trained.
        loss_fn: The objective.

    Raises:
        ValueError: If an extension in the objective holds an ``nnx.Param`` that the model
            does not hold.
    """
    objective = objective_module(loss_fn)
    if objective is None:
        return
    trained = _parameters(model)
    for _, module in nnx.iter_modules(objective):
        if not isinstance(module, Extension):
            continue
        for identity, path in _parameters(module).items():
            if identity not in trained:
                raise ValueError(
                    f"extension {module.config.name!r} holds the parameter {path!r}, which "
                    "would not be trained because the model does not hold it. Assign the "
                    "extension to the model before creating the optimizer, for example "
                    "`model.extensions = nnx.Dict({...})`. To keep it fixed, hold a value as "
                    "an nnx.Variable and a network as the two parts of nnx.split, its state "
                    "through nnx.as_pure."
                )


def objective_value_and_grad(
    model: nnx.Module,
    loss_fn: Callable[Concatenate[nnx.Module, _P], tuple[jax.Array, dict[str, Any]]],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> tuple[tuple[jax.Array, dict[str, Any]], nnx.State]:
    """Evaluate the objective and its gradient with respect to the model's parameters.

    The state that the model and the objective change during the call is updated in place.
    Inside ``nnx.jit``, pass the objective's module as an argument of the compiled function
    (see :func:`objective_module`).

    Args:
        model: The model that is trained.
        loss_fn: The objective.
        *args: The objective's arguments after the model: batch, random key and step.
        **kwargs: The same by name.

    Returns:
        ``((loss, metrics), gradients)``, the gradients as the state of the model.
    """
    require_trained_extensions(model, loss_fn)

    pair = _ModelAndObjective(model, objective_module(loss_fn))
    graphdef, trained, rest = nnx.split(pair, _MODEL_PARAMETERS, ...)

    def evaluate(trained: nnx.State) -> tuple[jax.Array, tuple[dict[str, Any], nnx.State]]:
        pair = nnx.merge(graphdef, trained, rest, copy=True)
        objective = loss_fn if pair.objective is None else pair.objective
        loss, metrics = objective(pair.model, *args, **kwargs)
        return loss, (metrics, nnx.state(pair))

    (loss, (metrics, state)), gradients = jax.value_and_grad(evaluate, has_aux=True)(trained)
    nnx.update(pair, state)
    return (loss, metrics), gradients["model"]


def evaluate_objective(
    model: nnx.Module,
    loss_fn: Callable[Concatenate[nnx.Module, _P], tuple[jax.Array, dict[str, Any]]],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> tuple[jax.Array, dict[str, Any]]:
    """Evaluate the objective without changing the model or the objective.

    The call runs on a clone, which shares the array buffers of the original.

    Args:
        model: The model.
        loss_fn: The objective.
        *args: The objective's arguments after the model: batch, random key and step.
        **kwargs: The same by name.

    Returns:
        The loss and the metrics.
    """
    pair = nnx.clone(_ModelAndObjective(model, objective_module(loss_fn)))
    objective = loss_fn if pair.objective is None else pair.objective
    return objective(pair.model, *args, **kwargs)


def objective_state(model: nnx.Module, loss_fn: Callable[..., Any]) -> nnx.State:
    """Return the state that the objective holds and the model does not.

    Args:
        model: The model.
        loss_fn: The objective.

    Returns:
        The state, empty when the objective holds none of its own.
    """
    state = nnx.state(_ModelAndObjective(model, objective_module(loss_fn)))
    return state.get("objective", nnx.State({}))
