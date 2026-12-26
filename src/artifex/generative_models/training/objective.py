"""Gradients and evaluation of a training objective that may hold state.

An objective is ``loss_fn(model, batch, rng, step) -> (loss, metrics)``. A plain function
holds no state. An ``nnx.Module`` may hold some: a running average, a random stream, or an
extension with either. Its state has to enter and leave a compiled step as the model's does,
so the functions here take the model and the objective together.

The gradient is taken with respect to the model's parameters only. A loss term with trained
parameters is therefore held by the model, in ``model.extensions``, and the objective reads it
through the model it is called with. The objective holds only state that the model does not:
a network only the objective holds, such as a reference model, stays fixed. A Variable both
held would reach a transform twice: Flax's tree mode refuses that for any two arguments, and its
graph mode when the two get different prefixes, such as vmap axes. ``require_separate_state``
refuses it up front, so the model and the objective go through any transform as two arguments.
"""

from collections.abc import Callable
from typing import Any, Concatenate, ParamSpec

import jax
from flax import nnx

from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.extensions.base import Extension


LossFn = Callable[
    [nnx.Module, dict[str, Any], jax.Array, jax.Array],
    tuple[jax.Array, dict[str, Any]],
]

_P = ParamSpec("_P")


class _ModelAndObjective(nnx.Module):
    """The model and the objective as one argument of the gradient."""

    def __init__(self, model: nnx.Module, objective: nnx.Module | None) -> None:
        self.model = model
        self.objective = objective


# The trained part of the pair: the model's parameters, not those of a network the objective
# holds fixed.
_MODEL_PARAMETERS = nnx.All(nnx.Param, lambda path, _: path[0] == "model")


def objective_module(loss_fn: Callable[..., Any]) -> nnx.Module | None:
    """Return the objective when it is a module, whose state a compiled step must receive.

    Args:
        loss_fn: The objective.

    Returns:
        ``loss_fn`` itself when it is an ``nnx.Module``, else ``None``.
    """
    return loss_fn if isinstance(loss_fn, nnx.Module) else None


def _variables(node: nnx.Module, kind: type[nnx.Variable] = nnx.Variable) -> dict[int, str]:
    """Return the path of each Variable of ``kind`` below ``node``, by its identity."""
    return {
        id(value): ".".join(str(part) for part in path)
        for path, value in nnx.iter_graph(node)
        if isinstance(value, kind)
    }


_READ_THROUGH_THE_MODEL = (
    "Assign the extension to the model before creating the optimizer, for example "
    "`model.extensions = nnx.Dict({...})`, and read it in the objective through the model it "
    "is called with, `model.extensions[name]`."
)


def require_separate_state(model: nnx.Module, loss_fn: Callable[..., Any]) -> None:
    """Refuse an objective that holds the model's state or an extension with parameters.

    Args:
        model: The model that is trained.
        loss_fn: The objective.

    Raises:
        ValueError: If the objective holds a Variable that the model holds, or an extension
            that holds an ``nnx.Param``, which no optimizer of the model would update.
    """
    objective = objective_module(loss_fn)
    if objective is None:
        return
    held_by_model = _variables(model)
    for identity, path in _variables(objective).items():
        if identity in held_by_model:
            raise ValueError(
                f"the objective holds {path!r}, which the model holds as "
                f"{held_by_model[identity]!r}. {_READ_THROUGH_THE_MODEL}"
            )
    for _, module in nnx.iter_modules(objective):
        if not isinstance(module, Extension):
            continue
        for path in _variables(module, nnx.Param).values():
            raise ValueError(
                f"extension {module.config.name!r} holds the parameter {path!r}, which would "
                f"not be trained because the model does not hold it. {_READ_THROUGH_THE_MODEL} "
                "To keep it fixed, hold a value as an nnx.Variable and a network as the two "
                "parts of nnx.split, its state through nnx.as_pure."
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
    require_separate_state(model, loss_fn)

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
    """Evaluate the objective in inference mode without changing the model or the objective.

    The call runs on an inference-mode view of a clone, which shares the array buffers of the
    original, disables dropout, and uses stored running statistics for normalization layers.

    Args:
        model: The model.
        loss_fn: The objective.
        *args: The objective's arguments after the model: batch, random key and step.
        **kwargs: The same by name.

    Returns:
        The loss and the metrics.
    """
    pair = inference_view(nnx.clone(_ModelAndObjective(model, objective_module(loss_fn))))
    objective = loss_fn if pair.objective is None else pair.objective
    return objective(pair.model, *args, **kwargs)


def objective_state(loss_fn: Callable[..., Any]) -> nnx.State:
    """Return the state the objective holds, which no model holds (see ``require_separate_state``).

    Args:
        loss_fn: The objective.

    Returns:
        The state, empty for a plain function or a module that holds none.
    """
    objective = objective_module(loss_fn)
    return nnx.State({}) if objective is None else nnx.state(objective)
