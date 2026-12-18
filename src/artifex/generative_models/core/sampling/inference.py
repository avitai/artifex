"""Put a model in inference mode and run a compiled sampling loop over it."""

from collections.abc import Callable, Hashable
from functools import partial
from typing import Any

import jax
from flax import nnx


def inference_view[ModelT: nnx.Module](model: ModelT) -> ModelT:
    """Return a view of ``model`` in inference mode, sharing its arrays.

    Dropout is off and batch normalisation uses its running statistics. ``model`` keeps its own
    mode. A model with no such layer is returned as an equal view.

    Args:
        model: The model.

    Returns:
        The view.
    """
    return nnx.view(
        model,
        only=nnx.Module,
        raise_if_not_found=False,
        deterministic=True,
        use_running_average=True,
    )


def run_in_inference_mode(
    loop: Callable[..., Any], model: nnx.Module, *args: Any, **options: Hashable
) -> Any:
    """Compile ``loop`` and run it with the model in inference mode.

    Dropout is off and batch normalisation uses its running statistics. The model keeps its
    own mode, and state that the loop changes is discarded.

    ``loop`` is called as ``loop(model, *args, **options)`` with the model in inference mode.
    A loop whose body changes the model's state, as a layer drawing from a random stream does,
    runs on ``nnx.scan``, ``nnx.fori_loop`` or ``nnx.while_loop``, which carry that state from
    one step to the next. A ``jax.lax`` body can only read the model.

    One compiled program serves every model of the same structure, whatever its weights, and
    every call with the same options and argument shapes. ``jax.jit`` finds the program by
    ``loop`` itself, so ``loop`` is a module-level function: a lambda or a nested function is
    a new one on each call, and would be compiled each time.

    Args:
        loop: The loop, a module-level function.
        model: The model.
        *args: Arrays, or trees of them, that the compiled program receives.
        **options: Values the program is compiled for.

    Returns:
        The result of ``loop``.
    """
    graphdef, state = nnx.split(inference_view(model))
    return _run(loop, tuple(sorted(options.items())), graphdef, state, args)


@partial(jax.jit, static_argnums=(0, 1))
def _run(
    loop: Callable[..., Any],
    options: tuple[tuple[str, Hashable], ...],
    graphdef: nnx.GraphDef[nnx.Module],
    state: nnx.State,
    args: tuple[Any, ...],
) -> Any:
    """Rebuild the model inside the compiled program and run ``loop`` on it.

    The graph definition has no hash, so it is not a static argument: it is a tree without
    leaves, which ``jax.jit`` compares as part of the argument's structure.
    """
    return loop(nnx.merge(graphdef, state), *args, **dict(options))
