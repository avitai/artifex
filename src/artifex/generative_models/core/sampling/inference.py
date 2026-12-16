"""Call a model in inference mode from inside a compiled sampling loop."""

from collections.abc import Callable
from typing import Any

from flax import nnx


def inference_function(model: nnx.Module) -> Callable[..., Any]:
    """Return a pure function that calls the model in inference mode.

    Dropout is off and batch normalisation uses its running statistics. The model keeps its
    own mode, and state that a call changes is discarded, so ``jax.lax`` loops can call the
    function.

    Args:
        model: The model.

    Returns:
        A function with the arguments and the result of ``model.__call__``.
    """
    view = nnx.view(
        model,
        only=nnx.Module,
        raise_if_not_found=False,
        deterministic=True,
        use_running_average=True,
    )
    graphdef, state = nnx.split(view)

    def call(*args: Any, **kwargs: Any) -> Any:
        return nnx.merge(graphdef, state)(*args, **kwargs)

    return call
