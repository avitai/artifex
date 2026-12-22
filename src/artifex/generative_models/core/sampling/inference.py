"""Put a model in inference mode and run a compiled sampling loop over it."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import numpy as np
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
    loop: Callable[..., Any], model: nnx.Module, *args: Any, **options: Any
) -> Any:
    """Compile ``loop`` and run it with the model in inference mode.

    Dropout is off and batch normalisation uses its running statistics. The model keeps its
    own mode, and state that the loop changes is discarded.

    ``loop`` is called as ``loop(model, *args, **options)`` with the model in inference mode.
    A loop whose body changes the model's state, as a layer drawing from a random stream does,
    runs on ``nnx.scan``, ``nnx.fori_loop`` or ``nnx.while_loop``, which carry that state from
    one step to the next. A ``jax.lax`` body can only read the model.

    One compiled program serves every model of the same structure, whatever its weights, and
    every call with the same option structure and argument shapes. ``jax.jit`` finds the
    program by ``loop`` itself, so ``loop`` is a module-level function: a lambda or a nested
    function is a new one on each call, and would be compiled each time.

    The options are split leaf by leaf. Arrays are traced: an option that holds arrays, such
    as a module with parameters, a registered dataclass or a ``jax.tree_util.Partial``, reads
    its current values on every call and compiles nothing new for new values of the same shape
    and dtype (a weakly typed array, such as ``jnp.asarray(1.0)``, is a different type).
    Every other leaf
    (a Python number, a string, a plain function) and the structure of the options are part of
    the compiled program, so a Python ``int`` can set a shape, and a new value compiles a new
    program. Pass a value that changes from call to call as an array. A ``Partial`` traces only
    its bound arguments: its function is part of the program, so it is a module-level function
    for the same reason as ``loop``. A module passed as an option runs in inference mode, as
    the model does.

    Args:
        loop: The loop, a module-level function.
        model: The model.
        *args: Arrays, or trees of them, that the compiled program receives.
        **options: Keyword arguments of ``loop``; their arrays are traced and every other leaf
            is compiled in.

    Returns:
        The result of ``loop``.
    """
    graphdef, state = nnx.split(inference_view(model))
    return _run(loop, graphdef, state, args, _split_options(options))


@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class _CompiledIn:
    """An option leaf that is part of the compiled program: a pytree node with no leaves.

    ``jax.jit`` keys its cache on the tree structure of its arguments, which holds this node,
    so a leaf equal to one seen before reuses that program and any other leaf compiles anew.
    """

    value: Any


def _split_options(options: dict[str, Any]) -> dict[str, Any]:
    """Put every module in inference mode and wrap every leaf that is not an array."""
    viewed = jax.tree.map(
        lambda node: inference_view(node) if isinstance(node, nnx.Module) else node,
        options,
        is_leaf=lambda node: isinstance(node, nnx.Module),
    )
    return jax.tree.map(lambda leaf: leaf if _is_array(leaf) else _CompiledIn(leaf), viewed)


def _is_array(leaf: object) -> bool:
    """Whether an option leaf is traced: a JAX or NumPy array."""
    return isinstance(leaf, (jax.Array, np.ndarray))


@partial(jax.jit, static_argnums=0)
def _run(
    loop: Callable[..., Any],
    graphdef: nnx.GraphDef[nnx.Module],
    state: nnx.State,
    args: tuple[Any, ...],
    options: dict[str, Any],
) -> Any:
    """Rebuild the model and the options inside the compiled program and run ``loop``.

    The graph definition has no hash, so it is not a static argument: it is a tree without
    leaves, which ``jax.jit`` compares as part of the argument's structure. The options' leaves
    that are not arrays travel the same way, wrapped in ``_CompiledIn``.
    """
    options = jax.tree.map(
        lambda node: node.value if isinstance(node, _CompiledIn) else node,
        options,
        is_leaf=lambda node: isinstance(node, _CompiledIn),
    )
    return loop(nnx.merge(graphdef, state), *args, **options)
