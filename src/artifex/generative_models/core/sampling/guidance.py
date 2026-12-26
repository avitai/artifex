"""Classifier-free guidance of a conditional model's prediction.

Classifier-free guidance (Ho and Salimans 2022, arXiv 2207.12598) extrapolates a model's
prediction with its condition, ``c``, away from its prediction without it, ``u``:
``u + s * (c - u)``. Scale 1 is the conditional model and scale 0 the unconditional one. The
combination is affine, so it is the same whether the model predicts noise, the clean signal,
``v`` or a velocity, and it is applied to that raw prediction.

The form follows k-diffusion (``make_cfg_model_fn``), maxdiffusion and diffusers'
``ClassifierFreeGuidance`` guider: one forward pass on the doubled batch, conditional half
first, as GLIDE and DiT order it. ``u + s * (c - u)`` keeps the rounding of ``c - u`` relative
to the difference, where ``(1 - s) u + s c`` loses about ``2 s`` units of ``|u|`` when ``c`` is
close to ``u``. The scale is an array, as in maxdiffusion, so a sampler compiled once serves
every scale, and a ``(batch,)`` scale guides each sample with its own.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from artifex.generative_models.core.broadcasting import expand_dims_to_match


Prediction = Callable[..., Any]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ClassifierFreeGuidance:
    """The unconditional input and the scale of classifier-free guidance.

    A pytree of arrays: passed into a compiled sampler, both fields are traced, so a new scale
    or a new unconditional input compiles nothing.

    Attributes:
        unconditional_conditioning: The model's input without its condition, with the
            structure and shapes of the conditioning, such as a null class or an empty prompt.
        scale: The guidance scale: a scalar, or one value per sample.
    """

    unconditional_conditioning: Any
    scale: ArrayLike

    def double_call(  # noqa: DOC502  # ValueError raised by _check
        self,
        predict: Prediction,
        x: jax.Array,
        t: jax.Array,
        *,
        conditioning: Any,
    ) -> tuple[Any, Any]:
        """Run ``predict`` once on the doubled ``[cond, uncond]`` batch and split outputs.

        Args:
            predict: The model's prediction, called as ``predict(x, t, conditioning=...)``.
            x: The state, with the batch on the leading axis.
            t: The time or noise level: a scalar, or one value per sample.
            conditioning: The condition to guide towards, with the batch on the leading axis.

        Returns:
            Tuple ``(conditional_output, unconditional_output)`` matching ``predict``'s pytree.
        """
        batch = x.shape[0]
        scale = jnp.asarray(self.scale)
        self._check(conditioning, batch, scale)
        times = jnp.broadcast_to(jnp.asarray(t), (batch, *jnp.shape(t)[1:]))
        doubled = predict(
            jnp.concatenate([x, x]),
            jnp.concatenate([times, times]),
            conditioning=jax.tree.map(
                lambda c, u: jnp.concatenate([c, u]),
                conditioning,
                self.unconditional_conditioning,
            ),
        )
        return (
            jax.tree.map(lambda leaf: leaf[:batch], doubled),
            jax.tree.map(lambda leaf: leaf[batch:], doubled),
        )

    def __call__(  # noqa: DOC502  # ValueError raised by _check
        self,
        predict: Prediction,
        x: jax.Array,
        t: jax.Array,
        *,
        conditioning: Any,
    ) -> Any:
        """Guide ``predict(x, t, conditioning=...)`` with one call on the doubled batch.

        Args:
            predict: The model's prediction, called as ``predict(x, t, conditioning=...)``. Each
                output leaf has the batch on its leading axis. It returns the prediction only,
                never a learned variance, which guidance does not combine.
            x: The state, with the batch on the leading axis.
            t: The time or noise level: a scalar, or one value per sample.
            conditioning: The condition to guide towards, with the batch on the leading axis
                of every leaf.

        Returns:
            The guided prediction, with the structure, shapes and dtypes of ``predict``'s output.

        Raises:
            ValueError: If ``conditioning`` is None, if the unconditional input differs from it
                in structure or in a leaf's shape, if a conditioning leaf does not hold one
                entry per sample, or if the scale is neither a scalar nor one value per sample.
        """
        scale = jnp.asarray(self.scale)
        cond, uncond = self.double_call(predict, x, t, conditioning=conditioning)
        return jax.tree.map(lambda c, u: _combine_halves(c, u, scale), cond, uncond)

    def _check(self, conditioning: Any, batch: int, scale: jax.Array) -> None:
        """Refuse inputs that cannot be guided, before the model is called."""
        if conditioning is None:
            raise ValueError("Classifier-free guidance needs the conditioning it guides towards")
        if jax.tree.structure(conditioning) != jax.tree.structure(self.unconditional_conditioning):
            raise ValueError(
                "The unconditional conditioning must have the structure of the conditioning: "
                f"{jax.tree.structure(self.unconditional_conditioning)} against "
                f"{jax.tree.structure(conditioning)}"
            )
        for c, u in zip(
            jax.tree.leaves(conditioning),
            jax.tree.leaves(self.unconditional_conditioning),
            strict=True,
        ):
            if jnp.shape(c) != jnp.shape(u):
                raise ValueError(
                    "Each unconditional conditioning leaf must have the shape of its "
                    f"conditioning leaf: {jnp.shape(u)} against {jnp.shape(c)}"
                )
            if jnp.ndim(c) == 0 or jnp.shape(c)[0] != batch:
                raise ValueError(
                    f"Each conditioning leaf holds one entry per sample of the batch of {batch}, "
                    f"got shape {jnp.shape(c)}"
                )
        if scale.shape not in ((), (batch,)):
            raise ValueError(
                f"The guidance scale is a scalar or holds one value per sample ({batch},), "
                f"got shape {scale.shape}"
            )


def _combine_halves(
    conditional: jax.Array, unconditional: jax.Array, scale: jax.Array
) -> jax.Array:
    """Combine the conditional and unconditional halves of one output leaf."""
    weight = expand_dims_to_match(scale.astype(conditional.dtype), conditional.ndim)
    return unconditional + weight * (conditional - unconditional)
