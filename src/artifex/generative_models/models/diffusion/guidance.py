"""Classifier guidance as a log-potential.

Classifier guidance (Dhariwal and Nichol 2021, Algorithm 2) adds ``w * grad log p(y | x_t, t)``
to the score. ``ClassifierPotential`` is that ``log p(y | x_t, t)``, one value per sample, for
``PotentialGuidanceExtension``; a diffusion model's ``prediction`` and samplers apply it through
their ``potential_guidance`` argument. Classifier-free guidance is the ``guidance`` argument,
from ``artifex.generative_models.core.sampling.guidance``.
"""

import jax
import jax.numpy as jnp
from flax import nnx


class ClassifierPotential(nnx.Module):
    """``log softmax(classifier(z, t))`` at each sample's label.

    The classifier is noise-aware: it takes the noisy samples and their integer timesteps and
    returns logits of shape ``(batch, classes)``. The labels are an array, so a sampling loop
    compiled for one set of labels serves every other set of the same shape.
    """

    def __init__(self, classifier: nnx.Module, labels: jax.Array) -> None:
        """Initialize the potential.

        Args:
            classifier: Module called as ``classifier(z, t)``, returning logits.
            labels: Integer class of each sample, shape ``(batch,)``.

        Raises:
            ValueError: If ``labels`` is not one-dimensional.
        """
        labels = jnp.asarray(labels)
        if labels.ndim != 1:
            raise ValueError(f"labels must have shape (batch,), got {labels.shape}")
        self.classifier = classifier
        self.labels = nnx.Variable(labels)

    def __call__(self, z: jax.Array, *, t: jax.Array) -> jax.Array:
        """Return each sample's log-probability of its label.

        Args:
            z: Noisy samples with a leading batch axis.
            t: Integer timestep of each sample.

        Returns:
            ``log p(label_i | z_i, t_i)`` for each sample, shape ``(batch,)``.
        """
        log_probabilities = jax.nn.log_softmax(self.classifier(z, t), axis=-1)
        return jnp.take_along_axis(log_probabilities, self.labels[...][:, None], axis=-1)[:, 0]
