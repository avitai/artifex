"""Discrete probability distributions backed by Distrax."""

import distrax
import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike
from substrax.rng import SAMPLE_STREAM

from .base import Distribution


def _probs_to_bernoulli_logits(probs: ArrayLike) -> jax.Array:
    """Convert Bernoulli probabilities in ``(0, 1)`` to unconstrained logits."""
    probs_arr = jnp.asarray(probs)
    try:
        has_boundary = bool(jnp.any((probs_arr <= 0.0) | (probs_arr >= 1.0)))
    except jax.errors.TracerBoolConversionError:
        has_boundary = False
    if has_boundary:
        raise ValueError(
            "Bernoulli probs must lie strictly in (0, 1); use logits for boundary values."
        )
    return jnp.log(probs_arr) - jnp.log1p(-probs_arr)


def _probs_to_categorical_logits(probs: ArrayLike) -> jax.Array:
    """Convert non-negative Categorical probabilities with positive sum to logits."""
    probs_arr = jnp.asarray(probs)
    try:
        is_invalid = bool(jnp.any(probs_arr < 0.0) or jnp.any(jnp.sum(probs_arr, axis=-1) <= 0.0))
    except jax.errors.TracerBoolConversionError:
        is_invalid = False
    if is_invalid:
        raise ValueError("Categorical probs must be non-negative with positive sum.")
    return jnp.log(probs_arr)


class Bernoulli(Distribution):
    """Bernoulli distribution.

    This class wraps distrax's Bernoulli distribution and
    integrates it with Flax's nnx framework.
    """

    def __init__(
        self,
        probs: jax.Array | None = None,
        logits: jax.Array | None = None,
        *,
        rng_collection: str = SAMPLE_STREAM,
    ):
        """Initialize a Bernoulli distribution.

        Args:
            probs: Probability of success.
                If None, will be initialized as a parameter.
            logits: Logits of success probability.
                If None, will be initialized as a parameter.
            rng_collection: The ``nnx.Rngs`` stream ``sample`` draws its key from.
        """
        super().__init__(rng_collection=rng_collection)

        if probs is not None and logits is not None:
            raise ValueError("Cannot specify both probs and logits.")

        # Initialize unconstrained logits parameter so gradient steps stay on the simplex
        if probs is None and logits is None:
            # Initialize with logits = 0 (probs = 0.5)
            self.logits = nnx.Param(jnp.zeros(()))
        elif probs is not None:
            self.logits = nnx.Param(_probs_to_bernoulli_logits(probs))
        else:
            self.logits = nnx.Param(logits)

    @property
    def probs(self) -> jax.Array:
        """Success probability derived from unconstrained ``logits`` via ``sigmoid``."""
        return jax.nn.sigmoid(self._materialize_array(self.logits))

    def _distribution(self) -> distrax.Bernoulli:
        """Construct the current Distrax Bernoulli from NNX parameters."""
        return distrax.Bernoulli(logits=self._materialize_array(self.logits))

    def kl_divergence(self, other: "Bernoulli") -> jax.Array:
        """Compute KL divergence between this Bernoulli and another.

        Args:
            other: Another Bernoulli distribution

        Returns:
            KL divergence
        """
        return super().kl_divergence(other)


class Categorical(Distribution):
    """Categorical distribution.

    This class wraps distrax's Categorical distribution and
    integrates it with Flax's nnx framework.
    """

    def __init__(
        self,
        probs: jax.Array | None = None,
        logits: jax.Array | None = None,
        num_classes: int | None = None,
        *,
        rng_collection: str = SAMPLE_STREAM,
    ):
        """Initialize a Categorical distribution.

        Args:
            probs: Probability of each category.
                If None, will be initialized as a parameter.
            logits: Logits of category probabilities.
                If None, will be initialized as a parameter.
            num_classes: Number of categories.
                Only used when both probs and logits are None.
            rng_collection: The ``nnx.Rngs`` stream ``sample`` draws its key from.
        """
        super().__init__(rng_collection=rng_collection)
        self.num_classes = num_classes

        if probs is not None and logits is not None:
            raise ValueError("Cannot specify both probs and logits.")

        if probs is None and logits is None and num_classes is None:
            raise ValueError("Must specify either probs, logits, or num_classes.")

        if num_classes is not None and (probs is not None or logits is not None):
            if probs is not None and probs.shape[-1] != num_classes:
                raise ValueError("probs.shape[-1] must match num_classes.")
            if logits is not None and logits.shape[-1] != num_classes:
                raise ValueError("logits.shape[-1] must match num_classes.")

        # Initialize unconstrained logits parameter (no clamping so zero-prob classes keep p = 0)
        if probs is None and logits is None:
            # Initialize with uniform logits (equal probabilities)
            self.logits = nnx.Param(jnp.zeros((self.num_classes,)))
        elif probs is not None:
            self.logits = nnx.Param(_probs_to_categorical_logits(probs))
        else:
            self.logits = nnx.Param(logits)

    @property
    def probs(self) -> jax.Array:
        """Category probabilities derived from unconstrained ``logits`` via ``softmax``."""
        return jax.nn.softmax(self._materialize_array(self.logits), axis=-1)

    def _distribution(self) -> distrax.Categorical:
        """Construct the current Distrax Categorical from NNX parameters."""
        return distrax.Categorical(logits=self._materialize_array(self.logits))

    def kl_divergence(self, other: "Categorical") -> jax.Array:
        """Compute KL divergence between this Categorical and another.

        Args:
            other: Another Categorical distribution

        Returns:
            KL divergence
        """
        return super().kl_divergence(other)

    def mode(self) -> jax.Array:
        """Compute the mode of the distribution.

        Returns:
            Mode of the distribution
        """
        return jnp.argmax(self._materialize_array(self.logits), axis=-1)


class OneHotCategorical(Distribution):
    """OneHot Categorical distribution.

    This class wraps a Categorical distribution and
    returns samples as one-hot vectors.
    It integrates with Flax's nnx framework.
    """

    def __init__(
        self,
        probs: jax.Array | None = None,
        logits: jax.Array | None = None,
        num_classes: int | None = None,
        *,
        rng_collection: str = SAMPLE_STREAM,
    ):
        """Initialize a OneHotCategorical distribution.

        Args:
            probs: Probability of each category.
                If None, will be initialized as a parameter.
            logits: Logits of category probabilities.
                If None, will be initialized as a parameter.
            num_classes: Number of categories.
                Only used when both probs and logits are None.
            rng_collection: The ``nnx.Rngs`` stream ``sample`` draws its key from.
        """
        super().__init__(rng_collection=rng_collection)
        self.num_classes = num_classes

        # Create underlying categorical distribution
        self.categorical = Categorical(
            probs=probs, logits=logits, num_classes=num_classes, rng_collection=rng_collection
        )

        # Get the number of classes from the categorical distribution
        if hasattr(self.categorical, "num_classes") and self.categorical.num_classes is not None:
            self.num_classes = self.categorical.num_classes
        elif probs is not None:
            self.num_classes = probs.shape[-1]
        elif logits is not None:
            self.num_classes = logits.shape[-1]

        # Ensure num_classes is not None
        if self.num_classes is None:
            raise ValueError("Failed to determine number of classes")

        # Note: We don't set self._dist here because OneHotCategorical delegates
        # all operations to self.categorical, which has its own _dist already wrapped

    def sample(self, sample_shape: tuple = (), *, rngs: nnx.Rngs) -> jax.Array:
        """Sample from the OneHotCategorical distribution.

        Args:
            sample_shape: Shape of the samples.
            rngs: Holds the ``rng_collection`` stream, or a ``default`` one.

        Returns:
            One-hot encoded samples from the distribution.

        Raises:
            ValueError: If the distribution is not initialized.
        """
        # Get categorical indices
        indices = self.categorical.sample(sample_shape=sample_shape, rngs=rngs)

        # Create a one-hot representation
        if self.num_classes is None:
            raise ValueError("num_classes must be known for one-hot sampling")
        return jax.nn.one_hot(indices, self.num_classes)

    def log_prob(self, x: jax.Array) -> jax.Array:
        """Compute log probability of x.

        Args:
            x: Input tensor as one-hot vectors

        Returns:
            Log probability of x
        """
        # Convert one-hot to indices
        num_classes = self.num_classes if self.num_classes is not None else x.shape[-1]
        if x.ndim > 1 and x.shape[-1] == num_classes:
            indices = jnp.argmax(x, axis=-1)
            return self.categorical.log_prob(indices)
        return self.categorical.log_prob(x)

    def entropy(self) -> jax.Array:
        """Compute the entropy of the distribution.

        Returns:
            Entropy of the distribution
        """
        return self.categorical.entropy()

    def kl_divergence(self, other: Distribution) -> jax.Array:
        """Compute KL divergence between this OneHotCategorical and another.

        Args:
            other: Another distribution

        Returns:
            KL divergence
        """
        if isinstance(other, OneHotCategorical):
            return self.categorical.kl_divergence(other.categorical)
        return super().kl_divergence(other)

    def mode(self) -> jax.Array:
        """Compute the mode of the distribution as a one-hot vector.

        Returns:
            Mode of the distribution as a one-hot vector
        """
        # Get the categorical mode (index of highest probability)
        mode_index = jnp.argmax(
            self.categorical._materialize_array(self.categorical.logits), axis=-1
        )

        if self.num_classes is None:
            raise ValueError("num_classes must be known for one-hot modes")
        return jax.nn.one_hot(mode_index, self.num_classes)
