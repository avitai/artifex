"""Discrete probability distributions backed by Distrax."""

import distrax
import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike
from substrax.control_flow import error_if
from substrax.math import as_bool_mask
from substrax.rng import SAMPLE_STREAM

from .base import Distribution


def _validate_finite_logits(logits: ArrayLike, name: str) -> jax.Array:
    """Validate that trainable logits contain only finite values."""
    logits_arr = jnp.asarray(logits)
    return error_if(
        logits_arr,
        jnp.any(~jnp.isfinite(logits_arr)),
        f"{name} logits must be finite; for masked classes keep finite logits and apply "
        "jnp.where(mask, logits, jnp.finfo(logits.dtype).min) at use time.",
    )


def _probs_to_bernoulli_logits(probs: ArrayLike) -> jax.Array:
    """Convert Bernoulli probabilities in ``(0, 1)`` to unconstrained logits."""
    probs_arr = jnp.asarray(probs)
    probs_arr = error_if(
        probs_arr,
        jnp.any(~((probs_arr > 0.0) & (probs_arr < 1.0))),
        "Bernoulli probs must lie strictly in (0, 1); for degenerate outcomes mask at use time.",
    )
    return jnp.log(probs_arr) - jnp.log1p(-probs_arr)


def _probs_to_categorical_logits(probs: ArrayLike) -> jax.Array:
    """Convert strictly positive finite probabilities to unconstrained logits."""
    probs_arr = jnp.asarray(probs)
    probs_arr = error_if(
        probs_arr,
        jnp.any(~(probs_arr > 0.0) | ~jnp.isfinite(probs_arr)),
        "Categorical probs must be strictly positive and finite; for masked classes keep "
        "finite logits and apply jnp.where(mask, logits, jnp.finfo(logits.dtype).min) at use time.",
    )
    return jnp.log(probs_arr)


def _validate_num_classes(
    arr: jax.Array,
    num_classes: int | None,
    param_name: str,
) -> None:
    """Validate trailing category dimension when ``num_classes`` is provided."""
    if num_classes is not None and arr.shape[-1] != num_classes:
        raise ValueError(f"{param_name}.shape[-1] must match num_classes.")


def _resolve_categorical_mask(
    mask: ArrayLike | None,
    logits_shape: tuple[int, ...],
) -> jax.Array | None:
    """Validate and normalize an optional boolean category mask.

    The mask must broadcast to ``logits_shape`` without expanding the batch shape.
    """
    if mask is None:
        return None
    mask_arr = as_bool_mask(mask)
    try:
        broadcast_shape = jnp.broadcast_shapes(logits_shape, mask_arr.shape)
    except ValueError as err:
        raise ValueError(
            f"Categorical mask shape {mask_arr.shape} is not broadcastable to "
            f"logits shape {logits_shape}."
        ) from err
    if broadcast_shape != logits_shape:
        raise ValueError(
            f"Categorical mask shape {mask_arr.shape} must broadcast to logits shape "
            f"{logits_shape} without expanding batch dimensions."
        )
    return mask_arr


def _resolve_categorical_logits(
    probs: jax.Array | None,
    logits: jax.Array | None,
    num_classes: int | None,
) -> jax.Array:
    """Validate and resolve initial unconstrained finite logits for Categorical."""
    if probs is not None and logits is not None:
        raise ValueError("Cannot specify both probs and logits.")
    if probs is not None:
        _validate_num_classes(probs, num_classes, "probs")
        return _probs_to_categorical_logits(probs)
    if logits is not None:
        _validate_num_classes(logits, num_classes, "logits")
        return _validate_finite_logits(logits, "Categorical")
    if num_classes is None:
        raise ValueError("Must specify either probs, logits, or num_classes.")
    return jnp.zeros((num_classes,))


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
        elif logits is not None:
            self.logits = nnx.Param(_validate_finite_logits(logits, "Bernoulli"))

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
        mask: jax.Array | None = None,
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
            mask: Optional non-trainable boolean mask broadcastable to ``logits``.
                False entries are floored to ``jnp.finfo(logits.dtype).min`` at use time
                so trainable ``logits`` stay finite while masked classes receive zero
                probability and zero gradient.
            rng_collection: The ``nnx.Rngs`` stream ``sample`` draws its key from.
        """
        super().__init__(rng_collection=rng_collection)
        self.num_classes = num_classes
        resolved_logits = _resolve_categorical_logits(probs, logits, num_classes)
        self.logits = nnx.Param(resolved_logits)
        self.mask = _resolve_categorical_mask(mask, resolved_logits.shape)

    def _masked_logits(self) -> jax.Array:
        """Return effective logits with optional mask floored to ``finfo.min``."""
        logits = self._materialize_array(self.logits)
        if self.mask is None:
            return logits
        mask = self._materialize_array(self.mask)
        return jnp.where(mask, logits, jnp.finfo(logits.dtype).min)

    @property
    def probs(self) -> jax.Array:
        """Category probabilities derived from effective ``logits`` via ``softmax``."""
        return jax.nn.softmax(self._masked_logits(), axis=-1)

    def _distribution(self) -> distrax.Categorical:
        """Construct the current Distrax Categorical from NNX parameters."""
        return distrax.Categorical(logits=self._masked_logits())

    def log_prob(self, x: jax.Array) -> jax.Array:
        """Compute log probability of ``x``, returning ``-inf`` for masked classes.

        Uses :meth:`_effective_support` so all-false rows (whose ``probs`` are
        uniform) match ``log(probs)`` consistently with ``probs``, ``sample``,
        and ``kl_divergence``.

        Args:
            x: Category indices.

        Returns:
            Log probability of ``x`` (``-inf`` where effective support is ``False``).
        """
        lp = super().log_prob(x)
        if self.mask is None:
            return lp
        logits = self._materialize_array(self.logits)
        num_categories = logits.shape[-1]
        support = self._effective_support(logits.shape)
        x_int = jnp.asarray(x, dtype=jnp.int32)
        in_domain = (x_int >= 0) & (x_int < num_categories)
        safe_x = jnp.clip(x_int, 0, num_categories - 1)
        one_hot = jax.nn.one_hot(safe_x, num_categories, dtype=jnp.bool_)
        is_active = jnp.any(support & one_hot, axis=-1)
        return jnp.where(in_domain & is_active, lp, jnp.asarray(-jnp.inf, dtype=lp.dtype))

    def _effective_support(self, target_shape: tuple[int, ...]) -> jax.Array:
        """Return boolean mask of classes with positive probability mass."""
        if self.mask is None:
            return jnp.ones(target_shape, dtype=jnp.bool_)
        full_mask = jnp.broadcast_to(self._materialize_array(self.mask), target_shape)
        has_any = jnp.any(full_mask, axis=-1, keepdims=True)
        return jnp.where(has_any, full_mask, jnp.ones(target_shape, dtype=jnp.bool_))

    def kl_divergence(self, other: "Categorical") -> jax.Array:
        """Compute KL divergence between this Categorical and another.

        Follows ``torch.distributions.kl._kl_categorical_categorical``: returns
        ``+inf`` wherever ``self`` places positive probability mass on a class
        masked out by ``other``, while keeping gradients finite on the selected
        branch.

        Args:
            other: Another Categorical distribution.

        Returns:
            KL divergence.
        """
        kl = super().kl_divergence(other)
        if self.mask is None and other.mask is None:
            return kl
        p_logits = self._materialize_array(self.logits)
        q_logits = other._materialize_array(other.logits)
        target_shape = jnp.broadcast_shapes(p_logits.shape, q_logits.shape)
        p_support = self._effective_support(target_shape)
        q_support = other._effective_support(target_shape)
        support_mismatch = jnp.any(p_support & ~q_support, axis=-1)
        return jnp.where(support_mismatch, jnp.asarray(jnp.inf, dtype=kl.dtype), kl)

    def mode(self) -> jax.Array:
        """Compute the mode of the distribution.

        Returns:
            Mode of the distribution
        """
        return jnp.argmax(self._masked_logits(), axis=-1)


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
        mask: jax.Array | None = None,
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
            mask: Optional non-trainable boolean category mask forwarded to ``Categorical``.
            rng_collection: The ``nnx.Rngs`` stream ``sample`` draws its key from.
        """
        super().__init__(rng_collection=rng_collection)
        self.num_classes = num_classes

        # Create underlying categorical distribution
        self.categorical = Categorical(
            probs=probs,
            logits=logits,
            num_classes=num_classes,
            mask=mask,
            rng_collection=rng_collection,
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
        mode_index = self.categorical.mode()

        if self.num_classes is None:
            raise ValueError("num_classes must be known for one-hot modes")
        return jax.nn.one_hot(mode_index, self.num_classes)
