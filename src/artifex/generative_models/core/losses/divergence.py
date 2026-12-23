"""Divergence losses module.

This module provides loss functions based on divergence measures between
probability distributions, commonly used in generative models like VAEs and GANs.
"""

import jax
import jax.numpy as jnp
from calibrax.metrics import reduce_values
from calibrax.metrics.functional.divergence import (
    energy_distance as _calibrax_energy_distance,
    js_divergence as _calibrax_js_divergence,
    kl_divergence as _calibrax_kl_divergence,
    mmd as _calibrax_mmd,
    reverse_kl_divergence as _calibrax_reverse_kl_divergence,
    wasserstein_1d as _calibrax_wasserstein_1d,
)
from calibrax.metrics.kernels import GaussianKernel, Kernel, PolynomialKernel
from distrax import Distribution as DistraxDistribution


def kl_divergence(
    predictions: jax.Array | DistraxDistribution,
    targets: jax.Array | DistraxDistribution,
    log_predictions: jax.Array | None = None,
    log_targets: jax.Array | None = None,
    eps: float | None = None,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Kullback-Leibler divergence between two distributions.

    KL(P||Q) = sum(P(x) * log(P(x) / Q(x)))

    Array inputs delegate to :func:`calibrax.metrics.functional.divergence.kl_divergence`,
    using ``jax.scipy.special.rel_entr`` for exact boundary semantics (``0 * log(0 / q) = 0``
    and ``p * log(p / 0) = +inf``) when ``eps`` is ``None``. Passing a positive ``eps`` clips
    and renormalizes probabilities along the distribution axis.

    Args:
        predictions: Predicted distribution P(x) or samples
        targets: Target distribution Q(x) or samples
        log_predictions: Optional pre-computed log P(x)
        log_targets: Optional pre-computed log Q(x)
        eps: Optional positive probability clipping floor (renormalized after clipping)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each element
        axis: Axis or axes over which to reduce

    Returns:
        KL divergence after specified reduction

    Example:
        >>> import distrax
        >>> p = distrax.Normal(loc=0.0, scale=1.0)
        >>> q = distrax.Normal(loc=1.0, scale=2.0)
        >>> kl_divergence(p, q)
    """
    # Handle distrax Distribution objects
    if isinstance(predictions, DistraxDistribution) and isinstance(targets, DistraxDistribution):
        kl = jnp.asarray(predictions.kl_divergence(targets))
        return reduce_values(kl, weights=weights, reduction=reduction, axis=axis)

    return _calibrax_kl_divergence(
        jnp.asarray(predictions),
        jnp.asarray(targets),
        log_p=log_predictions,
        log_q=log_targets,
        eps=eps,
        axis=axis,
        reduction=reduction,
        weights=weights,
    )


def reverse_kl_divergence(
    predictions: jax.Array | DistraxDistribution,
    targets: jax.Array | DistraxDistribution,
    log_predictions: jax.Array | None = None,
    log_targets: jax.Array | None = None,
    eps: float | None = None,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Reverse Kullback-Leibler divergence between two distributions.

    KL(Q||P) = sum(Q(x) * log(Q(x) / P(x)))

    Array inputs delegate to :func:`calibrax.metrics.functional.divergence.reverse_kl_divergence`.

    Args:
        predictions: Predicted distribution P(x) or samples
        targets: Target distribution Q(x) or samples
        log_predictions: Optional pre-computed log P(x)
        log_targets: Optional pre-computed log Q(x)
        eps: Optional positive probability clipping floor (renormalized after clipping)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each element
        axis: Axis or axes over which to reduce

    Returns:
        Reverse KL divergence after specified reduction

    Example:
        >>> import distrax
        >>> p = distrax.Normal(loc=0.0, scale=1.0)
        >>> q = distrax.Normal(loc=1.0, scale=2.0)
        >>> reverse_kl_divergence(p, q)
    """
    # Handle distrax Distribution objects
    if isinstance(predictions, DistraxDistribution) and isinstance(targets, DistraxDistribution):
        kl = jnp.asarray(targets.kl_divergence(predictions))
        return reduce_values(kl, weights=weights, reduction=reduction, axis=axis)

    return _calibrax_reverse_kl_divergence(
        jnp.asarray(predictions),
        jnp.asarray(targets),
        log_p=log_predictions,
        log_q=log_targets,
        eps=eps,
        axis=axis,
        reduction=reduction,
        weights=weights,
    )


def js_divergence(
    predictions: jax.Array | DistraxDistribution,
    targets: jax.Array | DistraxDistribution,
    eps: float | None = None,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Jensen-Shannon divergence between two distributions.

    JS(P||Q) = 0.5 * (KL(P||M) + KL(Q||M)) where M = 0.5 * (P + Q)

    Array inputs delegate to :func:`calibrax.metrics.functional.divergence.js_divergence`.

    Args:
        predictions: Predicted distribution P(x) or samples
        targets: Target distribution Q(x) or samples
        eps: Optional positive probability clipping floor (renormalized after clipping)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each element
        axis: Axis or axes over which to reduce

    Returns:
        JS divergence after specified reduction

    Raises:
        NotImplementedError: If ``predictions`` and ``targets`` are ``distrax`` distributions.

    Example:
        >>> p = jnp.array([0.2, 0.5, 0.3])
        >>> q = jnp.array([0.1, 0.7, 0.2])
        >>> js_divergence(p, q)
    """
    # Handle distrax Distribution objects
    if isinstance(predictions, DistraxDistribution) and isinstance(targets, DistraxDistribution):
        raise NotImplementedError("JS divergence not implemented for Distribution objects")

    return _calibrax_js_divergence(
        jnp.asarray(predictions),
        jnp.asarray(targets),
        eps=eps,
        axis=axis,
        reduction=reduction,
        weights=weights,
    )


def wasserstein_distance(
    predictions: jax.Array | DistraxDistribution,
    targets: jax.Array | DistraxDistribution,
    p: int | float = 1,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Wasserstein distance between empirical distributions (1D only).

    Delegates to :func:`calibrax.metrics.functional.divergence.wasserstein_1d`, which computes
    the exact 1D quantile integral with radix-2 rescaling for scale stability and finite
    gradients at zero distance.

    Args:
        predictions: Predicted distribution samples
        targets: Target distribution samples
        p: Order of the Wasserstein distance (>= 1)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each element
        axis: Single axis along which to compute distance (default: last axis)

    Returns:
        Wasserstein distance after specified reduction

    Raises:
        NotImplementedError: If either input is a ``distrax`` distribution.
        ValueError: If ``axis`` is a tuple containing more than one axis.

    Example:
        >>> p = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        >>> q = jnp.array([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]])
        >>> wasserstein_distance(p, q, p=1, axis=1)
    """
    # Handle distrax Distribution objects
    if isinstance(predictions, DistraxDistribution) or isinstance(targets, DistraxDistribution):
        raise NotImplementedError("Wasserstein distance not implemented for Distribution objects")

    sort_axis: int | None
    if isinstance(axis, tuple):
        if len(axis) != 1:
            msg = f"wasserstein_distance requires a single sample axis, got {axis!r}"
            raise ValueError(msg)
        sort_axis = axis[0]
    else:
        sort_axis = axis

    return _calibrax_wasserstein_1d(
        jnp.asarray(predictions),
        jnp.asarray(targets),
        order=float(p),
        axis=sort_axis,
        reduction=reduction,
        weights=weights,
    )


def maximum_mean_discrepancy(
    predictions: jax.Array,
    targets: jax.Array,
    kernel_type: str = "rbf",
    kernel_bandwidth: float = 1.0,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Maximum Mean Discrepancy (MMD) between two distributions.

    MMD measures the distance between distributions using kernel methods.
    All supported kernels delegate to Calibrax's biased V-statistic MMD
    estimator via ``calibrax.metrics.kernels`` (``GaussianKernel`` for
    ``"rbf"`` and ``PolynomialKernel`` for ``"linear"`` and ``"polynomial"``).

    Args:
        predictions: Predicted samples [batch, num_samples, features]
        targets: Target samples [batch, num_samples, features]
        kernel_type: Type of kernel ('rbf', 'linear', 'polynomial')
        kernel_bandwidth: Bandwidth parameter for RBF kernel
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for batch elements

    Returns:
        MMD distance after specified reduction

    Raises:
        ValueError: If ``kernel_type`` is not one of ``'rbf'``, ``'linear'``,
            or ``'polynomial'``.

    Example:
        >>> pred = jax.random.normal(jax.random.key(0), (2, 100, 5))
        >>> target = jax.random.normal(jax.random.key(1), (2, 100, 5))
        >>> maximum_mean_discrepancy(pred, target)
    """
    kernel: Kernel
    if kernel_type == "rbf":
        kernel = GaussianKernel(bandwidth=kernel_bandwidth)
    elif kernel_type == "linear":
        kernel = PolynomialKernel(degree=1, gamma=1.0, coef=0.0)
    elif kernel_type == "polynomial":
        kernel = PolynomialKernel(degree=2, gamma=1.0, coef=1.0)
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")

    mmd_batch = jax.vmap(lambda p, t: _calibrax_mmd(p, t, kernel=kernel))(predictions, targets)
    return reduce_values(mmd_batch, weights=weights, reduction=reduction)


def energy_distance(  # noqa: PLR0913
    predictions: jax.Array,
    targets: jax.Array,
    beta: float = 1.0,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    chunk_size: int | None = None,
) -> jax.Array:
    """Energy distance between two distributions.

    Delegates to :func:`calibrax.metrics.functional.divergence.energy_distance` for vectorized
    pairwise distance evaluation with radix-2 rescaling and finite gradients at zero distance.

    Args:
        predictions: Predicted samples [batch, num_samples, features]
        targets: Target samples [batch, num_samples, features]
        beta: Power parameter (0 < beta <= 2)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for batch elements
        chunk_size: Optional row chunk size forwarded to calibrax for bounded-memory pairwise
            evaluation.

    Returns:
        Energy distance after specified reduction

    Example:
        >>> pred = jax.random.normal(jax.random.key(0), (2, 100, 5))
        >>> target = jax.random.normal(jax.random.key(1), (2, 100, 5))
        >>> energy_distance(pred, target)
    """
    return _calibrax_energy_distance(
        predictions,
        targets,
        beta=beta,
        reduction=reduction,
        weights=weights,
        chunk_size=chunk_size,
    )


def gaussian_kl_divergence(
    mean: jax.Array,
    logvar: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """KL divergence from N(mean, exp(logvar)) to N(0, 1).

    Closed-form KL for VAEs:
    KL = -0.5 * sum(1 + logvar - mean^2 - exp(logvar))

    This is the standard KL divergence used in VAE training, measuring how
    much the learned posterior q(z|x) = N(mean, exp(logvar)) diverges from
    the prior p(z) = N(0, 1).

    Args:
        mean: Latent mean, shape (batch, latent_dim)
        logvar: Latent log-variance, shape (batch, latent_dim)
        reduction: Reduction method ('none', 'mean', 'sum', 'batch_sum')
            - 'none': Returns per-sample KL, shape (batch,)
            - 'mean': Mean over all samples
            - 'sum': Sum over all samples
            - 'batch_sum': Sum over features, mean over batch (standard VAE)
        weights: Optional sample weights
        axis: Axes to reduce over (default: all except batch)

    Returns:
        KL divergence loss

    Example:
        >>> mean = jnp.zeros((8, 20))  # batch_size=8, latent_dim=20
        >>> logvar = jnp.zeros((8, 20))  # var = 1 (matches prior)
        >>> kl = gaussian_kl_divergence(mean, logvar)
        >>> assert kl == 0.0  # No divergence when posterior equals prior
    """
    # KL per dimension: -0.5 * (1 + logvar - mean^2 - exp(logvar))
    kl_per_dim = -0.5 * (1 + logvar - mean**2 - jnp.exp(logvar))

    # Sum over latent dimensions (all except batch)
    if axis is None:
        axis = tuple(range(1, kl_per_dim.ndim))
    kl = jnp.sum(kl_per_dim, axis=axis)

    return reduce_values(kl, weights=weights, reduction=reduction)
