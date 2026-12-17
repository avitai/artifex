"""Adversarial loss functions module.

This module provides loss functions commonly used in Generative Adversarial
Networks (GANs) and other adversarial training approaches.
"""

import jax
import jax.numpy as jnp
import optax
from calibrax.metrics import reduce_values


def vanilla_generator_loss(
    fake_logits: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Non-saturating generator loss of the original GAN.

    ``loss = -log(sigmoid(D(G(z)))) = softplus(-D(G(z)))``, with ``D`` the raw score of the
    discriminator. Taking the score itself keeps the gradient of a sample the discriminator is
    sure to reject, which a probability rounds away.

    Args:
        fake_logits: Discriminator scores of generated samples, before any sigmoid.
        reduction: Reduction method ('none', 'mean', 'sum').
        weights: Optional weights for each sample.

    Returns:
        Generator loss after specified reduction.

    Example:
        >>> fake_logits = jnp.array([-1.0, 0.5, -0.3])
        >>> vanilla_generator_loss(fake_logits)

    References:
        - Goodfellow et al. (2014), section 3: https://arxiv.org/abs/1406.2661
    """
    loss = jax.nn.softplus(-fake_logits)
    return reduce_values(loss, weights=weights, reduction=reduction)


def vanilla_discriminator_loss(
    real_logits: jax.Array,
    fake_logits: jax.Array,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Discriminator loss of the original GAN.

    ``loss = -log(sigmoid(D(x))) - log(1 - sigmoid(D(G(z))))``, with ``D`` the raw score of the
    discriminator.

    Label smoothing lowers the target of the real samples from 1 to ``1 - label_smoothing``, so
    the loss of a real sample is least where the discriminator gives it that probability. The
    target of the generated samples stays 0.

    Args:
        real_logits: Discriminator scores of real samples, before any sigmoid.
        fake_logits: Discriminator scores of generated samples, before any sigmoid.
        label_smoothing: How far the target of the real samples is below 1.
        reduction: Reduction method ('none', 'mean', 'sum').
        weights: Optional weights for each sample.

    Returns:
        Discriminator loss after specified reduction.

    Example:
        >>> real_logits = jnp.array([2.0, 1.5, 1.0])
        >>> fake_logits = jnp.array([-1.0, -0.5, -0.3])
        >>> vanilla_discriminator_loss(real_logits, fake_logits)

    References:
        - Goodfellow et al. (2014): https://arxiv.org/abs/1406.2661
        - One-sided label smoothing, Salimans et al. (2016), section 3.4:
          https://arxiv.org/abs/1606.03498
    """
    real_targets = jnp.full_like(real_logits, 1.0 - label_smoothing)
    real_loss = optax.sigmoid_binary_cross_entropy(real_logits, real_targets)
    fake_loss = jax.nn.softplus(fake_logits)

    loss = real_loss + fake_loss
    return reduce_values(loss, weights=weights, reduction=reduction)


def least_squares_generator_loss(
    fake_scores: jax.Array,
    target_real: float = 1.0,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Generate loss for Least Squares GAN (LSGAN).

    Implements the LSGAN generator loss which uses least squares instead of
    the log loss from vanilla GAN:
    loss = 0.5 * (D(G(z)) - target_real)^2

    Args:
        fake_scores: Discriminator outputs for fake samples
        target_real: Target value for fake samples (usually 1.0)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each sample

    Returns:
        Generator loss after specified reduction

    Example:
        >>> fake_out = jnp.array([0.3, 0.7, 0.1])
        >>> least_squares_generator_loss(fake_out)
    """
    # 0.5 * (D(G(z)) - c)^2 where c is target_real
    loss = 0.5 * jnp.square(fake_scores - target_real)
    return reduce_values(loss, weights=weights, reduction=reduction)


def least_squares_discriminator_loss(
    real_scores: jax.Array,
    fake_scores: jax.Array,
    target_real: float = 1.0,
    target_fake: float = 0.0,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Discriminator loss for Least Squares GAN (LSGAN).

    Implements the LSGAN discriminator loss:
    loss = 0.5 * (D(x) - target_real)^2 + 0.5 * (D(G(z)) - target_fake)^2

    Args:
        real_scores: Discriminator outputs for real samples
        fake_scores: Discriminator outputs for fake samples
        target_real: Target value for real samples (usually 1.0)
        target_fake: Target value for fake samples (usually 0.0)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each sample

    Returns:
        Discriminator loss after specified reduction

    Example:
        >>> real_out = jnp.array([0.9, 0.8, 0.7])
        >>> fake_out = jnp.array([0.3, 0.2, 0.1])
        >>> least_squares_discriminator_loss(real_out, fake_out)
    """
    # 0.5 * (D(x) - target_real)^2
    real_loss = 0.5 * jnp.square(real_scores - target_real)

    # 0.5 * (D(G(z)) - target_fake)^2
    fake_loss = 0.5 * jnp.square(fake_scores - target_fake)

    # Combine losses
    loss = real_loss + fake_loss

    return reduce_values(loss, weights=weights, reduction=reduction)


def wasserstein_generator_loss(
    fake_scores: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Generate loss for Wasserstein GAN (WGAN).

    Implements the WGAN generator loss:
    loss = -D(G(z))

    Args:
        fake_scores: Discriminator/critic outputs for fake samples
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each sample

    Returns:
        Generator loss after specified reduction

    Example:
        >>> fake_out = jnp.array([-0.5, 0.2, -0.3])
        >>> wasserstein_generator_loss(fake_out)
    """
    # -D(G(z))
    loss = -fake_scores
    return reduce_values(loss, weights=weights, reduction=reduction)


def wasserstein_discriminator_loss(
    real_scores: jax.Array,
    fake_scores: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Discriminator/critic loss for Wasserstein GAN (WGAN).

    Implements the WGAN discriminator/critic loss:
    loss = D(G(z)) - D(x)

    Args:
        real_scores: Discriminator/critic outputs for real samples
        fake_scores: Discriminator/critic outputs for fake samples
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each sample

    Returns:
        Discriminator/critic loss after specified reduction

    Example:
        >>> real_out = jnp.array([1.0, 0.8, 0.6])
        >>> fake_out = jnp.array([-0.5, 0.2, -0.3])
        >>> wasserstein_discriminator_loss(real_out, fake_out)
    """
    # D(G(z)) - D(x)
    loss = fake_scores - real_scores
    return reduce_values(loss, weights=weights, reduction=reduction)


def hinge_generator_loss(
    fake_scores: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Generate loss for Hinge GAN.

    Implements the hinge loss for the generator:
    loss = -D(G(z))

    Args:
        fake_scores: Discriminator outputs for fake samples
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each sample

    Returns:
        Generator loss after specified reduction

    Example:
        >>> fake_out = jnp.array([-0.5, 0.2, -0.3])
        >>> hinge_generator_loss(fake_out)
    """
    # -D(G(z))
    loss = -fake_scores
    return reduce_values(loss, weights=weights, reduction=reduction)


def hinge_discriminator_loss(
    real_scores: jax.Array,
    fake_scores: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Discriminator loss for Hinge GAN.

    Implements the hinge loss for the discriminator:
    loss = max(0, 1 - D(x)) + max(0, 1 + D(G(z)))

    Args:
        real_scores: Discriminator outputs for real samples
        fake_scores: Discriminator outputs for fake samples
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each sample

    Returns:
        Discriminator loss after specified reduction

    Example:
        >>> real_out = jnp.array([0.9, 0.8, 0.7])
        >>> fake_out = jnp.array([-0.5, -0.2, -0.3])
        >>> hinge_discriminator_loss(real_out, fake_out)
    """
    # max(0, 1 - D(x))
    real_loss = jnp.maximum(0.0, 1.0 - real_scores)

    # max(0, 1 + D(G(z)))
    fake_loss = jnp.maximum(0.0, 1.0 + fake_scores)

    # Combine losses
    loss = real_loss + fake_loss

    return reduce_values(loss, weights=weights, reduction=reduction)


def generator_loss(
    fake_scores: jax.Array,
    *,
    loss_type: str,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Dispatch to the configured generator adversarial loss."""
    if loss_type == "vanilla":
        return vanilla_generator_loss(fake_scores, reduction=reduction, weights=weights)
    if loss_type == "least_squares":
        return least_squares_generator_loss(fake_scores, reduction=reduction, weights=weights)
    if loss_type == "wasserstein":
        return wasserstein_generator_loss(fake_scores, reduction=reduction, weights=weights)
    if loss_type == "hinge":
        return hinge_generator_loss(fake_scores, reduction=reduction, weights=weights)

    raise ValueError(f"Unsupported loss type: {loss_type}")


def discriminator_loss(
    real_scores: jax.Array,
    fake_scores: jax.Array,
    *,
    loss_type: str,
    reduction: str = "mean",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Dispatch to the configured discriminator adversarial loss."""
    if loss_type == "vanilla":
        return vanilla_discriminator_loss(
            real_scores,
            fake_scores,
            reduction=reduction,
            weights=weights,
        )
    if loss_type == "least_squares":
        return least_squares_discriminator_loss(
            real_scores,
            fake_scores,
            reduction=reduction,
            weights=weights,
        )
    if loss_type == "wasserstein":
        return wasserstein_discriminator_loss(
            real_scores,
            fake_scores,
            reduction=reduction,
            weights=weights,
        )
    if loss_type == "hinge":
        return hinge_discriminator_loss(
            real_scores,
            fake_scores,
            reduction=reduction,
            weights=weights,
        )

    raise ValueError(f"Unsupported loss type: {loss_type}")
