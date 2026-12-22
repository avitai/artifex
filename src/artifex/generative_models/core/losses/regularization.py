"""Regularization losses module.

This module provides regularization terms that can be added to other losses
to improve model stability, generalization, and prevent overfitting.
All functions are JAX-compatible and work with NNX modules.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from calibrax.metrics import reduce_values
from flax import nnx

from artifex.generative_models.core.broadcasting import expand_dims_to_match


def _iter_named_params(
    params: jax.Array | list[jax.Array] | dict[str, jax.Array] | nnx.State,
) -> list[tuple[str, jax.Array]]:
    """Return ``(name, array)`` pairs for an array, list, nested dict, or ``nnx.State``."""
    if isinstance(params, nnx.State):
        return [
            ("/".join(str(k) for k in path), v[...] if isinstance(v, nnx.Variable) else v)
            for path, v in nnx.to_flat_state(params)
        ]
    if isinstance(params, jax.Array):
        return [("", params)]
    if isinstance(params, list):
        return [(str(idx), p) for idx, p in enumerate(params)]
    return _flatten_dict(params)


def _reduce_norm_penalty(
    params: jax.Array | list[jax.Array] | dict[str, jax.Array] | nnx.State,
    element_fn: Callable[[jax.Array], jax.Array],
    *,
    scale: float,
    reduction: str,
    predicate: Callable[[str, jax.Array], bool] | None,
) -> jax.Array:
    """Aggregate an elementwise norm penalty over ``params`` with optional predicate filtering."""
    if isinstance(params, jax.Array):
        total = element_fn(params)
    elif isinstance(params, list):
        total = sum(element_fn(p) for p in params)
    else:
        total = sum(
            element_fn(param) if predicate is None or predicate(name, param) else jnp.array(0.0)
            for name, param in _iter_named_params(params)
        )
    if reduction == "mean":
        param_count = sum(p.size for p in jax.tree.leaves(params))
        return jnp.asarray(scale) * jnp.asarray(total / param_count)
    return jnp.asarray(scale) * jnp.asarray(total)


def l1_regularization(
    params: jax.Array | list[jax.Array] | dict[str, jax.Array] | nnx.State,
    scale: float = 1.0,
    reduction: str = "sum",
    predicate: Callable[[str, jax.Array], bool] | None = None,
) -> jax.Array:
    """L1 regularization for model parameters.

    Applies L1 regularization (Lasso) to the parameters:
    loss = scale * sum(|params|)

    Args:
        params: Model parameters (array, list of arrays, nested dict, or NNX State)
        scale: Regularization strength
        reduction: Reduction method ('none', 'mean', 'sum')
        predicate: Optional function to filter which parameters to regularize
            Should accept (name: str, param: Array) and return a boolean

    Returns:
        L1 regularization loss

    Example:
        >>> # With NNX model
        >>> model = nnx.Linear(10, 5, rngs=nnx.Rngs(0))
        >>> params = nnx.state(model, nnx.Param)
        >>> l1_regularization(params, scale=0.1)

        >>> # With dictionary
        >>> params = {"w1": jnp.array([1.0, -2.0]), "w2": jnp.array([0.5, 1.5])}
        >>> l1_regularization(params, scale=0.1)
    """
    return _reduce_norm_penalty(
        params,
        lambda arr: jnp.sum(jnp.abs(arr)),
        scale=scale,
        reduction=reduction,
        predicate=predicate,
    )


def l2_regularization(
    params: jax.Array | list[jax.Array] | dict[str, jax.Array] | nnx.State,
    scale: float = 1.0,
    reduction: str = "sum",
    predicate: Callable[[str, jax.Array], bool] | None = None,
) -> jax.Array:
    """L2 regularization for model parameters.

    Applies L2 regularization (Ridge) to the parameters:
    loss = scale * sum(params²)

    Args:
        params: Model parameters (array, list of arrays, nested dict, or NNX State)
        scale: Regularization strength
        reduction: Reduction method ('none', 'mean', 'sum')
        predicate: Optional function to filter which parameters to regularize
            Should accept (name: str, param: Array) and return a boolean

    Returns:
        L2 regularization loss

    Example:
        >>> # With NNX model
        >>> model = nnx.Linear(10, 5, rngs=nnx.Rngs(0))
        >>> params = nnx.state(model, nnx.Param)
        >>> l2_regularization(params, scale=0.01)
    """
    return _reduce_norm_penalty(
        params,
        lambda arr: jnp.sum(jnp.square(arr)),
        scale=scale,
        reduction=reduction,
        predicate=predicate,
    )


def _power_iterate(
    weight: jax.Array, u: jax.Array, iterations: int, eps: float
) -> tuple[jax.Array, jax.Array]:
    """Run ``iterations`` rounds of power iteration from ``u``.

    Args:
        weight: Weight matrix whose leading singular vectors are estimated.
        u: Current estimate of the left singular vector, shape ``(rows, 1)``.
        iterations: Number of rounds; at least one, so ``v`` is always defined.
        eps: Small constant for numerical stability.

    Returns:
        The updated ``(u, v)`` estimates.

    Raises:
        ValueError: If ``iterations`` is below one.
    """
    if iterations < 1:
        raise ValueError(f"n_power_iterations must be at least 1, got {iterations}")
    v = jnp.matmul(weight.T, u)
    v = v / (jnp.linalg.norm(v) + eps)
    u = jnp.matmul(weight, v)
    u = u / (jnp.linalg.norm(u) + eps)
    for _ in range(iterations - 1):
        v = jnp.matmul(weight.T, u)
        v = v / (jnp.linalg.norm(v) + eps)
        u = jnp.matmul(weight, v)
        u = u / (jnp.linalg.norm(u) + eps)
    return u, v


def spectral_norm_regularization(
    weight: jax.Array,
    n_power_iterations: int = 1,
    eps: float = 1e-12,
    scale: float = 1.0,
    u_vector: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Spectral norm regularization for weight matrices (functional version).

    Computes an approximation of the spectral norm (largest singular value)
    using power iteration. Returns both the loss and updated u vector.

    Args:
        weight: Weight matrix to regularize
        n_power_iterations: Number of power iterations
        eps: Small constant for numerical stability
        scale: Regularization strength
        u_vector: Previous u vector (if None, initializes randomly)

    Returns:
        Tuple of (spectral_norm_loss, updated_u_vector)

    Example:
        >>> w = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        >>> loss, u_new = spectral_norm_regularization(w, scale=0.01)
    """
    # Initialize u vector if not provided
    if u_vector is None:
        u_shape = (weight.shape[0], 1)
        u = jnp.ones(u_shape) / jnp.sqrt(u_shape[0])
    else:
        u = u_vector

    u, v = _power_iterate(weight, u, n_power_iterations, eps)

    # Compute spectral norm: u^T W v
    spectral_norm = jnp.matmul(jnp.matmul(u.T, weight), v).squeeze()

    return scale * jnp.abs(spectral_norm), u


def orthogonal_regularization(
    weight: jax.Array,
    scale: float = 1.0,
    mode: str = "symmetric",
) -> jax.Array:
    """Orthogonal regularization for weight matrices.

    Penalizes the difference between W^T W and the identity matrix,
    encouraging orthogonal weight matrices.

    Args:
        weight: Weight matrix to regularize
        scale: Regularization strength
        mode: Regularization mode ('symmetric', 'rows', 'cols')
            - 'symmetric': ||W^T W - I||_F^2
            - 'rows': ||W W^T - I||_F^2 (orthogonal rows)
            - 'cols': ||W^T W - I||_F^2 (orthogonal columns)

    Returns:
        Orthogonal regularization loss

    Example:
        >>> w = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        >>> orthogonal_regularization(w, scale=0.01, mode='symmetric')
    """
    if mode == "symmetric" or mode == "cols":
        # Compute W^T W
        gram = jnp.matmul(weight.T, weight)
        identity_size = weight.shape[1]
    elif mode == "rows":
        # Compute W W^T
        gram = jnp.matmul(weight, weight.T)
        identity_size = weight.shape[0]
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from 'symmetric', 'rows', 'cols'")

    # Create identity matrix
    identity = jnp.eye(identity_size)

    # Compute the difference from identity
    diff = gram - identity

    # Compute Frobenius norm squared: ||gram - I||_F^2
    orth_loss = jnp.sum(jnp.square(diff))

    return scale * orth_loss


def total_variation_loss(
    images: jax.Array,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    norm_type: str = "l2",
) -> jax.Array:
    """Total Variation (TV) loss for images.

    Penalizes large differences between adjacent pixels, encouraging
    spatial smoothness in images.

    Args:
        images: Image tensor with shape (B, H, W, C) or (B, H, W)
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for each image
        norm_type: Type of norm to use ('l1', 'l2')

    Returns:
        TV loss after specified reduction

    Example:
        >>> img = jnp.ones((2, 10, 10, 3))
        >>> total_variation_loss(img)
    """
    # Handle different image shapes
    if images.ndim == 3:  # (B, H, W)
        images = images[..., jnp.newaxis]

    # Compute differences along height and width
    height_diff = images[:, 1:, :, :] - images[:, :-1, :, :]
    width_diff = images[:, :, 1:, :] - images[:, :, :-1, :]

    # Compute variations based on norm type
    if norm_type == "l1":
        height_var = jnp.sum(jnp.abs(height_diff), axis=(1, 2, 3))
        width_var = jnp.sum(jnp.abs(width_diff), axis=(1, 2, 3))
    elif norm_type == "l2":
        height_var = jnp.sum(jnp.square(height_diff), axis=(1, 2, 3))
        width_var = jnp.sum(jnp.square(width_diff), axis=(1, 2, 3))
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}. Choose 'l1' or 'l2'")

    # Combine height and width variations
    tv_loss = height_var + width_var

    return reduce_values(tv_loss, weights=weights, reduction=reduction)


def gradient_penalty(
    real_samples: jax.Array,
    fake_samples: jax.Array,
    discriminator_fn: Callable,
    lambda_gp: float = 10.0,
    reduction: str = "mean",
    weights: jax.Array | None = None,
    interpolation_mode: str = "random",
    key: jax.Array | None = None,
) -> jax.Array:
    """Gradient penalty for WGAN-GP.

    Penalizes the gradient norm of the critic to enforce Lipschitz constraint.

    Args:
        real_samples: Real data samples
        fake_samples: Generated data samples
        discriminator_fn: Discriminator/critic function
        lambda_gp: Gradient penalty weight
        reduction: Reduction method ('none', 'mean', 'sum')
        weights: Optional weights for batch elements
        interpolation_mode: How to interpolate ('random', 'uniform')
        key: JAX random key (required if interpolation_mode='random')

    Returns:
        Gradient penalty loss after specified reduction

    Example:
        >>> real = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        >>> fake = jnp.array([[0.5, 1.5], [2.5, 3.5]])
        >>> def disc_fn(x): return jnp.sum(x, axis=1)
        >>> gradient_penalty(real, fake, disc_fn, key=jax.random.key(0))
    """
    batch_size = real_samples.shape[0]

    if interpolation_mode == "random":
        if key is None:
            raise ValueError("Random key required for random interpolation")
        # Generate random interpolation factor for each sample in the batch
        alpha = jax.random.uniform(key, (batch_size,))
    elif interpolation_mode == "uniform":
        # Use uniform interpolation (0.5)
        alpha = jnp.full((batch_size,), 0.5)
    else:
        raise ValueError(f"Unknown interpolation_mode: {interpolation_mode}")

    # Reshape alpha to match the dimensions of real_samples
    alpha_reshaped = expand_dims_to_match(alpha, real_samples.ndim)

    # Create interpolated samples
    interpolated = alpha_reshaped * real_samples + (1 - alpha_reshaped) * fake_samples

    # Compute gradients of discriminator w.r.t. interpolated samples
    def disc_interpolated(x):
        outputs = discriminator_fn(x)
        # Ensure scalar output for gradient computation
        return jnp.sum(outputs)

    grads = jax.grad(disc_interpolated)(interpolated)

    # Compute gradient norm (flattening non-batch dimensions)
    grad_flat = jnp.reshape(grads, (batch_size, -1))
    grad_norm = jnp.sqrt(jnp.sum(jnp.square(grad_flat), axis=1) + 1e-12)

    # Compute penalty: (||grad|| - 1)^2
    penalty = jnp.square(grad_norm - 1.0)

    return lambda_gp * reduce_values(penalty, weights=weights, reduction=reduction)


# Helper functions


def _flatten_dict(d, parent_key=""):
    """Flatten a nested dictionary into (name, value) pairs."""
    items = []
    for k, v in d.items() if isinstance(d, dict) else enumerate(d):
        k = str(k)
        new_key = parent_key + "/" + k if parent_key else k
        if isinstance(v, (dict, list)):
            items.extend(_flatten_dict(v, new_key))
        else:
            items.append((new_key, v))
    return items


# Predicate functions for common use cases


def exclude_bias_predicate(name: str, param: jax.Array) -> bool:
    """Predicate to exclude bias parameters from regularization."""
    return "bias" not in name.lower()


def only_conv_predicate(name: str, param: jax.Array) -> bool:
    """Predicate to only regularize convolutional layer parameters."""
    return "conv" in name.lower() and param.ndim >= 3


def exclude_norm_predicate(name: str, param: jax.Array) -> bool:
    """Predicate to exclude normalization layer parameters."""
    excluded_terms = ["batch_norm", "layer_norm", "group_norm", "norm"]
    return not any(term in name.lower() for term in excluded_terms)
