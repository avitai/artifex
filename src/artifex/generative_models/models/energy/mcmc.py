"""MCMC sampling utilities for energy-based models.

This module provides sampling algorithms for energy-based models, including
Langevin dynamics and buffer-based sampling strategies.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import require_key
from substrax.validation import validate_positive_int

from artifex.generative_models.core.configuration.validation import validate_probability


def langevin_dynamics(
    energy_fn: Callable[[jax.Array], jax.Array],
    initial_samples: jax.Array,
    n_steps: int,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
    clip_range: tuple[float, float] = (-1.0, 1.0),
    grad_clip: float = 0.03,
    temperature: float = 1.0,
    *,
    key: jax.Array,
) -> jax.Array:
    """Sample from energy-based model using Langevin dynamics.

    Langevin dynamics performs MCMC sampling by taking gradient steps
    on the energy function with added noise. With temperature T, we sample
    from p(x) ∝ exp(-E(x)/T):

    x_{t+1} = x_t - α * ∇_x [E(x_t)/T] + √(2α) * ε_t

    where α is the step size and ε_t is Gaussian noise.
    Higher temperature leads to smaller effective gradients and more exploration.

    Args:
        energy_fn: Energy function E(x)
        initial_samples: Initial samples of shape (batch_size, ...)
        n_steps: Number of MCMC steps
        step_size: Step size α for gradient updates
        noise_scale: Standard deviation of noise added at each step
        clip_range: Range to clip samples to (min, max)
        grad_clip: Maximum magnitude for gradients (for stability)
        temperature: Temperature for Boltzmann distribution (higher = more exploration)
        key: The run's key: one JAX key

    Returns:
        Final samples after n_steps of Langevin dynamics
    """
    key = require_key(key)

    # Define energy function for a single sample (used with vmap+grad)
    def energy_single(x_single: jax.Array) -> jax.Array:
        return energy_fn(x_single[None])[0] / temperature

    grad_fn = nnx.vmap(nnx.grad(energy_single))

    def langevin_body(
        carry: tuple[jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        samples, rng = carry
        rng, step_key = jax.random.split(rng)

        # Add noise first (from EBM literature)
        noise = jax.random.normal(step_key, samples.shape) * noise_scale
        samples = samples + noise
        samples = jnp.clip(samples, clip_range[0], clip_range[1])

        # Compute gradients of energy/temperature w.r.t. samples
        grads = grad_fn(samples)

        # Clip gradients for stability
        grads = jnp.clip(grads, -grad_clip, grad_clip)

        # Update samples using gradient descent on energy
        samples = samples - step_size * grads

        # Clip samples to valid range
        samples = jnp.clip(samples, clip_range[0], clip_range[1])

        return (samples, rng), None

    (samples, _), _ = jax.lax.scan(langevin_body, (initial_samples, key), None, length=n_steps)

    return samples


def langevin_dynamics_with_trajectory(
    energy_fn: Callable[[jax.Array], jax.Array],
    initial_samples: jax.Array,
    n_steps: int,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
    clip_range: tuple[float, float] = (-1.0, 1.0),
    grad_clip: float = 0.03,
    save_every: int = 1,
    temperature: float = 1.0,
    *,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Langevin dynamics with trajectory recording.

    Same as langevin_dynamics but also returns the trajectory of samples.
    Samples from p(x) ∝ exp(-E(x)/T).

    Args:
        energy_fn: Energy function E(x)
        initial_samples: Initial samples of shape (batch_size, ...)
        n_steps: Number of MCMC steps
        step_size: Step size for gradient updates
        noise_scale: Standard deviation of noise
        clip_range: Range to clip samples to
        grad_clip: Maximum magnitude for gradients
        save_every: Save trajectory every N steps
        temperature: Temperature for Boltzmann distribution (higher = more exploration)
        key: The run's key: one JAX key

    Returns:
        Tuple of (final_samples, trajectory) where trajectory has shape
        (n_trajectory_points, batch_size, ...)
    """
    key = require_key(key)

    # Define energy function for a single sample (used with vmap+grad)
    def energy_single(x_single: jax.Array) -> jax.Array:
        return energy_fn(x_single[None])[0] / temperature

    grad_fn = nnx.vmap(nnx.grad(energy_single))

    def langevin_body(
        carry: tuple[jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        samples, rng = carry
        rng, step_key = jax.random.split(rng)

        # Add noise first
        noise = jax.random.normal(step_key, samples.shape) * noise_scale
        samples = samples + noise
        samples = jnp.clip(samples, clip_range[0], clip_range[1])

        # Compute gradients of energy/temperature
        grads = grad_fn(samples)
        grads = jnp.clip(grads, -grad_clip, grad_clip)

        # Update samples
        samples = samples - step_size * grads
        samples = jnp.clip(samples, clip_range[0], clip_range[1])

        return (samples, rng), samples

    (final_samples, _), all_samples = jax.lax.scan(
        langevin_body, (initial_samples, key), None, length=n_steps
    )

    # Build trajectory: select every save_every-th step
    # all_samples shape: (n_steps, batch_size, ...)
    # Include initial samples at the start
    trajectory_indices = jnp.arange(save_every - 1, n_steps, save_every)
    trajectory_steps = all_samples[trajectory_indices]
    trajectory = jnp.concatenate([initial_samples[None], trajectory_steps], axis=0)

    return final_samples, trajectory


class SampleBuffer(nnx.Module):
    """The most recent end points of MCMC chains, from which later chains start.

    Starting most chains from stored samples and the rest from noise lets short chains go on
    from where earlier ones stopped (Du & Mordatch, 2019, https://arxiv.org/abs/1903.08689).

    The samples are an array with one row for each of the ``capacity`` places, written in turn,
    so every operation has the same shapes whatever the buffer holds. The buffer can be used and
    updated inside ``nnx.jit`` and ``nnx.scan``, and it is part of the state of a model that
    holds it.
    """

    def __init__(
        self,
        sample_shape: tuple[int, ...],
        *,
        capacity: int = 8192,
        reinit_prob: float = 0.05,
    ) -> None:
        """Allocate an empty buffer.

        Args:
            sample_shape: Shape of one sample, without the batch dimension
            capacity: Number of samples the buffer keeps; anything below 1 is refused
            reinit_prob: Probability that a chain starts from noise and not from a stored sample;
                anything outside [0, 1] is refused
        """
        capacity = validate_positive_int(capacity, "capacity")
        validate_probability(reinit_prob, "reinit_prob")
        self.sample_shape = tuple(sample_shape)
        self.capacity = capacity
        self.reinit_prob = reinit_prob
        self.samples = nnx.Variable(jnp.zeros((capacity, *self.sample_shape)))
        self.count = nnx.Variable(jnp.zeros((), jnp.int32))
        self.write_index = nnx.Variable(jnp.zeros((), jnp.int32))

    @property
    def num_samples(self) -> jax.Array:
        """Number of samples the buffer holds."""
        return self.count[...]

    def clear(self) -> None:
        """Remove every sample from the buffer."""
        self.count[...] = jnp.zeros((), jnp.int32)
        self.write_index[...] = jnp.zeros((), jnp.int32)

    def sample(self, batch_size: int, *, key: jax.Array) -> jax.Array:
        """Draw stored samples uniformly, with replacement.

        Args:
            batch_size: Number of samples to draw
            key: The draw's key: one JAX key

        Returns:
            Samples of shape (batch_size, *sample_shape); zeros when the buffer is empty
        """
        n_stored = jnp.maximum(self.num_samples, 1)
        places = jax.random.randint(require_key(key), (batch_size,), 0, n_stored)
        return self.samples[places]

    def sample_initial(self, batch_size: int, *, key: jax.Array) -> jax.Array:
        """Draw the points a batch of chains starts from.

        Each point is uniform noise in [-1, 1] with probability ``reinit_prob`` and a stored
        sample otherwise. All are noise while the buffer is empty.

        Args:
            batch_size: Number of chains
            key: The draw's key: one JAX key

        Returns:
            Start points of shape (batch_size, *sample_shape)
        """
        choice_key, noise_key, stored_key = jax.random.split(require_key(key), 3)
        chosen = jax.random.bernoulli(choice_key, self.reinit_prob, (batch_size,))
        starts_from_noise = (chosen | (self.num_samples == 0)).reshape(
            batch_size, *(1 for _ in self.sample_shape)
        )
        noise = jax.random.uniform(
            noise_key, (batch_size, *self.sample_shape), minval=-1.0, maxval=1.0
        )
        return jnp.where(starts_from_noise, noise, self.sample(batch_size, key=stored_key))

    def update_buffer(self, new_samples: jax.Array) -> None:
        """Store samples, in place of the oldest ones once the buffer is full.

        Args:
            new_samples: Samples of shape (batch_size, *sample_shape); the last ``capacity`` of
                a larger batch are kept

        Raises:
            ValueError: If the samples do not have the buffer's sample shape
        """
        if new_samples.shape[1:] != self.sample_shape:
            raise ValueError(
                f"The samples have shape {new_samples.shape[1:]} and the buffer holds samples "
                f"of shape {self.sample_shape}"
            )
        kept = new_samples[-self.capacity :]
        n_kept = kept.shape[0]
        places = (self.write_index[...] + jnp.arange(n_kept)) % self.capacity
        self.samples[places] = kept
        self.count[...] = jnp.minimum(self.num_samples + n_kept, self.capacity)
        self.write_index[...] = (self.write_index[...] + n_kept) % self.capacity


def improved_langevin_dynamics(
    energy_fn: Callable[[jax.Array], jax.Array],
    initial_samples: jax.Array,
    n_steps: int,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
    clip_range: tuple[float, float] = (-1.0, 1.0),
    grad_clip: float = 0.03,
    adaptive_step_size: bool = True,
    target_acceptance: float = 0.574,  # Optimal for Langevin
    *,
    key: jax.Array,
) -> jax.Array:
    """Improved Langevin dynamics with adaptive step size.

    Args:
        energy_fn: Energy function E(x)
        initial_samples: Initial samples
        n_steps: Number of MCMC steps
        step_size: Initial step size
        noise_scale: Noise standard deviation
        clip_range: Clipping range
        grad_clip: Gradient clipping
        adaptive_step_size: Whether to adapt step size
        target_acceptance: Target acceptance rate for adaptation
        key: The run's key: one JAX key

    Returns:
        Final samples after MCMC
    """
    key = require_key(key)

    adaptation_window = min(50, max(1, n_steps // 10))

    # Define energy function for a single sample (used with vmap+grad)
    def energy_single(x_single: jax.Array) -> jax.Array:
        return energy_fn(x_single[None])[0]

    grad_fn = nnx.vmap(nnx.grad(energy_single))

    # carry: (samples, key, current_step_size, n_accepted, step_counter)
    def langevin_body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
        samples, rng, current_step_size, n_accepted, step_counter = carry
        rng, step_key = jax.random.split(rng)

        # Store current energy for acceptance computation
        old_energy = energy_fn(samples)

        # Langevin step
        noise = jax.random.normal(step_key, samples.shape) * noise_scale
        noisy_samples = samples + noise
        noisy_samples = jnp.clip(noisy_samples, clip_range[0], clip_range[1])

        # Compute gradients
        grads = grad_fn(noisy_samples)
        grads = jnp.clip(grads, -grad_clip, grad_clip)

        # Propose new samples
        new_samples = noisy_samples - current_step_size * grads
        new_samples = jnp.clip(new_samples, clip_range[0], clip_range[1])

        # Adaptive step size tracking
        new_energy = energy_fn(new_samples)
        energy_diff = new_energy - old_energy
        accepted = jnp.mean(energy_diff < 0)
        new_n_accepted = n_accepted + accepted
        new_counter = step_counter + 1

        # Adapt step size every adaptation_window steps (using jnp.where for JIT compat)
        at_window = (new_counter % adaptation_window) == 0
        acceptance_rate = new_n_accepted / adaptation_window
        grow = acceptance_rate > target_acceptance
        scale_factor = jnp.where(grow, 1.05, 0.95)
        adapted_step_size = jnp.where(
            at_window & adaptive_step_size,
            current_step_size * scale_factor,
            current_step_size,
        )
        adapted_n_accepted = jnp.where(at_window, jnp.zeros_like(new_n_accepted), new_n_accepted)

        return (new_samples, rng, adapted_step_size, adapted_n_accepted, new_counter), None

    init_carry = (
        initial_samples,
        key,
        jnp.array(step_size),
        jnp.array(0.0),
        jnp.array(0),
    )
    (final_samples, _, _, _, _), _ = jax.lax.scan(langevin_body, init_carry, None, length=n_steps)

    return final_samples


def persistent_contrastive_divergence(
    energy_fn: Callable[[jax.Array], jax.Array],
    real_samples: jax.Array,
    sample_buffer: SampleBuffer,
    n_mcmc_steps: int = 60,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
    grad_clip: float = 0.03,
    temperature: float = 1.0,
    *,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Persistent Contrastive Divergence with sample buffer.

    Args:
        energy_fn: Energy function
        real_samples: Real data samples
        sample_buffer: Buffer for storing generated samples
        n_mcmc_steps: Number of MCMC steps
        step_size: Step size for Langevin dynamics
        noise_scale: Noise scale for Langevin dynamics
        grad_clip: Largest magnitude of each gradient entry in a Langevin step
        temperature: Temperature for Boltzmann distribution (higher = more exploration)
        key: The run's key: one JAX key

    Returns:
        Tuple of (real_samples, generated_samples); no gradient flows through the generated samples
    """
    start_key, chain_key = jax.random.split(require_key(key))
    initial_samples = sample_buffer.sample_initial(real_samples.shape[0], key=start_key)

    # Run MCMC
    generated_samples = langevin_dynamics(
        energy_fn=energy_fn,
        initial_samples=initial_samples,
        n_steps=n_mcmc_steps,
        step_size=step_size,
        noise_scale=noise_scale,
        key=chain_key,
        grad_clip=grad_clip,
        temperature=temperature,
    )

    # The samples are constants of the loss, so no gradient follows the chain
    generated_samples = jax.lax.stop_gradient(generated_samples)
    sample_buffer.update_buffer(generated_samples)

    return real_samples, generated_samples
