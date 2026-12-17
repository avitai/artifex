"""Protocol definitions for training modules.

This module defines protocols used by trainers to ensure type safety
and consistent interfaces across different model types.
"""

from __future__ import annotations

from typing import Protocol

import jax


class NoiseScheduleProtocol(Protocol):
    """Protocol for noise schedules used by diffusion trainers.

    Defines the interface that noise schedules must implement to be
    compatible with the diffusion training infrastructure.

    Attributes:
        num_timesteps: Total number of diffusion timesteps.
        alphas_cumprod: Cumulative product of alpha values at each timestep.
            Shape (num_timesteps,).

    ``NoiseSchedule`` in ``artifex.generative_models.core.noise_schedule`` implements it. A schedule
    stores ``1 - alphas_cumprod`` rather than subtracting it from one, which loses most float32
    digits at the first timesteps, so the velocity and the ratio come from the schedule.
    """

    num_timesteps: int
    alphas_cumprod: jax.Array

    def add_noise(
        self,
        x: jax.Array,
        noise: jax.Array,
        t: jax.Array,
    ) -> jax.Array:
        """Add noise to data at given timesteps.

        Args:
            x: Clean data, shape (batch, ...).
            noise: Noise samples, same shape as x.
            t: Integer timesteps, shape (batch,).

        Returns:
            Noisy data at timestep t.
        """
        ...

    def predict_v(
        self,
        x_start: jax.Array,
        t: jax.Array,
        noise: jax.Array,
    ) -> jax.Array:
        """Compute the velocity target at given timesteps.

        Args:
            x_start: Clean data, shape (batch, ...).
            t: Integer timesteps, shape (batch,).
            noise: Noise samples, same shape as x_start.

        Returns:
            ``sqrt(alphas_cumprod) * noise - sqrt(1 - alphas_cumprod) * x_start``.
        """
        ...

    def snr(self, t: jax.Array) -> jax.Array:
        """Compute the signal-to-noise ratio at given timesteps.

        Args:
            t: Integer timesteps, shape (batch,).

        Returns:
            ``alphas_cumprod / (1 - alphas_cumprod)`` at timestep t.
        """
        ...
