"""VAE-specific trainer with KL annealing and beta-VAE support.

Provides specialized training utilities for Variational Autoencoders including
KL divergence annealing schedules, beta-VAE weighting, and free bits constraints.

References:
    - Beta-VAE: https://openreview.net/forum?id=Sy2fzU9gl
    - Cyclical Annealing: https://arxiv.org/abs/1903.10145
    - Free Bits: https://arxiv.org/abs/1606.04934
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import require_key

from artifex.generative_models.core.keyword_routing import call_with_accepted_keywords
from artifex.generative_models.core.losses.vae import (
    vae_elbo_terms,
    vae_kl_components,
    vae_reconstruction_loss,
    VAEReconstructionLossType,
)
from artifex.generative_models.extensions.base import (
    add_extension_losses,
    extension_losses,
    model_extensions,
)
from artifex.generative_models.training.objective import objective_value_and_grad
from artifex.generative_models.training.utils import extract_batch_data


@dataclass(frozen=True, slots=True)
class VAETrainingConfig:
    """Configuration for VAE-specific training.

    Attributes:
        kl_annealing: Type of KL annealing schedule.
            - "none": No annealing, use full beta from start
            - "linear": Linear warmup from 0 to beta
            - "sigmoid": Sigmoid-shaped warmup
            - "cyclical": Cyclical annealing with periodic resets
        kl_warmup_steps: Number of steps to reach full KL weight.
        beta: Final beta weight for KL term (beta-VAE).
            Higher values encourage disentanglement but may hurt reconstruction.
        free_bits: Minimum KL per latent dimension (0 = disabled).
            Prevents posterior collapse by ensuring minimum information flow.
        cyclical_period: Period for cyclical annealing (if used).
    """

    kl_annealing: Literal["none", "linear", "sigmoid", "cyclical"] = "linear"
    kl_warmup_steps: int = 10000
    beta: float = 1.0
    free_bits: float = 0.0
    cyclical_period: int = 10000


class VAETrainer(nnx.Module):
    """VAE-specific trainer with KL annealing and beta-VAE support.

    This trainer provides a JIT-compatible interface for training VAEs with:
    - KL annealing schedules (linear, sigmoid, cyclical)
    - Beta-VAE weighting for disentanglement
    - Free bits constraint to prevent posterior collapse

    The train_step method takes model and optimizer as explicit arguments. The trainer is
    a module itself, so compile the method of the class and pass the trainer to it.

    The trainer computes the ELBO loss with configurable KL weighting:
        L = reconstruction_loss + beta * kl_weight(step) * kl_loss

    Each extension with a loss in ``model.extensions`` adds its weighted term, reported under
    its name. The model holds the extensions, so the optimizer trains their parameters.

    Example (non-JIT):
        ```python
        from artifex.generative_models.training.trainers import (
            VAETrainer,
            VAETrainingConfig,
        )

        config = VAETrainingConfig(
            kl_annealing="cyclical",
            beta=4.0,
            free_bits=0.5,
        )
        trainer = VAETrainer(config)

        # Create model and optimizer separately
        model = VAEModel(config, rngs=nnx.Rngs(0))
        optimizer = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)

        # Training loop
        base_key = jax.random.key(0)
        for step, batch in enumerate(data):
            loss, metrics = trainer.train_step(
                model, optimizer, batch, step=step, rng=jax.random.fold_in(base_key, step)
            )
        ```

    Example (JIT-compiled):
        ```python
        trainer = VAETrainer(config)
        jit_step = nnx.jit(VAETrainer.train_step)
        base_key = jax.random.key(0)

        for step, batch in enumerate(data):
            loss, metrics = jit_step(
                trainer, model, optimizer, batch, step=step, rng=jax.random.fold_in(base_key, step)
            )
        ```

    Note:
        The model is expected to return a canonical dict with
        ``reconstructed``, ``mean``, and ``log_var`` keys from its forward pass.
        The trainer handles ELBO loss computation and KL annealing.
    """

    def __init__(self, config: VAETrainingConfig | None = None) -> None:
        """Initialize VAE trainer.

        Args:
            config: VAE training configuration. Uses defaults if not provided.
        """
        self.config = config or VAETrainingConfig()
        # Store numeric schedule scalars as plain jax.Array attributes so sweeps over
        # beta, kl_warmup_steps, or cyclical_period lower to identical XLA HLO and
        # checkpoints preserve them in objective state (as optax.inject_hyperparams does).
        self._beta = jnp.asarray(self.config.beta, dtype=jnp.float32)
        self._kl_warmup_steps = jnp.asarray(self.config.kl_warmup_steps, dtype=jnp.float32)
        self._cyclical_period = jnp.asarray(self.config.cyclical_period, dtype=jnp.float32)

    def get_kl_weight(self, step: int | jax.Array) -> jax.Array:
        """Compute KL weight based on annealing schedule.

        This method is JIT-compatible - uses JAX operations instead of Python builtins.

        Args:
            step: Current training step (can be traced array for JIT).

        Returns:
            KL weight multiplier (0.0 to beta).
        """
        step = jnp.asarray(step, dtype=jnp.float32)
        beta = self._beta
        warmup = jnp.maximum(1.0, self._kl_warmup_steps)

        if self.config.kl_annealing == "none":
            return beta

        if self.config.kl_annealing == "linear":
            progress = jnp.minimum(1.0, step / warmup)
            return beta * progress

        if self.config.kl_annealing == "sigmoid":
            # Sigmoid annealing centered at warmup_steps/2
            center = self._kl_warmup_steps / 2.0
            scale = jnp.maximum(1.0, self._kl_warmup_steps / 10.0)
            x = (step - center) / scale
            progress = 1 / (1 + jnp.exp(-x))
            return beta * progress

        if self.config.kl_annealing == "cyclical":
            # Cyclical annealing with linear ramp within each cycle
            cycle_position = step % self._cyclical_period
            half_period = jnp.maximum(1.0, self._cyclical_period / 2.0)
            progress = jnp.minimum(1.0, cycle_position / half_period)
            return beta * progress

        return beta

    def apply_free_bits(self, kl_per_dim: jax.Array) -> jax.Array:
        """Apply free bits constraint to KL divergence.

        Ensures minimum KL per latent dimension to prevent posterior collapse.

        Args:
            kl_per_dim: KL divergence per latent dimension.

        Returns:
            KL divergence with free bits applied.
        """
        if self.config.free_bits <= 0:
            return kl_per_dim
        return jnp.maximum(kl_per_dim, self.config.free_bits)

    def compute_kl_loss(
        self,
        mean: jax.Array,
        logvar: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute KL divergence from standard normal.

        Args:
            mean: Latent mean, shape (batch, latent_dim).
            logvar: Latent log-variance, shape (batch, latent_dim).

        Returns:
            Tuple of (total_kl_loss, kl_per_sample) where:
                - total_kl_loss: Scalar mean KL loss
                - kl_per_sample: KL loss per sample, shape (batch,)
        """
        return vae_kl_components(mean, logvar, free_bits=self.config.free_bits)

    def compute_reconstruction_loss(
        self,
        x: jax.Array,
        recon_x: jax.Array,
        loss_type: VAEReconstructionLossType = "mse",
    ) -> jax.Array:
        """Compute reconstruction loss.

        Args:
            x: Original input, shape (batch, ...).
            recon_x: Reconstructed output, shape (batch, ...).
            loss_type: Type of reconstruction loss.

        Returns:
            Scalar reconstruction loss.
        """
        return vae_reconstruction_loss(recon_x, x, loss_type=loss_type)

    def compute_loss(
        self,
        model: nnx.Module,
        batch: dict[str, Any],
        step: int | jax.Array,
        loss_type: VAEReconstructionLossType = "mse",
        *,
        rngs: nnx.Rngs | None = None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute VAE loss with KL annealing and the extensions' losses.

        Args:
            model: VAE model to evaluate.
            batch: Batch dictionary with "image" or "data" key.
            step: Current training step for annealing and for scheduled extension weights.
            loss_type: Type of reconstruction loss.
            rngs: Optional call-time random number generators forwarded to ``model``.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        # Get input data using shared utility
        x = extract_batch_data(batch)

        # Forward pass - VAE-family models expose one canonical output contract
        outputs = call_with_accepted_keywords(model, x, rngs=rngs) if rngs is not None else model(x)
        if not isinstance(outputs, dict):
            raise TypeError("VAE trainer expects model(x) to return a canonical dict output")

        recon_x = outputs["reconstructed"]
        mean = outputs["mean"]
        logvar = outputs["log_var"]

        # Apply KL annealing
        kl_weight = self.get_kl_weight(step)
        losses = vae_elbo_terms(
            reconstructed=recon_x,
            targets=x,
            mean=mean,
            log_var=logvar,
            beta=kl_weight,
            reconstruction_loss_type=loss_type,
            free_bits=self.config.free_bits,
        )

        metrics = {
            "loss": losses["total_loss"],
            "reconstruction_loss": losses["reconstruction_loss"],
            "kl_loss": losses["kl_loss"],
            "kl_weight": kl_weight,
        }

        return add_extension_losses(
            losses["total_loss"],
            metrics,
            extension_losses(model_extensions(model), batch, outputs, step=step),
        )

    def train_step(  # noqa: PLR0913  # mirrors step args plus required call-time rng
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        batch: dict[str, Any],
        step: int | jax.Array = 0,
        loss_type: VAEReconstructionLossType = "mse",
        *,
        rng: jax.Array,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Execute a single training step.

        Compile it with the trainer as an argument:
            jit_step = nnx.jit(VAETrainer.train_step)
            loss, metrics = jit_step(trainer, model, optimizer, batch, step=step, rng=step_key)

        Args:
            model: VAE model to train.
            optimizer: NNX optimizer for parameter updates.
            batch: Batch dictionary with "image" or "data" key.
            step: Current training step for annealing.
            loss_type: Type of reconstruction loss.
            rng: Per-step JAX PRNG key for stochastic reparameterization.

        Returns:
            Tuple of (loss, metrics_dict).
        """
        key = require_key(rng, name="rng")
        (loss, metrics), grads = objective_value_and_grad(
            model, VAEObjective(self, loss_type), batch, key, step
        )
        optimizer.update(model, grads)

        return loss, metrics

    def create_loss_fn(
        self,
        loss_type: VAEReconstructionLossType = "mse",
    ) -> VAEObjective:
        """Create the objective for the generic Trainer and the epoch loops.

        Args:
            loss_type: Type of reconstruction loss.

        Returns:
            The objective, a module that is called as
            ``(model, batch, rng, step) -> (loss, metrics)`` and holds this trainer.
        """
        return VAEObjective(self, loss_type)


class VAEObjective(nnx.Module):
    """The loss of a ``VAETrainer`` as a step-aware objective."""

    def __init__(self, trainer: VAETrainer, loss_type: VAEReconstructionLossType = "mse") -> None:
        """Hold the trainer whose loss this is.

        Args:
            trainer: The trainer.
            loss_type: Type of reconstruction loss.
        """
        self.trainer = trainer
        self.loss_type: VAEReconstructionLossType = loss_type

    def __call__(
        self,
        model: nnx.Module,
        batch: dict[str, Any],
        rng: jax.Array,
        step: int | jax.Array,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute the loss, forwarding ``rng`` as call-time ``nnx.Rngs``.

        Args:
            model: VAE model to evaluate.
            batch: Batch dictionary with "image" or "data" key.
            rng: Random key of the step.
            step: Current training step.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        key = require_key(rng, name="rng")
        return self.trainer.compute_loss(
            model, batch, step, self.loss_type, rngs=nnx.Rngs(sample=key)
        )
