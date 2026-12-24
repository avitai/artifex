"""Energy-based model base classes and utilities.

This module provides base classes for implementing energy-based models (EBMs)
using Flax NNX. EBMs learn a data distribution by modeling an energy function
E(x) where p(x) ∝ exp(-E(x)).
"""

import itertools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.base import GenerativeModel, require_rngs
from artifex.generative_models.core.configuration.energy_config import MCMCConfig
from artifex.generative_models.core.keyword_routing import call_with_accepted_keywords
from artifex.generative_models.core.sampling.inference import (
    inference_view,
    run_in_inference_mode,
)
from artifex.generative_models.models.energy.blocks import (
    conv_block,
    dense_block,
    EnergyBlockOptions,
)
from artifex.generative_models.models.energy.mcmc import langevin_dynamics


class EnergyFunction(nnx.Module):
    """Base class for energy functions.

    An energy function E(x) maps input data to scalar energy values.
    Lower energy values correspond to higher probability under the model.
    """

    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize the energy function.

        Args:
            rngs: Random number generators
        """
        super().__init__()
        del rngs

    def __call__(self, x: jax.Array) -> jax.Array:
        """Compute the energy of input data.

        A subclass with dropout also takes ``rngs``, its dropout keys for the call; the model
        passes them only to an energy function that declares them.

        Args:
            x: Input data of shape (batch_size, ...)

        Returns:
            Energy values of shape (batch_size,)
        """
        raise NotImplementedError("Subclasses must implement __call__")


class EnergyBasedModel(GenerativeModel):
    """Base class for Energy-Based Models.

    Energy-based models learn a probability distribution p(x) ∝ exp(-E(x))
    where E(x) is an energy function. Training uses contrastive divergence
    to maximize the likelihood of data points while minimizing the likelihood
    of generated samples.
    """

    def __init__(
        self,
        energy_fn: EnergyFunction,
        *,
        mcmc: MCMCConfig | None = None,
        rngs: nnx.Rngs,
        precision: jax.lax.Precision | None = None,
    ):
        """Initialize the energy-based model.

        Args:
            energy_fn: Energy function E(x)
            mcmc: Settings of the model's Langevin chains; the defaults of ``MCMCConfig`` when
                omitted
            rngs: Random number generators
            precision: Numerical precision for computations
        """
        super().__init__(rngs=rngs, precision=precision)
        self.energy_fn = energy_fn
        self.mcmc = MCMCConfig(name="mcmc") if mcmc is None else mcmc

    def energy(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Compute energy E(x) for input data.

        Args:
            x: Input data of shape (batch_size, ...)
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Energy values of shape (batch_size,)
        """
        return call_with_accepted_keywords(self.energy_fn, x, rngs=rngs)

    def energy_outputs(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> dict[str, jax.Array]:
        """Compute energy function outputs including energy and unnormalized log prob.

        Args:
            x: Input data of shape (batch_size, ...)
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Dictionary containing:
                - "energy": Energy values of shape (batch_size,)
                - "unnormalized_log_prob": Unnormalized log probabilities -E(x)
        """
        energy_values = self.energy(x, rngs=rngs)
        return {
            "energy": energy_values,
            "unnormalized_log_prob": -energy_values,
        }

    def unnormalized_log_prob(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Compute unnormalized log probability -E(x).

        Args:
            x: Input data of shape (batch_size, ...)
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Unnormalized log probabilities of shape (batch_size,)
        """
        return -self.energy(x, rngs=rngs)

    def score(self, x: jax.Array) -> jax.Array:
        """Compute the score function ∇_x log p(x) = -∇_x E(x) in inference mode.

        Args:
            x: Input data of shape (batch_size, ...)

        Returns:
            Score values with same shape as x
        """
        view = inference_view(self)

        def energy_single(x_single: jax.Array) -> jax.Array:
            return view.energy(x_single[None])[0]

        return -nnx.vmap(nnx.grad(energy_single))(x)

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Forward pass through the energy-based model.

        Note: Use model.train() for training mode and model.eval() for evaluation mode.

        Args:
            x: Input data of shape (batch_size, ...)
            rngs: Dropout keys for the energy; required to train with dropout. The score runs in
                inference mode, so it takes none.
            **kwargs: Additional keyword arguments

        Returns:
            dictionary containing:
            - "energy": Energy values E(x)
            - "unnormalized_log_prob": Unnormalized log probabilities -E(x)
            - "score": Score function values ∇_x log p(x)
        """
        energy_vals = self.energy(x, rngs=rngs)
        log_prob_vals = -energy_vals
        score_vals = self.score(x)

        return {
            "energy": energy_vals,
            "unnormalized_log_prob": log_prob_vals,
            "score": score_vals,
        }

    def contrastive_divergence_loss(
        self,
        real_data: jax.Array,
        fake_data: jax.Array,
        alpha: float = 0.01,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> dict[str, jax.Array]:
        """Compute contrastive divergence loss.

        The loss consists of:
        1. Contrastive divergence: E(real) - E(fake)
        2. Regularization: α * (E(real)² + E(fake)²)

        Args:
            real_data: Real data samples
            fake_data: Generated/fake data samples
            alpha: Regularization strength
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            dictionary containing loss components
        """
        real_energy = self.energy(real_data, rngs=rngs)
        fake_energy = self.energy(fake_data, rngs=rngs)

        # Contrastive divergence loss
        cd_loss = real_energy.mean() - fake_energy.mean()

        # Regularization loss to keep energies in reasonable range
        reg_loss = alpha * (real_energy**2 + fake_energy**2).mean()

        # Total loss
        total_loss = cd_loss + reg_loss

        return {
            "total_loss": total_loss,
            "contrastive_divergence": cd_loss,
            "regularization": reg_loss,
            "real_energy_mean": real_energy.mean(),
            "fake_energy_mean": fake_energy.mean(),
        }

    def loss_fn(
        self,
        batch: dict[str, jax.Array],
        model_outputs: dict[str, Any],
        *,
        rngs: nnx.Rngs | None = None,
        fake_samples: jax.Array | None = None,
        alpha: float = 0.01,
        **kwargs,
    ) -> dict[str, jax.Array]:
        """Compute loss for energy-based model training.

        Args:
            batch: Training batch containing real data
            model_outputs: Outputs from forward pass (unused)
            rngs: Dropout keys for this call; required to train with dropout.
            fake_samples: Generated samples for contrastive divergence
            alpha: Regularization strength
            **kwargs: Additional arguments

        Returns:
            dictionary containing loss and metrics

        Raises:
            ValueError: If fake_samples is not provided
        """
        if fake_samples is None:
            raise ValueError("fake_samples must be provided for EBM training")

        # Extract real data from batch
        real_data = self._extract_data_from_batch(batch)

        # Compute contrastive divergence loss
        return self.contrastive_divergence_loss(real_data, fake_samples, alpha, rngs=rngs)

    def generate(
        self,
        n_samples: int = 1,
        *,
        shape: tuple[int, ...] | None = None,
        rngs: nnx.Rngs | None = None,
        **chain_options: Any,
    ) -> jax.Array:
        """Generate samples using Langevin dynamics MCMC, in inference mode.

        The chain runs with the model's ``mcmc`` settings, except those the call passes.

        Args:
            n_samples: Number of samples to generate
            shape: Shape of each sample (excluding batch dimension)
            rngs: Keys for the samples, read from the ``sample`` stream; the model's own when
                omitted.
            **chain_options: Options of ``langevin_dynamics`` for this call, such as ``n_steps``,
                ``step_size``, ``noise_scale``, ``temperature`` and ``grad_clip``.

        Returns:
            Generated samples of shape (n_samples, *shape)

        Raises:
            ValueError: If shape is not provided
        """
        if shape is None:
            raise ValueError("shape must be provided for sample generation")

        sample_key = stream_key(require_rngs(rngs, "EnergyBasedModel.generate"), "sample")

        # Initialize samples from uniform noise
        key, subkey = jax.random.split(sample_key)
        samples = jax.random.uniform(subkey, (n_samples, *shape), minval=-1.0, maxval=1.0)

        settings = {**self._chain_options(), **chain_options}
        n_steps = settings.pop("n_steps")
        return run_in_inference_mode(
            _draw_by_langevin_dynamics, self, samples, key, settings, n_steps=n_steps
        )

    def _chain_options(self) -> dict[str, Any]:
        """Return the model's ``mcmc`` settings as options of ``langevin_dynamics``."""
        return {
            "n_steps": self.mcmc.n_steps,
            "step_size": self.mcmc.step_size,
            "noise_scale": self.mcmc.noise_scale,
            "grad_clip": self.mcmc.clip_value,
            "temperature": self.mcmc.temperature,
        }


def _draw_by_langevin_dynamics(
    model: EnergyBasedModel,
    samples: jax.Array,
    key: jax.Array,
    settings: dict[str, Any],
    *,
    n_steps: int,
) -> jax.Array:
    """Run ``n_steps`` of Langevin dynamics on the model's energy from ``samples``.

    ``settings`` holds the other options of ``langevin_dynamics``, as values of the program.
    """
    return langevin_dynamics(model.energy, samples, n_steps, key=key, **settings)


class MLPEnergyFunction(EnergyFunction):
    """MLP-based energy function.

    A simple energy function implemented as a multi-layer perceptron
    that maps input data to scalar energy values.
    """

    def __init__(
        self,
        hidden_dims: list[int],
        *,
        input_dim: int,
        activation: Callable = nnx.gelu,
        use_bias: bool = True,
        dropout_rate: float = 0.0,
        batch_norm: bool = False,
        use_residual: bool = False,
        rngs: nnx.Rngs,
    ):
        """Initialize MLP energy function.

        Args:
            hidden_dims: List of hidden layer dimensions
            input_dim: Input dimension
            activation: Activation function
            use_bias: Whether to use bias in linear layers
            dropout_rate: Dropout rate (0.0 to disable)
            batch_norm: Whether to normalize each hidden layer over the batch
            use_residual: Whether each hidden layer adds its input to its output
            rngs: Random number generators
        """
        super().__init__(rngs=rngs)

        self.hidden_dims = hidden_dims
        self.input_dim = input_dim
        self.activation = activation
        self.use_bias = use_bias
        self.dropout_rate = dropout_rate

        options = EnergyBlockOptions(
            activation=activation,
            use_bias=use_bias,
            norm="batch" if batch_norm else "none",
            dropout_rate=dropout_rate,
            use_residual=use_residual,
        )
        widths = itertools.pairwise([input_dim, *hidden_dims])
        self.layers = nnx.List([dense_block(width, options, rngs=rngs) for width in widths])

        # Output layer (single scalar output)
        self.output_layer = nnx.Linear(hidden_dims[-1], 1, use_bias=use_bias, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Forward pass through MLP energy function.

        Note: Use model.train() for training mode and model.eval() for evaluation mode.

        Args:
            x: Input data of shape (batch_size, input_dim)
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Energy values of shape (batch_size,)
        """
        # Flatten input if needed
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)

        for layer in self.layers:
            x = layer(x, rngs=rngs)

        # Output layer
        x = self.output_layer(x)

        # Return scalar energies (squeeze last dimension)
        return x.squeeze(-1)


class CNNEnergyFunction(EnergyFunction):
    """CNN-based energy function for image data.

    A convolutional energy function suitable for image data that
    uses smooth activation functions (like Swish) for better gradients.
    """

    def __init__(
        self,
        hidden_dims: list[int],
        *,
        input_channels: int = 1,
        kernel_size: int = 3,
        activation: Callable = nnx.silu,  # Swish activation
        use_bias: bool = True,
        dropout_rate: float = 0.0,
        batch_norm: bool = False,
        use_residual: bool = False,
        rngs: nnx.Rngs,
    ):
        """Initialize CNN energy function.

        Args:
            hidden_dims: List of channel dimensions for conv layers
            input_channels: Number of input channels
            kernel_size: Kernel size for convolutions
            activation: Activation function (use smooth functions like silu/swish)
            use_bias: Whether to use bias in conv layers
            dropout_rate: Dropout rate (0.0 to disable)
            batch_norm: Whether to normalize each hidden layer over the batch
            use_residual: Whether each hidden layer adds its input to its output
            rngs: Random number generators
        """
        super().__init__(rngs=rngs)

        self.hidden_dims = hidden_dims
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.activation = activation
        self.use_bias = use_bias
        self.dropout_rate = dropout_rate

        options = EnergyBlockOptions(
            activation=activation,
            use_bias=use_bias,
            norm="batch" if batch_norm else "none",
            dropout_rate=dropout_rate,
            use_residual=use_residual,
        )
        # Every layer halves the resolution
        self.layers = nnx.List(
            [
                conv_block(channels, options, kernel_size=kernel_size, stride=2, rngs=rngs)
                for channels in itertools.pairwise([input_channels, *hidden_dims])
            ]
        )

        # Linear layer after global average pooling
        self.output_layer = nnx.Linear(hidden_dims[-1], 1, use_bias=use_bias, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Forward pass through CNN energy function.

        Note: Use model.train() for training mode and model.eval() for evaluation mode.

        Args:
            x: Input images of shape (batch_size, height, width, channels)
            rngs: Dropout keys for this call; required to train with dropout.

        Returns:
            Energy values of shape (batch_size,)
        """
        for layer in self.layers:
            x = layer(x, rngs=rngs)

        # Global average pooling
        x = jnp.mean(x, axis=(1, 2))  # Average over spatial dimensions

        # Final linear layer to get scalar energy
        x = self.output_layer(x)

        return x.squeeze(-1)
