"""Glow normalizing flow baseline with a retained single image scale."""

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.configuration import GlowConfig
from artifex.generative_models.core.layers import get_activation_function
from artifex.generative_models.models.flow.base import FlowLayer, NormalizingFlow


class ActNormLayer(FlowLayer):
    """Activation Normalization layer from Glow (Kingma & Dhariwal, 2018).

    Performs per-channel affine normalization ``y = (x + bias) * exp(logs)`` with
    eagerly initialized ``(1, 1, 1, num_channels)`` trainable parameters. Explicit
    data-dependent initialization is provided via :meth:`initialize_from_data` so
    forward calls never mutate module state or trigger ``nnx.jit`` retracing.
    """

    def __init__(self, num_channels: int, *, rngs: nnx.Rngs | None = None):
        """Initialize ActNorm layer with full-rank ``(1, 1, 1, num_channels)`` parameters.

        Args:
            num_channels: Number of channels in the input.
            rngs: Optional random number generators.
        """
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.key(0))
        super().__init__(rngs=rngs)
        self.num_channels = num_channels

        # Identity transform at construction: bias = 0, logs = 0 -> y = x.
        self.logs = nnx.Param(jnp.zeros((1, 1, 1, num_channels)))
        self.bias = nnx.Param(jnp.zeros((1, 1, 1, num_channels)))

    def initialize_from_data(self, x: jax.Array, *, eps: float = 1e-6) -> None:
        """Initialize ``bias`` and ``logs`` in place so ``forward(x)`` has zero mean and unit std.

        Call this explicitly on a representative initialization batch before training
        starts (outside ``nnx.jit``). Parameter shapes remain ``(1, 1, 1, num_channels)``
        so the module ``GraphDef`` is preserved.

        Args:
            x: Representative batch of shape ``(batch, height, width, channels)`` or
                ``(batch, channels)``.
            eps: Lower floor on per-channel standard deviation to guard constant channels.

        Raises:
            ValueError: If ``x`` is not 2D or 4D, or its trailing channel count does not
                match ``num_channels``.
        """
        if x.shape[-1] != self.num_channels:
            raise ValueError(f"Input has {x.shape[-1]} channels, expected {self.num_channels}")
        if x.ndim == 4:
            mean = jnp.mean(x, axis=(0, 1, 2), keepdims=True)
            std = jnp.std(x, axis=(0, 1, 2), keepdims=True)
        elif x.ndim == 2:
            mean = jnp.mean(x, axis=0).reshape((1, 1, 1, self.num_channels))
            std = jnp.std(x, axis=0).reshape((1, 1, 1, self.num_channels))
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        safe_std = jnp.maximum(std, jnp.asarray(eps, dtype=std.dtype))
        self.bias[...] = (-mean).astype(self.bias[...].dtype)
        self.logs[...] = (-jnp.log(safe_std)).astype(self.logs[...].dtype)

    def forward(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Forward transformation without mutating module state.

        Args:
            x: Input tensor of shape ``(B, H, W, C)`` or ``(B, C)``.
            rngs: Optional random number generators.

        Returns:
            Tuple of ``(transformed_x, log_det_jacobian)``.

        Raises:
            ValueError: If ``x`` is not 2D or 4D.
        """
        bias = self.bias[...]
        logs = self.logs[...]

        if x.ndim == 4:
            y = (x + bias) * jnp.exp(logs)
            batch_size, height, width = x.shape[:3]
            log_det = jnp.full((batch_size,), height * width * jnp.sum(logs))
        elif x.ndim == 2:
            bias_2d = jnp.reshape(bias, (1, -1))
            logs_2d = jnp.reshape(logs, (1, -1))
            y = (x + bias_2d) * jnp.exp(logs_2d)
            log_det = jnp.full((x.shape[0],), jnp.sum(logs))
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        return y, log_det

    def inverse(self, y: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Inverse transformation.

        Args:
            y: Input tensor of shape ``(B, H, W, C)`` or ``(B, C)``.
            rngs: Optional random number generators.

        Returns:
            Tuple of ``(transformed_y, log_det_jacobian)``.

        Raises:
            ValueError: If ``y`` is not 2D or 4D.
        """
        bias = self.bias[...]
        logs = self.logs[...]

        if y.ndim == 4:
            x = y * jnp.exp(-logs) - bias
            batch_size, height, width = y.shape[:3]
            log_det = jnp.full((batch_size,), -height * width * jnp.sum(logs))
        elif y.ndim == 2:
            bias_2d = jnp.reshape(bias, (1, -1))
            logs_2d = jnp.reshape(logs, (1, -1))
            x = y * jnp.exp(-logs_2d) - bias_2d
            log_det = jnp.full((y.shape[0],), -jnp.sum(logs))
        else:
            raise ValueError(f"Unsupported input shape: {y.shape}")

        return x, log_det


class InvertibleConv1x1(FlowLayer):
    """Invertible 1x1 Convolution from Glow paper.

    Uses a learned weight matrix W to mix channels.
    """

    def __init__(self, num_channels: int, *, rngs: nnx.Rngs | None = None):
        """Initialize InvertibleConv1x1 layer.

        Args:
            num_channels: Number of channels in the input
            rngs: Optional random number generators
        """
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.key(0))
        super().__init__(rngs=rngs)
        self.num_channels = num_channels

        # Initialize weight matrix as random orthogonal matrix using SVD (GPU safe)
        if hasattr(rngs, "params"):
            key = rngs.params()
        else:
            key = jax.random.key(0)

        # Generate random orthogonal matrix
        q, _ = jnp.linalg.qr(jax.random.normal(key, (num_channels, num_channels)))
        self.weight = nnx.Param(q)

    def forward(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Forward transformation.

        Args:
            x: Input tensor
            rngs: Optional random number generators

        Returns:
            Tuple of (transformed_x, log_det_jacobian)
        """
        if len(x.shape) == 4:  # (batch, height, width, channels)
            batch_size, height, width, channels = x.shape

            # Check channel compatibility
            if channels != self.num_channels:
                raise ValueError(f"Input has {channels} channels, expected {self.num_channels}")

            # Reshape for matrix multiplication
            x_reshaped = jnp.reshape(x, (batch_size * height * width, channels))

            # Apply 1x1 convolution: y = x @ W
            y_reshaped = x_reshaped @ self.weight

            # Reshape back
            y = jnp.reshape(y_reshaped, (batch_size, height, width, channels))

            # Log determinant: |det W|^(height*width)
            log_det_W = jnp.linalg.slogdet(self.weight)[1]
            log_det = height * width * log_det_W
            log_det = jnp.full((batch_size,), log_det)

        elif len(x.shape) == 2:  # (batch, features)
            batch_size, features = x.shape

            # Check feature compatibility
            if features != self.num_channels:
                raise ValueError(f"Input has {features} features, expected {self.num_channels}")

            # Apply transformation: y = x @ W
            y = x @ self.weight

            # Log determinant
            log_det_W = jnp.linalg.slogdet(self.weight)[1]
            log_det = jnp.full((batch_size,), log_det_W)
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        return y, log_det

    def inverse(self, y: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Inverse transformation.

        Args:
            y: Input tensor
            rngs: Optional random number generators

        Returns:
            Tuple of (transformed_y, log_det_jacobian)
        """
        # Compute inverse weight matrix
        W_inv = jnp.linalg.inv(self.weight)

        if len(y.shape) == 4:  # (batch, height, width, channels)
            batch_size, height, width, channels = y.shape

            # Check channel compatibility
            if channels != self.num_channels:
                raise ValueError(f"Input has {channels} channels, expected {self.num_channels}")

            # Reshape for matrix multiplication
            y_reshaped = jnp.reshape(y, (batch_size * height * width, channels))

            # Apply inverse: x = y @ W^(-1)
            x_reshaped = y_reshaped @ W_inv

            # Reshape back
            x = jnp.reshape(x_reshaped, (batch_size, height, width, channels))

            # Log determinant: -|det W|^(height*width)
            log_det_W = -jnp.linalg.slogdet(self.weight)[1]
            log_det = height * width * log_det_W
            log_det = jnp.full((batch_size,), log_det)

        elif len(y.shape) == 2:  # (batch, features)
            batch_size, features = y.shape

            # Check feature compatibility
            if features != self.num_channels:
                raise ValueError(f"Input has {features} features, expected {self.num_channels}")

            # Apply inverse transformation: x = y @ W^(-1)
            x = y @ W_inv

            # Log determinant
            log_det_W = -jnp.linalg.slogdet(self.weight)[1]
            log_det = jnp.full((batch_size,), log_det_W)
        else:
            raise ValueError(f"Unsupported input shape: {y.shape}")

        return x, log_det


class AffineCouplingLayer(FlowLayer):
    """Affine coupling layer for Glow with an eagerly built convolutional subnetwork.

    Splits channels in half, applies a spatial-size-independent stack of 2D
    convolutions (alternating 3x3 and 1x1 kernels, per Kingma & Dhariwal 2018)
    to the first half, and scales/translates the second half. All parameters are
    created eagerly in ``__init__`` so the module ``GraphDef`` is invariant
    across calls and compatible with ``nnx.eval_shape``, ``nnx.jit``, and
    ``nnx.grad``.
    """

    def __init__(
        self,
        num_channels: int,
        hidden_dims: list[int] | None = None,
        *,
        activation: str = "relu",
        rngs: nnx.Rngs | None = None,
    ):
        """Initialize affine coupling layer and build its convolutional subnetwork eagerly.

        Args:
            num_channels: Number of channels in the input (must be >= 2).
            hidden_dims: Hidden channel widths for convolutional layers.
            activation: Activation function name for hidden convolutional layers.
            rngs: Optional random number generators.

        Raises:
            ValueError: If ``num_channels < 2``.
        """
        if num_channels < 2:
            raise ValueError(f"num_channels must be at least 2, got {num_channels}")
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.key(0))
        super().__init__(rngs=rngs)

        if hidden_dims is None:
            hidden_dims = [512, 512]

        self.num_channels = num_channels
        self.hidden_dims = list(hidden_dims)
        self.activation_fn = get_activation_function(activation)
        self.split_idx = num_channels // 2
        out_channels = self.num_channels - self.split_idx

        layers: list[nnx.Conv] = []
        current_channels = self.split_idx
        for idx, h_dim in enumerate(self.hidden_dims):
            kernel_size = (3, 3) if idx % 2 == 0 else (1, 1)
            layers.append(
                nnx.Conv(
                    in_features=current_channels,
                    out_features=h_dim,
                    kernel_size=kernel_size,
                    padding="SAME",
                    rngs=rngs,
                )
            )
            current_channels = h_dim
        self.nn_layers = nnx.List(layers)
        # Kingma & Dhariwal (2018), section 3.3 ("Zero initialization"): zero-initializing
        # the final convolution makes every coupling layer start as an exact identity.
        self.nn_output = nnx.Conv(
            in_features=current_channels,
            out_features=out_channels * 2,
            kernel_size=(3, 3),
            padding="SAME",
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )

    def _scale_and_translate(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Compute scale and translation factors from the first half of channels.

        Args:
            x: Input tensor of shape ``(B, H, W, C)`` or ``(B, C)``.

        Returns:
            Tuple of ``(scale, translation)`` matching the second half of channels.

        Raises:
            ValueError: If ``x`` is not 2D or 4D.
        """
        out_channels = self.num_channels - self.split_idx
        if x.ndim == 4:
            h = x[:, :, :, : self.split_idx]
            for layer in self.nn_layers:
                h = self.activation_fn(layer(h))
            out = self.nn_output(h)
            s = jnp.tanh(out[:, :, :, :out_channels])
            t = out[:, :, :, out_channels:]
        elif x.ndim == 2:
            h = x[:, None, None, : self.split_idx]
            for layer in self.nn_layers:
                h = self.activation_fn(layer(h))
            out = self.nn_output(h)[:, 0, 0, :]
            s = jnp.tanh(out[:, :out_channels])
            t = out[:, out_channels:]
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        return s, t

    def forward(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Forward transformation.

        Args:
            x: Input tensor
            rngs: Optional random number generators

        Returns:
            Tuple of (transformed_x, log_det_jacobian)
        """
        del rngs
        if len(x.shape) == 4:  # (batch, height, width, channels)
            # Split input
            x_a = x[:, :, :, : self.split_idx]
            x_b = x[:, :, :, self.split_idx :]

            # Get scale and translation
            s, t = self._scale_and_translate(x)

            # Apply affine transformation to second part
            y_b = x_b * jnp.exp(s) + t
            y_a = x_a  # First part unchanged

            # Concatenate
            y = jnp.concatenate([y_a, y_b], axis=3)

            # Log determinant
            log_det = jnp.sum(s, axis=(1, 2, 3))

        elif len(x.shape) == 2:  # (batch, features)
            # Split input
            x_a = x[:, : self.split_idx]
            x_b = x[:, self.split_idx :]

            # Get scale and translation
            s, t = self._scale_and_translate(x)

            # Apply affine transformation to second part
            y_b = x_b * jnp.exp(s) + t
            y_a = x_a  # First part unchanged

            # Concatenate
            y = jnp.concatenate([y_a, y_b], axis=1)

            # Log determinant
            log_det = jnp.sum(s, axis=1)
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        return y, log_det

    def inverse(self, y: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Inverse transformation.

        Args:
            y: Input tensor
            rngs: Optional random number generators

        Returns:
            Tuple of (transformed_y, log_det_jacobian)
        """
        del rngs
        if len(y.shape) == 4:  # (batch, height, width, channels)
            # Split input
            y_a = y[:, :, :, : self.split_idx]
            y_b = y[:, :, :, self.split_idx :]

            # Get scale and translation based on first part
            s, t = self._scale_and_translate(y)

            # Apply inverse transformation to second part
            x_b = (y_b - t) * jnp.exp(-s)
            x_a = y_a  # First part unchanged

            # Concatenate
            x = jnp.concatenate([x_a, x_b], axis=3)

            # Log determinant
            log_det = -jnp.sum(s, axis=(1, 2, 3))

        elif len(y.shape) == 2:  # (batch, features)
            # Split input
            y_a = y[:, : self.split_idx]
            y_b = y[:, self.split_idx :]

            # Get scale and translation based on first part
            s, t = self._scale_and_translate(y)

            # Apply inverse transformation to second part
            x_b = (y_b - t) * jnp.exp(-s)
            x_a = y_a  # First part unchanged

            # Concatenate
            x = jnp.concatenate([x_a, x_b], axis=1)

            # Log determinant
            log_det = -jnp.sum(s, axis=1)
        else:
            raise ValueError(f"Unsupported input shape: {y.shape}")

        return x, log_det


class GlowBlock(FlowLayer):
    """Glow building block consisting of ActNorm, 1x1 Conv, and Coupling."""

    def __init__(
        self,
        num_channels: int,
        hidden_dims: list[int] | None = None,
        *,
        activation: str = "relu",
        rngs: nnx.Rngs | None = None,
    ):
        """Initialize GlowBlock.

        Args:
            num_channels: Number of channels in the input
            hidden_dims: Hidden dimensions for coupling layer
            activation: Activation function name for coupling subnetwork
            rngs: Optional random number generators
        """
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.key(0))
        super().__init__(rngs=rngs)

        if hidden_dims is None:
            hidden_dims = [512, 512]

        self.num_channels = num_channels

        # Create sub-layers
        self.actnorm = ActNormLayer(num_channels, rngs=rngs)
        self.conv1x1 = InvertibleConv1x1(num_channels, rngs=rngs)
        self.coupling = AffineCouplingLayer(
            num_channels, hidden_dims, activation=activation, rngs=rngs
        )

    def initialize_from_data(self, x: jax.Array, *, eps: float = 1e-6) -> jax.Array:
        """Initialize the block's ActNorm layer from ``x`` and return the block output.

        Args:
            x: Representative input batch of shape ``(B, H, W, C)`` or ``(B, C)``.
            eps: Lower floor on ActNorm standard deviation.

        Returns:
            Block output ``y`` to pass to the next block's data-dependent initialization.
        """
        self.actnorm.initialize_from_data(x, eps=eps)
        y, _ = self.forward(x)
        return y

    def forward(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Forward transformation.

        Args:
            x: Input tensor
            rngs: Optional random number generators

        Returns:
            Tuple of (transformed_x, log_det_jacobian)
        """
        if x.shape[-1] != self.num_channels:
            raise ValueError(f"Input has {x.shape[-1]} channels, expected {self.num_channels}")

        # Apply transformations in sequence
        y, log_det1 = self.actnorm.forward(x, rngs=rngs)
        y, log_det2 = self.conv1x1.forward(y, rngs=rngs)
        y, log_det3 = self.coupling.forward(y, rngs=rngs)

        # Total log determinant
        log_det = log_det1 + log_det2 + log_det3

        return y, log_det

    def inverse(self, y: jax.Array, *, rngs: nnx.Rngs | None = None) -> tuple[jax.Array, jax.Array]:
        """Inverse transformation.

        Args:
            y: Input tensor
            rngs: Optional random number generators

        Returns:
            Tuple of (transformed_y, log_det_jacobian)
        """
        if y.shape[-1] != self.num_channels:
            raise ValueError(f"Input has {y.shape[-1]} channels, expected {self.num_channels}")

        # Apply inverse transformations in reverse order
        x, log_det3 = self.coupling.inverse(y, rngs=rngs)
        x, log_det2 = self.conv1x1.inverse(x, rngs=rngs)
        x, log_det1 = self.actnorm.inverse(x, rngs=rngs)

        # Total log determinant
        log_det = log_det1 + log_det2 + log_det3

        return x, log_det


class Glow(NormalizingFlow):
    """Single-scale Glow image flow baseline."""

    def __init__(self, config: GlowConfig, *, rngs: nnx.Rngs | None = None):
        """Initialize Glow model.

        Args:
            config: Glow configuration.
            rngs: Optional random number generators.

        Raises:
            TypeError: If config is not a GlowConfig
        """
        if not isinstance(config, GlowConfig):
            raise TypeError(f"config must be GlowConfig, got {type(config).__name__}")

        # Ensure we have valid rngs for the base class
        if rngs is None:
            rngs = nnx.Rngs(params=jax.random.key(0))

        super().__init__(config, rngs=rngs)

        # Extract configuration from GlowConfig
        self.image_shape = config.image_shape
        self.blocks_per_scale = config.blocks_per_scale
        self.hidden_dims = list(config.coupling_network.hidden_dims)
        self.coupling_activation = config.coupling_network.activation

        # Determine number of channels from image_shape
        self.channels = self.image_shape[-1]

        # Initialize flow layers
        self._init_flow_layers(rngs=rngs)

    def _init_flow_layers(self, *, rngs: nnx.Rngs | None = None):
        """Initialize the retained single-scale Glow block stack.

        Args:
            rngs: Optional random number generators
        """
        self.flow_layers = nnx.List([])

        for block_idx in range(self.blocks_per_scale):
            layer_rngs = None
            if rngs is not None:
                layer_key = jax.random.fold_in(rngs.params(), block_idx)
                layer_rngs = nnx.Rngs(params=layer_key)

            block = GlowBlock(
                num_channels=self.channels,
                hidden_dims=self.hidden_dims,
                activation=self.coupling_activation,
                rngs=layer_rngs,
            )
            self.flow_layers.append(block)

    def initialize_from_data(self, x: jax.Array, *, eps: float = 1e-6) -> None:
        """Sequentially initialize every GlowBlock's ActNorm layer from ``x``.

        Args:
            x: Representative training batch matching ``(batch, *image_shape)``.
            eps: Lower floor on ActNorm standard deviation.
        """
        h = x
        for block in self.flow_layers:
            if isinstance(block, GlowBlock):
                h = block.initialize_from_data(h, eps=eps)
            else:
                h, _ = block.forward(h)

    def generate(self, n_samples: int = 1, *, rngs: nnx.Rngs) -> jax.Array:
        """Generate samples from the Glow model.

        Args:
            n_samples: Number of samples to generate
            rngs: Call-time random number generators

        Returns:
            Generated samples
        """
        # Get sampling key
        sample_key = self._get_sampling_key(rngs)

        # Sample from base distribution
        if hasattr(self, "image_shape"):
            latent_shape = (n_samples, *self.image_shape)
            z = jax.random.normal(sample_key, shape=latent_shape)
        else:
            z = self.sample_fn(sample_key, n_samples)

        # Transform through inverse flow
        x, _ = self.inverse(z, rngs=rngs)

        return x

    def sample(self, n_samples: int = 1, *, rngs: nnx.Rngs) -> jax.Array:
        """Sample from the Glow model (alias for generate).

        Args:
            n_samples: Number of samples to generate
            rngs: Call-time random number generators

        Returns:
            Generated samples
        """
        return self.generate(n_samples, rngs=rngs)
