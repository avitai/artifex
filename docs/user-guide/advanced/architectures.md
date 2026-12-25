# Custom Architectures

Build custom model architectures using Flax NNX in Artifex. This guide covers advanced architectural patterns, custom layers, and integration with Artifex's training and evaluation systems.

<div class="grid cards" markdown>

- :material-cube-outline:{ .lg .middle } **Custom Layers**

    ---

    Create custom neural network layers with Flax NNX

    [:octicons-arrow-right-24: Learn more](#custom-layers)

- :material-vector-polygon:{ .lg .middle } **Custom Models**

    ---

    Build complete custom generative models

    [:octicons-arrow-right-24: Learn more](#custom-models)

- :material-connection:{ .lg .middle } **Architecture Patterns**

    ---

    Common architectural patterns and best practices

    [:octicons-arrow-right-24: Learn more](#architecture-patterns)

- :material-puzzle:{ .lg .middle } **Integration**

    ---

    Integrate custom models with Artifex's systems

    [:octicons-arrow-right-24: Learn more](#artifex-integration)

</div>

## Overview

Artifex provides flexibility to create custom architectures while maintaining compatibility with the training, evaluation, and deployment infrastructure.

### Why Custom Architectures?

Build custom architectures when:

- **Research**: Implementing novel architectural ideas
- **Domain-Specific**: Specialized requirements (proteins, molecules, etc.)
- **Optimization**: Custom operations for performance
- **Experimentation**: Rapid prototyping of new ideas

## Custom Layers

Create custom neural network layers using Flax NNX.

### Basic Custom Layer

```python
import jax
import jax.numpy as jnp
from flax import nnx

class CustomLinear(nnx.Module):
    """Custom linear layer with additional features."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        weight_init: callable = nnx.initializers.lecun_normal(),
        bias_init: callable = nnx.initializers.zeros_init(),
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.float32,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias

        # Initialize weight
        self.weight = nnx.Param(
            weight_init(rngs.params(), (in_features, out_features), dtype)
        )

        # Initialize bias if needed
        if use_bias:
            self.bias = nnx.Param(
                bias_init(rngs.params(), (out_features,), dtype)
            )
        else:
            self.bias = None

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass.

        Args:
            x: Input tensor (..., in_features)

        Returns:
            Output tensor (..., out_features)
        """
        # Matrix multiplication
        output = x @ self.weight[...]

        # Add bias
        if self.use_bias:
            output = output + self.bias[...]

        return output


# Usage
layer = CustomLinear(
    in_features=784,
    out_features=256,
    rngs=nnx.Rngs(0)
)

x = jnp.ones((32, 784))
output = layer(x)
print(f"Output shape: {output.shape}")  # (32, 256)
```

### Advanced Custom Layer with Regularization

```python
class RegularizedLinear(nnx.Module):
    """Linear layer with built-in regularization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dropout_rate: float = 0.0,
        weight_decay: float = 0.0,
        spectral_norm: bool = False,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.weight_decay = weight_decay
        self.spectral_norm = spectral_norm

        # Weight initialization
        self.weight = nnx.Param(
            nnx.initializers.lecun_normal()(
                rngs.params(),
                (in_features, out_features)
            )
        )

        self.bias = nnx.Param(jnp.zeros(out_features))

        # Dropout holds no key: it takes one at call time. A rate of 0 passes its input through.
        self.dropout = nnx.Dropout(rate=dropout_rate)

    def _apply_spectral_norm(self, weight: jax.Array) -> jax.Array:
        """Apply spectral normalization to weight."""
        # Compute largest singular value
        u, s, vh = jnp.linalg.svd(weight, full_matrices=False)

        # Normalize by largest singular value
        weight_normalized = weight / s[0]

        return weight_normalized

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Forward pass with regularization.

        Args:
            x: Input tensor
            rngs: Source of the dropout key. Needed in training mode when the rate is
                above 0; unused after ``.eval()``.

        Returns:
            Output tensor
        """
        # Get weight
        weight = self.weight[...]

        # Apply spectral normalization
        if self.spectral_norm:
            weight = self._apply_spectral_norm(weight)

        # Linear transformation
        output = x @ weight + self.bias[...]

        # Dropout follows the module's mode: on after .train(), off after .eval()
        return self.dropout(output, rngs=rngs)

    def get_regularization_loss(self) -> jax.Array:
        """Compute regularization loss for this layer."""
        if self.weight_decay > 0:
            # L2 regularization
            return self.weight_decay * jnp.sum(self.weight[...] ** 2)
        return 0.0


# Usage
layer = RegularizedLinear(
    in_features=784,
    out_features=256,
    dropout_rate=0.1,
    weight_decay=1e-4,
    spectral_norm=True,
    rngs=nnx.Rngs(0)
)

# Forward pass in training mode: dropout draws its key from the stream passed here
x = jnp.ones((32, 784))
output = layer(x, rngs=nnx.Rngs(dropout=1))

# After .eval() dropout is off and no key is needed
layer.eval()
output = layer(x)

# Get regularization loss
reg_loss = layer.get_regularization_loss()
```

### Attention Layer

```python
class MultiHeadAttention(nnx.Module):
    """Multi-head attention layer."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        dropout_rate: float = 0.0,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # Q, K, V projections
        self.q_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.k_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.v_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)

        # Output projection
        self.out_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)

        # Dropout holds no key: it takes one at call time. A rate of 0 passes its input through.
        self.dropout = nnx.Dropout(rate=dropout_rate)

    def __call__(
        self,
        x: jax.Array,
        mask: jax.Array | None = None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Multi-head attention forward pass.

        Args:
            x: Input tensor (batch, seq_len, hidden_size)
            mask: Optional attention mask (batch, seq_len, seq_len)
            rngs: Source of the dropout key. Needed in training mode when the rate is
                above 0; unused after ``.eval()``.

        Returns:
            Output tensor (batch, seq_len, hidden_size)
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)  # (batch, seq_len, hidden_size)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head attention
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim)

        # Transpose: (batch, num_heads, seq_len, head_dim)
        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        # Scaled dot-product attention
        scale = jnp.sqrt(self.head_dim)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) / scale

        # Apply mask if provided
        if mask is not None:
            # Expand mask for heads: (batch, 1, seq_len, seq_len)
            mask = mask[:, None, :, :]
            scores = jnp.where(mask, scores, -1e9)

        # Softmax
        attention_weights = nnx.softmax(scores, axis=-1)

        # Dropout follows the module's mode: on after .train(), off after .eval()
        attention_weights = self.dropout(attention_weights, rngs=rngs)

        # Attend to values
        context = jnp.einsum("bhqk,bhkd->bhqd", attention_weights, v)

        # Reshape back: (batch, seq_len, hidden_size)
        context = jnp.transpose(context, (0, 2, 1, 3))
        context = context.reshape(batch_size, seq_len, self.hidden_size)

        # Output projection
        output = self.out_proj(context)

        return output


# Usage
attention = MultiHeadAttention(
    hidden_size=512,
    num_heads=8,
    dropout_rate=0.1,
    rngs=nnx.Rngs(0)
)

x = jnp.ones((2, 10, 512))  # (batch=2, seq_len=10, hidden=512)
output = attention(x, rngs=nnx.Rngs(dropout=1))
print(f"Output shape: {output.shape}")  # (2, 10, 512)
```

### Residual Block

```python
class ResidualBlock(nnx.Module):
    """Residual block with normalization and activation."""

    def __init__(
        self,
        channels: int,
        *,
        stride: int = 1,
        downsample: bool = False,
        activation: callable = nnx.relu,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.activation = activation

        # Main path
        self.conv1 = nnx.Conv(
            in_features=channels,
            out_features=channels,
            kernel_size=(3, 3),
            strides=(stride, stride),
            padding="SAME",
            rngs=rngs,
        )
        self.bn1 = nnx.BatchNorm(num_features=channels, rngs=rngs)

        self.conv2 = nnx.Conv(
            in_features=channels,
            out_features=channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            rngs=rngs,
        )
        self.bn2 = nnx.BatchNorm(num_features=channels, rngs=rngs)

        # Shortcut path
        if downsample:
            self.shortcut = nnx.Conv(
                in_features=channels,
                out_features=channels,
                kernel_size=(1, 1),
                strides=(stride, stride),
                padding="VALID",
                rngs=rngs,
            )
            self.shortcut_bn = nnx.BatchNorm(num_features=channels, rngs=rngs)
        else:
            self.shortcut = None

    def __call__(
        self,
        x: jax.Array,
        *,
        use_running_average: bool = False,
    ) -> jax.Array:
        """Forward pass through residual block.

        Args:
            x: Input tensor (batch, height, width, channels)
            use_running_average: Use running stats for batch norm

        Returns:
            Output tensor (batch, height, width, channels)
        """
        # Save input for residual connection
        identity = x

        # Main path
        out = self.conv1(x)
        out = self.bn1(out, use_running_average=use_running_average)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.bn2(out, use_running_average=use_running_average)

        # Shortcut path
        if self.shortcut is not None:
            identity = self.shortcut(identity)
            identity = self.shortcut_bn(
                identity,
                use_running_average=use_running_average
            )

        # Residual connection
        out = out + identity
        out = self.activation(out)

        return out


# Usage
block = ResidualBlock(
    channels=64,
    stride=2,
    downsample=True,
    rngs=nnx.Rngs(0)
)

x = jnp.ones((2, 32, 32, 64))
output = block(x, use_running_average=False)
print(f"Output shape: {output.shape}")  # (2, 16, 16, 64)
```

## Custom Models

Build complete custom generative models.

### Custom VAE Architecture

```python
import math

import jax
import jax.numpy as jnp
from flax import nnx

from artifex.generative_models.core.base import GenerativeModel


class CustomVAE(GenerativeModel):
    """Custom VAE with flexible architecture."""

    def __init__(
        self,
        input_shape: tuple,
        latent_dim: int,
        encoder_layers: list[int],
        decoder_layers: list[int],
        *,
        activation: callable = nnx.relu,
        use_batch_norm: bool = True,
        rngs: nnx.Rngs,
    ):
        super().__init__(rngs=rngs)

        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.activation = activation

        # Flatten input size
        self.input_dim = math.prod(input_shape)

        # Encoder
        self.encoder = self._build_encoder(
            encoder_layers,
            use_batch_norm,
            rngs
        )

        # Latent projections
        self.mean_layer = nnx.Linear(
            in_features=encoder_layers[-1],
            out_features=latent_dim,
            rngs=rngs,
        )
        self.logvar_layer = nnx.Linear(
            in_features=encoder_layers[-1],
            out_features=latent_dim,
            rngs=rngs,
        )

        # Decoder
        self.decoder = self._build_decoder(
            decoder_layers,
            use_batch_norm,
            rngs
        )

        # Output layer
        self.output_layer = nnx.Linear(
            in_features=decoder_layers[-1],
            out_features=self.input_dim,
            rngs=rngs,
        )

    def _build_encoder(
        self,
        layers: list[int],
        use_batch_norm: bool,
        rngs: nnx.Rngs,
    ) -> nnx.List:
        """Build encoder layers."""
        encoder_layers = nnx.List([])  # NNX tracks the modules of an nnx.List, not of a list

        # Input layer
        encoder_layers.append(nnx.Linear(self.input_dim, layers[0], rngs=rngs))
        if use_batch_norm:
            encoder_layers.append(nnx.BatchNorm(layers[0], rngs=rngs))

        # Hidden layers
        for i in range(len(layers) - 1):
            encoder_layers.append(
                nnx.Linear(layers[i], layers[i + 1], rngs=rngs)
            )
            if use_batch_norm:
                encoder_layers.append(nnx.BatchNorm(layers[i + 1], rngs=rngs))

        return encoder_layers

    def _build_decoder(
        self,
        layers: list[int],
        use_batch_norm: bool,
        rngs: nnx.Rngs,
    ) -> nnx.List:
        """Build decoder layers."""
        decoder_layers = nnx.List([])

        # Input layer (from latent)
        decoder_layers.append(nnx.Linear(self.latent_dim, layers[0], rngs=rngs))
        if use_batch_norm:
            decoder_layers.append(nnx.BatchNorm(layers[0], rngs=rngs))

        # Hidden layers
        for i in range(len(layers) - 1):
            decoder_layers.append(
                nnx.Linear(layers[i], layers[i + 1], rngs=rngs)
            )
            if use_batch_norm:
                decoder_layers.append(nnx.BatchNorm(layers[i + 1], rngs=rngs))

        return decoder_layers

    def encode(
        self,
        x: jax.Array,
        *,
        use_running_average: bool = False,
    ) -> dict[str, jax.Array]:
        """Encode input to latent distribution.

        Args:
            x: Input tensor (batch, *input_shape)
            use_running_average: Use running stats for batch norm

        Returns:
            Dictionary with 'mean' and 'log_var'
        """
        # Flatten input
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)

        # Forward through encoder
        for layer in self.encoder:
            if isinstance(layer, nnx.BatchNorm):
                x = layer(x, use_running_average=use_running_average)
            else:
                x = layer(x)
            x = self.activation(x)

        # Latent parameters
        mean = self.mean_layer(x)
        logvar = self.logvar_layer(x)

        return {"mean": mean, "log_var": logvar}

    def reparameterize(
        self,
        mean: jax.Array,
        logvar: jax.Array,
        *,
        rngs: nnx.Rngs,
    ) -> jax.Array:
        """Reparameterization trick.

        Args:
            mean: Mean of latent distribution
            logvar: Log variance of latent distribution
            rngs: Source of the sampling key

        Returns:
            Sampled latent vector
        """
        key = rngs.sample()
        std = jnp.exp(0.5 * logvar)
        eps = jax.random.normal(key, mean.shape)
        z = mean + eps * std

        return z

    def decode(
        self,
        z: jax.Array,
        *,
        use_running_average: bool = False,
    ) -> jax.Array:
        """Decode latent vector to reconstruction.

        Args:
            z: Latent vector (batch, latent_dim)
            use_running_average: Use running stats for batch norm

        Returns:
            Reconstruction (batch, *input_shape)
        """
        x = z

        # Forward through decoder
        for layer in self.decoder:
            if isinstance(layer, nnx.BatchNorm):
                x = layer(x, use_running_average=use_running_average)
            else:
                x = layer(x)
            x = self.activation(x)

        # Output layer
        x = self.output_layer(x)
        x = nnx.sigmoid(x)  # Normalize to [0, 1]

        # Reshape to input shape
        batch_size = z.shape[0]
        x = x.reshape(batch_size, *self.input_shape)

        return x

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs,
        use_running_average: bool = False,
    ) -> dict[str, jax.Array]:
        """Full forward pass (encode-reparameterize-decode).

        Args:
            x: Input tensor (batch, *input_shape)
            rngs: Source of the sampling key
            use_running_average: Use running stats for batch norm

        Returns:
            Dictionary with 'reconstructed', 'mean', 'log_var', 'latent'
        """
        # Encode
        latent_params = self.encode(x, use_running_average=use_running_average)

        # Reparameterize
        z = self.reparameterize(
            latent_params["mean"],
            latent_params["log_var"],
            rngs=rngs
        )

        # Decode
        reconstruction = self.decode(z, use_running_average=use_running_average)

        return {
            "reconstructed": reconstruction,
            "mean": latent_params["mean"],
            "log_var": latent_params["log_var"],
            "latent": z,
        }


# Create custom VAE
model = CustomVAE(
    input_shape=(28, 28, 1),  # MNIST-like
    latent_dim=20,
    encoder_layers=[512, 256, 128],
    decoder_layers=[128, 256, 512],
    use_batch_norm=True,
    rngs=nnx.Rngs(0),
)

# Forward pass
x = jnp.ones((32, 28, 28, 1))
output = model(x, rngs=nnx.Rngs(sample=1))

print(f"Reconstruction shape: {output['reconstructed'].shape}")  # (32, 28, 28, 1)
print(f"Latent shape: {output['latent'].shape}")  # (32, 20)
```

### Custom GAN with Advanced Techniques

```python
class CustomGenerator(nnx.Module):
    """Convolutional generator with self-attention over the positions of its first feature map."""

    def __init__(
        self,
        latent_dim: int,
        output_shape: tuple[int, int, int],
        hidden_dims: list[int],
        *,
        use_attention: bool = True,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        # Each hidden dimension is one upsampling by two
        height, width, channels = output_shape
        scale = 2 ** len(hidden_dims)
        if height % scale or width % scale:
            raise ValueError(f"height and width must be multiples of {scale}")
        self.base_shape = (height // scale, width // scale, hidden_dims[0])

        self.projection = nnx.Linear(latent_dim, math.prod(self.base_shape), rngs=rngs)
        self.attention = (
            MultiHeadAttention(hidden_size=hidden_dims[0], num_heads=4, rngs=rngs)
            if use_attention
            else None
        )

        out_dims = [*hidden_dims[1:], hidden_dims[-1]]
        self.upsamples = nnx.List(
            [
                nnx.ConvTranspose(
                    in_dim, out_dim, kernel_size=(4, 4), strides=(2, 2), rngs=rngs
                )
                for in_dim, out_dim in zip(hidden_dims, out_dims, strict=True)
            ]
        )
        self.norms = nnx.List([nnx.BatchNorm(out_dim, rngs=rngs) for out_dim in out_dims])
        self.output_layer = nnx.Conv(out_dims[-1], channels, kernel_size=(3, 3), rngs=rngs)

    def __call__(
        self,
        z: jax.Array,
        *,
        use_running_average: bool = False,
    ) -> jax.Array:
        """Generate samples from noise.

        Args:
            z: Noise vector (batch, latent_dim)
            use_running_average: Use running stats for batch norm

        Returns:
            Generated samples (batch, height, width, channels)
        """
        batch_size = z.shape[0]
        x = nnx.relu(self.projection(z)).reshape(batch_size, *self.base_shape)

        if self.attention is not None:
            # Every position is one element of the sequence
            positions = x.reshape(batch_size, -1, x.shape[-1])
            x = x + self.attention(positions).reshape(x.shape)

        for upsample, norm in zip(self.upsamples, self.norms, strict=True):
            x = nnx.relu(norm(upsample(x), use_running_average=use_running_average))

        return nnx.tanh(self.output_layer(x))


class CustomDiscriminator(nnx.Module):
    """Custom discriminator with spectral normalization."""

    def __init__(
        self,
        input_shape: tuple,
        hidden_dims: list[int],
        *,
        spectral_norm: bool = True,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.input_shape = input_shape
        self.spectral_norm = spectral_norm

        input_dim = math.prod(input_shape)

        # Build discriminator network
        self.layers = nnx.List([])

        # Input layer
        if spectral_norm:
            self.layers.append(
                RegularizedLinear(
                    input_dim,
                    hidden_dims[0],
                    spectral_norm=True,
                    rngs=rngs,
                )
            )
        else:
            self.layers.append(nnx.Linear(input_dim, hidden_dims[0], rngs=rngs))

        # Hidden layers
        for i in range(len(hidden_dims) - 1):
            if spectral_norm:
                self.layers.append(
                    RegularizedLinear(
                        hidden_dims[i],
                        hidden_dims[i + 1],
                        spectral_norm=True,
                        rngs=rngs,
                    )
                )
            else:
                self.layers.append(
                    nnx.Linear(hidden_dims[i], hidden_dims[i + 1], rngs=rngs)
                )

        # Output layer (binary classification)
        if spectral_norm:
            self.output_layer = RegularizedLinear(
                hidden_dims[-1], 1,
                spectral_norm=True,
                rngs=rngs,
            )
        else:
            self.output_layer = nnx.Linear(hidden_dims[-1], 1, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Discriminate real vs fake samples.

        Args:
            x: Input samples (batch, *input_shape)

        Returns:
            Logits (batch, 1)
        """
        # Flatten input
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)

        # Forward through layers
        for layer in self.layers:
            x = layer(x)
            x = nnx.leaky_relu(x, negative_slope=0.2)

        # Output layer (no activation, return logits)
        logits = self.output_layer(x)

        return logits


# Create custom GAN
generator = CustomGenerator(
    latent_dim=100,
    output_shape=(28, 28, 1),
    hidden_dims=[128, 64],
    use_attention=True,
    rngs=nnx.Rngs(0),
)

discriminator = CustomDiscriminator(
    input_shape=(28, 28, 1),
    hidden_dims=[1024, 512, 256],
    spectral_norm=True,
    rngs=nnx.Rngs(1),
)

# Generate samples
z = jax.random.normal(jax.random.key(0), (32, 100))
fake_samples = generator(z)
print(f"Generated shape: {fake_samples.shape}")  # (32, 28, 28, 1)

# Discriminate
real_samples = jnp.ones((32, 28, 28, 1))
real_logits = discriminator(real_samples)
fake_logits = discriminator(fake_samples)
print(f"Real logits shape: {real_logits.shape}")  # (32, 1)
```

## Architecture Patterns

Common architectural patterns and best practices.

### Residual Connections

```python
class ResidualNetwork(nnx.Module):
    """Network with residual connections."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_blocks: int,
        *,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        # Input projection
        self.input_proj = nnx.Linear(input_dim, hidden_dim, rngs=rngs)

        # Residual blocks
        self.blocks = nnx.List(
            [self._create_residual_block(hidden_dim, rngs) for _ in range(num_blocks)]
        )

        # Output projection
        self.output_proj = nnx.Linear(hidden_dim, input_dim, rngs=rngs)

    def _create_residual_block(
        self,
        hidden_dim: int,
        rngs: nnx.Rngs,
    ) -> nnx.List:
        """Create a single residual block."""
        return nnx.List(
            [
                nnx.Linear(hidden_dim, hidden_dim, rngs=rngs),
                nnx.LayerNorm(hidden_dim, rngs=rngs),
                nnx.Linear(hidden_dim, hidden_dim, rngs=rngs),
                nnx.LayerNorm(hidden_dim, rngs=rngs),
            ]
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass with residual connections."""
        # Input projection
        x = self.input_proj(x)

        # Residual blocks
        for block_layers in self.blocks:
            residual = x

            # Forward through block layers
            x = block_layers[0](x)  # Linear
            x = nnx.relu(x)
            x = block_layers[1](x)  # LayerNorm

            x = block_layers[2](x)  # Linear
            x = block_layers[3](x)  # LayerNorm

            # Residual connection
            x = x + residual
            x = nnx.relu(x)

        # Output projection
        x = self.output_proj(x)

        return x


# Usage
network = ResidualNetwork(input_dim=16, hidden_dim=64, num_blocks=3, rngs=nnx.Rngs(0))
print(network(jnp.ones((2, 16))).shape)  # (2, 16)
```

### Skip Connections (U-Net Style)

```python
class UNetEncoder(nnx.Module):
    """U-Net style encoder with skip connections."""

    def __init__(
        self,
        channels_list: list[int],
        *,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.convs = nnx.List([])
        self.norms = nnx.List([])

        for i in range(len(channels_list) - 1):
            in_channels = channels_list[i]
            out_channels = channels_list[i + 1]

            # Each block halves the height and width
            self.convs.append(
                nnx.Conv(
                    in_features=in_channels,
                    out_features=out_channels,
                    kernel_size=(3, 3),
                    strides=(2, 2),
                    padding="SAME",
                    rngs=rngs,
                )
            )
            self.norms.append(nnx.BatchNorm(out_channels, rngs=rngs))

    def __call__(
        self,
        x: jax.Array,
        *,
        use_running_average: bool = False,
    ) -> tuple[jax.Array, list[jax.Array]]:
        """Forward pass with skip connections.

        Args:
            x: Input tensor
            use_running_average: Use running stats for batch norm

        Returns:
            (encoded, skip_connections)
        """
        skip_connections = []

        for conv, norm in zip(self.convs, self.norms, strict=True):
            # Save for skip connection
            skip_connections.append(x)

            # Downsample
            x = norm(conv(x), use_running_average=use_running_average)
            x = nnx.relu(x)

        return x, skip_connections


class UNetDecoder(nnx.Module):
    """U-Net style decoder for the encoder built from the same ``channels_list``."""

    def __init__(
        self,
        channels_list: list[int],
        *,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.convs = nnx.List([])
        self.norms = nnx.List([])

        in_channels = channels_list[-1]
        for skip_channels in reversed(channels_list[:-1]):
            # Each block doubles the height and width
            self.convs.append(
                nnx.ConvTranspose(
                    in_features=in_channels,
                    out_features=skip_channels,
                    kernel_size=(3, 3),
                    strides=(2, 2),
                    padding="SAME",
                    rngs=rngs,
                )
            )
            self.norms.append(nnx.BatchNorm(skip_channels, rngs=rngs))

            # The next block reads this output joined with the skip connection
            in_channels = 2 * skip_channels

    def __call__(
        self,
        x: jax.Array,
        skip_connections: list[jax.Array],
        *,
        use_running_average: bool = False,
    ) -> jax.Array:
        """Forward pass with skip connections.

        Args:
            x: Encoded tensor
            skip_connections: Skip connections from encoder
            use_running_average: Use running stats for batch norm

        Returns:
            Decoded tensor, with twice the channels of the encoder's input
        """
        blocks = zip(self.convs, self.norms, reversed(skip_connections), strict=True)
        for conv, norm, skip in blocks:
            x = norm(conv(x), use_running_average=use_running_average)
            x = nnx.relu(x)
            x = jnp.concatenate([x, skip], axis=-1)

        return x


# Usage
channels_list = [3, 64, 128]
encoder = UNetEncoder(channels_list, rngs=nnx.Rngs(0))
decoder = UNetDecoder(channels_list, rngs=nnx.Rngs(1))

encoded, skips = encoder(jnp.ones((2, 32, 32, 3)))
print(encoded.shape)  # (2, 8, 8, 128)
print(decoder(encoded, skips).shape)  # (2, 32, 32, 6)
```

### Dense Connections (DenseNet Style)

```python
class DenseBlock(nnx.Module):
    """Dense block with concatenated connections."""

    def __init__(
        self,
        in_channels: int,
        growth_rate: int,
        num_layers: int,
        *,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.growth_rate = growth_rate

        self.norms = nnx.List([])
        self.convs = nnx.List([])
        for i in range(num_layers):
            layer_in_channels = in_channels + i * growth_rate

            self.norms.append(nnx.BatchNorm(layer_in_channels, rngs=rngs))
            self.convs.append(
                nnx.Conv(
                    in_features=layer_in_channels,
                    out_features=growth_rate,
                    kernel_size=(3, 3),
                    padding="SAME",
                    rngs=rngs,
                )
            )

    def __call__(
        self,
        x: jax.Array,
        *,
        use_running_average: bool = False,
    ) -> jax.Array:
        """Forward pass with dense connections.

        Args:
            x: Input tensor
            use_running_average: Use running stats for batch norm

        Returns:
            Output tensor with all features concatenated
        """
        for norm, conv in zip(self.norms, self.convs, strict=True):
            # BatchNorm + ReLU + Conv
            out = nnx.relu(norm(x, use_running_average=use_running_average))
            out = conv(out)

            # Concatenate with previous features
            x = jnp.concatenate([x, out], axis=-1)

        return x


# Usage
block = DenseBlock(in_channels=8, growth_rate=4, num_layers=3, rngs=nnx.Rngs(0))
print(block(jnp.ones((2, 16, 16, 8))).shape)  # (2, 16, 16, 20)
```

## Artifex Integration

Integrate custom models with Artifex's systems.

### Completing the GenerativeModel interface

`GenerativeModel` in `artifex.generative_models.core.base` is the base class of every Artifex
model. A subclass passes `rngs` to `super().__init__` and implements three methods:

| Method | Returns |
| --- | --- |
| `__call__(x, ...)` | A dictionary of model outputs |
| `loss_fn(batch, model_outputs, ...)` | A dictionary of loss terms, with the objective in `"total_loss"` |
| `generate(n_samples, ...)` | Generated samples |

`CustomVAE` above already has the forward pass. This subclass adds the other two, with the loss
terms Artifex's own VAEs use:

```python
from artifex.generative_models.core.losses.vae import vae_elbo_terms


class TrainableVAE(CustomVAE):
    """Custom VAE with an objective and a sampler."""

    def loss_fn(
        self,
        batch: jax.Array,
        model_outputs: dict[str, jax.Array],
        *,
        beta: float = 1.0,
    ) -> dict[str, jax.Array]:
        """Compute the reconstruction loss plus ``beta`` times the KL divergence."""
        return vae_elbo_terms(
            reconstructed=model_outputs["reconstructed"],
            targets=batch,
            mean=model_outputs["mean"],
            log_var=model_outputs["log_var"],
            beta=beta,
        )

    def generate(self, n_samples: int = 1, *, rngs: nnx.Rngs) -> jax.Array:
        """Decode draws from the standard normal prior."""
        z = jax.random.normal(rngs.sample(), (n_samples, self.latent_dim))
        return self.decode(z, use_running_average=True)
```

### Training a custom model

`Trainer` takes the objective as a function of the model, the batch, a random key for this step and
the step number. It returns the loss and the metrics to log:

```python
from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training.trainer import Trainer


def custom_vae_objective(
    model: TrainableVAE,
    batch: dict[str, jax.Array],
    rng: jax.Array,
    step: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Train with the KL term at twice its usual weight."""
    outputs = model(batch["image"], rngs=nnx.Rngs(sample=rng))
    terms = model.loss_fn(batch["image"], outputs, beta=2.0)
    return terms["total_loss"], terms


model = TrainableVAE(
    input_shape=(28, 28, 1),
    latent_dim=20,
    encoder_layers=[512, 256],
    decoder_layers=[256, 512],
    rngs=nnx.Rngs(0),
)

trainer = Trainer(
    model=model,
    training_config=TrainingConfig(
        name="custom_vae",
        optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
    ),
    rng=jax.random.key(0),
    loss_fn=custom_vae_objective,
)

train_data = {"image": jax.random.uniform(jax.random.key(0), (256, 28, 28, 1))}
trainer.train(train_data, num_epochs=2, batch_size=64)

samples = trainer.model.generate(4, rngs=nnx.Rngs(sample=0))
print(samples.shape)  # (4, 28, 28, 1)
```

`Trainer` compiles the step, so everything in the objective must be traceable. Put data loading and
logging outside it.

## Best Practices

- Keep submodules in `nnx.List` or `nnx.Dict`. Flax NNX refuses a plain list or dict of modules.
- Take the key a method draws from as an argument. A fixed fallback such as `jax.random.key(0)`
  gives the same sample at every call.
- Call `super().__init__()` in an `nnx.Module`, and `super().__init__(rngs=rngs)` in a
  `GenerativeModel`.
- Use `math.prod` for sizes computed from a shape. They are Python integers, not traced arrays.
- Write modules with Flax NNX only. Linen modules do not work with Artifex's trainers.
- Test a layer on its own, for its output shape and under `nnx.jit` and `nnx.grad`, before building
  a model from it.

## Next Steps

<div class="grid cards" markdown>

- :material-file-document-multiple:{ .lg .middle } **Advanced Examples**

    ---

    See complete examples of custom architectures in action

    [:octicons-arrow-right-24: View examples](../../tutorials/advanced/advanced-vae.md)

- :material-chart-line:{ .lg .middle } **Distributed Training**

    ---

    Scale custom models with distributed training

    [:octicons-arrow-right-24: Distributed guide](distributed.md)

- :material-ab-testing:{ .lg .middle } **Model Parallelism**

    ---

    Parallelize large custom models

    [:octicons-arrow-right-24: Parallelism guide](parallelism.md)

- :material-speedometer:{ .lg .middle } **Training Guide**

    ---

    Train custom models with Artifex's trainer

    [:octicons-arrow-right-24: Training guide](../training/training-guide.md)

</div>
