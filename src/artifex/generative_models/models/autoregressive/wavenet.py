"""WaveNet implementation for autoregressive sequence generation."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike

from artifex.generative_models.core.configuration.autoregressive_config import WaveNetConfig
from artifex.generative_models.core.layers import Conv1DResidualBlock
from artifex.generative_models.core.layers._utils import get_activation_function
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.tokens import decode_tokens_cached
from artifex.generative_models.models.autoregressive.base import AutoregressiveModel


WaveNetCache = tuple[jax.Array, tuple[jax.Array, ...], jax.Array]


def _step_causal_conv_queue(
    x_t: jax.Array,
    buf: jax.Array,
    step: jax.Array,
    *,
    kernel_size: int,
    dilation: int,
) -> tuple[jax.Array, jax.Array]:
    """Read dilated causal taps from a circular queue and enqueue ``x_t`` (Paine et al. 2016)."""
    buf_len = (kernel_size - 1) * dilation
    if buf_len == 0:
        return x_t[:, None, :], buf
    offsets = jnp.arange(kernel_size - 1, dtype=jnp.int32) * jnp.asarray(dilation, dtype=jnp.int32)
    tap_indices = (step + offsets) % jnp.asarray(buf_len, dtype=jnp.int32)
    delayed = buf[:, tap_indices, :]
    window = jnp.concatenate([delayed, x_t[:, None, :]], axis=1)
    write_idx = step % jnp.asarray(buf_len, dtype=jnp.int32)
    return window, buf.at[:, write_idx, :].set(x_t)


def _apply_conv_window(window: jax.Array, conv: nnx.Conv) -> jax.Array:
    """Apply a 1D ``nnx.Conv`` kernel (and optional bias) to a single-step tap window."""
    out = jnp.einsum("bki,kio->bo", window, conv.kernel[...])
    if conv.bias is not None:
        out = out + conv.bias[...]
    return out


def _apply_pointwise_conv(x_t: jax.Array, conv: nnx.Conv) -> jax.Array:
    """Apply a 1x1 ``nnx.Conv`` to a single time step ``[batch, channels]``."""
    out = jnp.einsum("bi,io->bo", x_t, conv.kernel[...][0])
    if conv.bias is not None:
        out = out + conv.bias[...]
    return out


def _tail_conv_queue(x: jax.Array, *, kernel_size: int, dilation: int) -> jax.Array:
    """Slice the last ``(kernel_size - 1) * dilation`` frames of ``x``, left-padded with zeros."""
    buf_len = (kernel_size - 1) * dilation
    if buf_len == 0:
        return jnp.zeros((x.shape[0], 0, x.shape[2]), dtype=x.dtype)
    seq_len = x.shape[1]
    if seq_len >= buf_len:
        return x[:, seq_len - buf_len :, :]
    return jnp.pad(x, ((0, 0), (buf_len - seq_len, 0), (0, 0)))


def _decode_wavenet_fast(  # noqa: PLR0913  # mirrors decode_tokens options for run_in_inference_mode
    model: "WaveNet",
    sequences: jax.Array,
    key: jax.Array,
    *,
    start: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> jax.Array:
    """Prefill in one conv pass and decode via O(1)-per-step queues (Paine et al. 2016)."""

    def _run_prefill(prompt: jax.Array) -> tuple[WaveNetCache, jax.Array]:
        logits_last, cache = model.prefill_cache(prompt)
        return cache, logits_last

    def _run_step(
        cur_cache: WaveNetCache, token_col: jax.Array, _position: jax.Array
    ) -> tuple[WaveNetCache, jax.Array]:
        logits_t, next_cache = model.decode_step(token_col[:, 0], cur_cache)
        return next_cache, logits_t

    return decode_tokens_cached(
        _run_prefill,
        _run_step,
        sequences,
        start,
        key,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )


class CausalConv1D(nnx.Module):
    """Causal 1D convolution that ensures no future information leakage."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kernel_size: int,
        dilation: int = 1,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize causal convolution.

        Args:
            in_features: Number of input channels
            out_features: Number of output channels
            kernel_size: Size of the convolution kernel
            dilation: Dilation factor
            rngs: Random number generators
        """
        super().__init__()

        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation

        self.conv = nnx.Conv(
            in_features=in_features,
            out_features=out_features,
            kernel_size=(kernel_size,),
            strides=(1,),
            padding="CAUSAL",
            kernel_dilation=dilation,
            feature_group_count=1,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        """Apply causal convolution.

        Args:
            x: Input tensor [batch, length, channels]
            **kwargs: Additional keyword arguments

        Returns:
            Output tensor with causal padding applied
        """
        return self.conv(x)


class GatedActivationUnit(nnx.Module):
    """Gated activation unit as used in WaveNet."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize gated activation unit.

        Args:
            channels: Number of channels
            kernel_size: Convolution kernel size
            dilation: Dilation factor
            rngs: Random number generators
        """
        super().__init__()

        self.tanh_conv = CausalConv1D(
            in_features=channels,
            out_features=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            rngs=rngs,
        )

        self.sigmoid_conv = CausalConv1D(
            in_features=channels,
            out_features=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        """Apply gated activation.

        Args:
            x: Input tensor
            **kwargs: Additional keyword arguments

        Returns:
            Output with gated activation applied
        """
        tanh_out = jnp.tanh(self.tanh_conv(x))
        sigmoid_out = nnx.sigmoid(self.sigmoid_conv(x))
        return tanh_out * sigmoid_out


def _without_padding(hidden: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Zero the hidden states [batch, length, channels] of padded positions."""
    return hidden if mask is None else hidden * mask[..., None].astype(hidden.dtype)


class WaveNet(AutoregressiveModel):
    """WaveNet model for autoregressive sequence generation.

    Uses dilated convolutions to capture long-range dependencies
    while maintaining the autoregressive property.

    This model follows the config-based signature pattern:
    __init__(self, config: WaveNetConfig, *, rngs: nnx.Rngs)
    """

    def __init__(
        self,
        config: WaveNetConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize WaveNet model from config.

        Args:
            config: WaveNet configuration dataclass
            rngs: Random number generators
        """
        super().__init__(
            vocab_size=config.vocab_size,
            sequence_length=config.sequence_length,
            rngs=rngs,
        )

        # Store config
        self.config = config

        # Extract parameters from config
        self.residual_channels = config.residual_channels
        self.skip_channels = config.skip_channels
        self.num_blocks = config.num_blocks
        self.num_layers = config.layers_per_block
        self.kernel_size = config.kernel_size
        self.dilation_base = config.dilation_base
        self.use_gated_activation = config.use_gated_activation
        self.activation_fn = get_activation_function(config.activation)

        # Input embedding
        self.input_embedding = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=self.residual_channels,
            rngs=rngs,
        )

        # Initial causal convolution
        self.initial_conv = CausalConv1D(
            in_features=self.residual_channels,
            out_features=self.residual_channels,
            kernel_size=self.kernel_size,
            rngs=rngs,
        )

        # Applied to the input of each residual block
        self.dropout = nnx.Dropout(rate=config.dropout_rate)

        # Residual blocks with increasing dilation
        self.residual_blocks = nnx.List([])
        for block in range(self.num_blocks):
            for layer in range(self.num_layers):
                dilation = self.dilation_base**layer

                residual_block = Conv1DResidualBlock(
                    residual_channels=self.residual_channels,
                    skip_channels=self.skip_channels,
                    kernel_size=self.kernel_size,
                    dilation=dilation,
                    use_gated_activation=self.use_gated_activation,
                    rngs=rngs,
                )
                self.residual_blocks.append(residual_block)

        # Post-processing layers
        self.post_conv1 = nnx.Conv(
            in_features=self.skip_channels,
            out_features=self.skip_channels,
            kernel_size=(1,),
            rngs=rngs,
        )

        self.post_conv2 = nnx.Conv(
            in_features=self.skip_channels,
            out_features=config.vocab_size,
            kernel_size=(1,),
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        mask: jax.Array | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass through WaveNet.

        A padded position is a zero in every hidden layer, as the positions before the start
        of the sequence are, so padding on the left changes no prediction.

        Args:
            x: Input sequences [batch, length]
            rngs: Dropout keys, required to train with dropout
            mask: Boolean padding mask [batch, length], True for a real token
            **kwargs: Additional keyword arguments

        Returns:
            dictionary containing logits and intermediate outputs
        """
        outputs = self.get_intermediate_outputs(x, rngs=rngs, mask=mask)
        return {
            "logits": outputs["logits"],
            "skip_connections": outputs["skip_outputs"],
            "embedded": outputs["embedded"],
        }

    def init_cache(self, batch_size: int, dtype: DTypeLike = jnp.float32) -> WaveNetCache:
        """Allocate zero-initialized per-layer causal convolution queues (Paine et al. 2016).

        Args:
            batch_size: Number of sequences decoded in parallel.
            dtype: Floating-point dtype of the queued activations.

        Returns:
            Tuple ``(initial_queue, block_queues, step)`` for :meth:`decode_step`.
        """
        init_len = (self.initial_conv.kernel_size - 1) * self.initial_conv.dilation
        init_buf = jnp.zeros((batch_size, init_len, self.residual_channels), dtype=dtype)
        block_bufs = tuple(
            jnp.zeros(
                (batch_size, (block.kernel_size - 1) * block.dilation, self.residual_channels),
                dtype=dtype,
            )
            for block in self.residual_blocks
        )
        return (init_buf, block_bufs, jnp.asarray(0, dtype=jnp.int32))

    def prefill_cache(self, prompt: jax.Array) -> tuple[jax.Array, WaveNetCache]:
        """Run one parallel causal-conv pass over ``prompt`` and fill per-layer queues.

        Each layer's queue holds its last ``(kernel_size - 1) * dilation`` inputs (left-padded
        with zeros when ``prompt`` is shorter than the queue) with write offset ``0``, and only
        the final prompt position's skip sum is projected to vocabulary logits. For full
        sequence generation, :meth:`generate_fast` compiles prefill and autoregressive decoding
        as one program and is the fast path.

        Args:
            prompt: Prompt token ids of shape ``[batch, prompt_len]`` with ``prompt_len >= 1``.

        Returns:
            Tuple ``(last_logits, cache)`` with ``last_logits`` of shape ``[batch, vocab_size]``.

        Raises:
            ValueError: If ``prompt`` is empty.
        """
        if prompt.shape[1] < 1:
            raise ValueError("prefill_cache requires at least one prompt token")
        embedded = self.input_embedding(prompt)
        init_buf = _tail_conv_queue(
            embedded,
            kernel_size=self.initial_conv.kernel_size,
            dilation=self.initial_conv.dilation,
        )
        residual = self.initial_conv(embedded)

        block_bufs: list[jax.Array] = []
        last_skips: list[jax.Array] = []
        for block in self.residual_blocks:
            block_bufs.append(
                _tail_conv_queue(
                    residual,
                    kernel_size=block.kernel_size,
                    dilation=block.dilation,
                )
            )
            residual, skip = block(residual)
            last_skips.append(skip[:, -1, :])

        skip_sum = jnp.sum(jnp.stack(last_skips, axis=0), axis=0)
        post1 = _apply_pointwise_conv(self.activation_fn(skip_sum), self.post_conv1)
        logits = _apply_pointwise_conv(self.activation_fn(post1), self.post_conv2)
        cache: WaveNetCache = (init_buf, tuple(block_bufs), jnp.asarray(0, dtype=jnp.int32))
        return logits, cache

    def decode_step(self, token: jax.Array, cache: WaveNetCache) -> tuple[jax.Array, WaveNetCache]:
        """Advance all dilated convolution queues by one token and return next-token logits.

        For full sequence generation, :meth:`generate_fast` compiles prefill and autoregressive
        decoding as one program and is the fast path.

        Args:
            token: Token ids for the current time step, shape ``[batch]``.
            cache: Queue state returned by :meth:`init_cache` or the previous step.

        Returns:
            Tuple ``(logits, next_cache)`` with ``logits`` of shape ``[batch, vocab_size]``.
        """
        init_buf, block_bufs, step = cache
        embedded = self.input_embedding(token)
        init_win, next_init_buf = _step_causal_conv_queue(
            embedded,
            init_buf,
            step,
            kernel_size=self.initial_conv.kernel_size,
            dilation=self.initial_conv.dilation,
        )
        residual = _apply_conv_window(init_win, self.initial_conv.conv)

        next_block_bufs: list[jax.Array] = []
        skip_outputs: list[jax.Array] = []
        for block, buf in zip(self.residual_blocks, block_bufs, strict=True):
            win, next_buf = _step_causal_conv_queue(
                residual,
                buf,
                step,
                kernel_size=block.kernel_size,
                dilation=block.dilation,
            )
            next_block_bufs.append(next_buf)
            if block.use_gated_activation:
                activated = jnp.tanh(_apply_conv_window(win, block.tanh_conv)) * nnx.sigmoid(
                    _apply_conv_window(win, block.sigmoid_conv)
                )
            else:
                activated = nnx.relu(_apply_conv_window(win, block.conv))
            residual = residual + _apply_pointwise_conv(activated, block.residual_conv)
            skip_outputs.append(_apply_pointwise_conv(activated, block.skip_conv))

        skip_sum = jnp.sum(jnp.stack(skip_outputs, axis=0), axis=0)
        post1 = _apply_pointwise_conv(self.activation_fn(skip_sum), self.post_conv1)
        logits = _apply_pointwise_conv(self.activation_fn(post1), self.post_conv2)
        next_step = step + jnp.asarray(1, dtype=jnp.int32)
        return logits, (next_init_buf, tuple(next_block_bufs), next_step)

    def generate_fast(  # noqa: PLR0913  # matches AutoregressiveModel.generate sampling options
        self,
        n_samples: int = 1,
        max_length: int | None = None,
        *,
        rngs: nnx.Rngs,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        prompt: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Fast O(L) autoregressive generation using per-layer causal convolution queues.

        Implements the queue-based incremental generation algorithm of Paine et al. 2016
        ("Fast Wavenet Generation Algorithm", arXiv:1611.09482) inside ``jax.lax.scan``.

        Args:
            n_samples: Number of samples to generate.
            max_length: Maximum generation length (defaults to ``self.sequence_length``).
            rngs: Call-time random number generators.
            temperature: Sampling temperature.
            top_k: Optional top-k sampling limit.
            top_p: Optional nucleus (top-p) sampling threshold.
            prompt: Optional prefix tokens ``[prompt_len]`` or ``[batch, prompt_len]``.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Generated sequences of shape ``[n_samples, max_length]``.
        """
        del kwargs
        key = self._get_rng_key(rngs, self.rng_collection)
        sequences, prompt_len = self._prepare_sequences(n_samples, prompt, max_length)
        return run_in_inference_mode(
            _decode_wavenet_fast,
            self,
            sequences,
            key,
            start=prompt_len,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def compute_receptive_field(self) -> int:
        """Compute the receptive field of the model.

        Returns:
            Size of the receptive field
        """
        return self.config.receptive_field

    def loss_fn(
        self,
        batch: Any,
        model_outputs: dict[str, Any],
        *,
        rngs: nnx.Rngs | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Compute loss for WaveNet.

        Args:
            batch: Input batch
            model_outputs: Model outputs
            rngs: Random number generators
            **kwargs: Additional keyword arguments

        Returns:
            Dictionary containing canonical loss terms.
        """
        losses = super().loss_fn(batch, model_outputs, rngs=rngs, **kwargs)
        return {**losses, "receptive_field": self.compute_receptive_field()}

    def get_intermediate_outputs(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
        mask: jax.Array | None = None,
    ) -> dict[str, Any]:
        """Run the model and return the activations of every layer.

        Args:
            x: Input sequences [batch, length]
            rngs: Dropout keys, required to train with dropout
            mask: Boolean padding mask [batch, length], True for a real token

        Returns:
            dictionary with intermediate activations
        """
        embedded = self.input_embedding(x)  # [batch, length, residual_channels]
        residual = self.initial_conv(_without_padding(embedded, mask))

        residual_outputs = [residual]
        skip_outputs = []
        for block in self.residual_blocks:
            residual, skip = block(_without_padding(self.dropout(residual, rngs=rngs), mask))
            residual_outputs.append(residual)
            skip_outputs.append(skip)

        skip_sum = jnp.sum(jnp.stack(skip_outputs, axis=0), axis=0)
        post1 = self.post_conv1(self.activation_fn(skip_sum))
        post2 = self.activation_fn(post1)

        return {
            "embedded": embedded,
            "residual_outputs": residual_outputs,
            "skip_outputs": skip_outputs,
            "skip_sum": skip_sum,
            "post1": post1,
            "post2": post2,
            "logits": self.post_conv2(post2),
        }

    def conditional_generate(
        self,
        conditioning: jax.Array,
        n_samples: int = 1,
        max_new_tokens: int = 100,
        *,
        rngs: nnx.Rngs,
        temperature: float = 1.0,
        **kwargs,
    ) -> jax.Array:
        """Generate sequences conditioned on a prefix.

        Args:
            conditioning: Conditioning sequence [conditioning_length]
            n_samples: Number of samples to generate
            max_new_tokens: Maximum number of new tokens to generate
            rngs: Call-time random number generators
            temperature: Sampling temperature
            **kwargs: Additional keyword arguments

        Returns:
            Generated sequences [n_samples, total_length]
        """
        conditioning_length = len(conditioning)
        total_length = conditioning_length + max_new_tokens

        # Initialize sequences with conditioning
        sequences = jnp.zeros((n_samples, total_length), dtype=jnp.int32)
        sequences = sequences.at[:, :conditioning_length].set(
            jnp.tile(conditioning[None, :], (n_samples, 1))
        )

        return self._continue(
            sequences, conditioning_length, rngs=rngs, temperature=temperature, **kwargs
        )
