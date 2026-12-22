"""Consistency Model with EDM preconditioning, exact boundary, and multistep sampling.

Implements the boundary-conditioned consistency parameterization
``f_theta(x, sigma) = c_skip(sigma) * x + c_out(sigma) * F_theta(c_in(sigma) * x, c_noise(sigma))``
so ``f_theta(x, sigma_min) == x`` identically, paired with Improved Consistency
Training (iCT) Pseudo-Huber or L2 losses (with optional gap weighting
``1 / (sigma_next - sigma_curr)`` and per-sample reduction) and single- or
multi-step consistency sampling (Algorithm 1).

References:
    - Song et al. 2023, "Consistency Models" (ICML 2023, arXiv:2303.01469).
    - Song & Dhariwal 2024, "Improved Techniques for Training Consistency Models"
      (ICLR 2024, arXiv:2310.14189): Pseudo-Huber loss, gap weighting, and
      improved discretization schedules.
    - Karras et al. 2022, "Elucidating the Design Space of Diffusion-Based
      Generative Models" (NeurIPS 2022): EDM preconditioning (Table 1) and
      Karras sigma schedule.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Self

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import promote_dtypes

from artifex.generative_models.core.broadcasting import expand_dims_to_match
from artifex.generative_models.core.configuration.base_dataclass import ConfigDocument
from artifex.generative_models.core.configuration.projection_config import (
    CleanEstimateProjection,
    load_clean_estimate_projection,
)
from artifex.generative_models.core.configuration.validation import validate_positive_float
from artifex.generative_models.core.sampling.inference import run_in_inference_mode
from artifex.generative_models.core.sampling.projection import (
    CleanEstimateProjector,
    project_clean_estimate,
)


ConsistencyLossType = Literal["pseudo_huber", "l2"]


def _promote_sigma(sigma: Any) -> jax.Array:
    """Convert noise level ``sigma`` to a floating JAX array, refusing booleans.

    Uses ``substrax.math.promote_dtypes(arr, 0.0)`` so integer and unsigned inputs promote
    to the active default float dtype under ``jax.numpy_dtype_promotion("strict")``
    (preventing uint8 wraparound) while preserving ``float16``, ``bfloat16``, ``float32``,
    and ``float64`` unchanged.
    """
    arr = jnp.asarray(sigma)
    if jnp.issubdtype(arr.dtype, jnp.bool_):
        msg = f"sigma must be a real numeric array, got boolean dtype {arr.dtype}"
        raise TypeError(msg)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr
    return arr.astype(promote_dtypes(arr, 0.0))


def _validate_floating_dtype(dtype: Any, *, name: str = "dtype") -> jnp.dtype:
    """Resolve and verify that ``dtype`` is a floating-point JAX dtype."""
    resolved = jnp.dtype(jnp.result_type(float)) if dtype is None else jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.floating):
        msg = f"{name} must be a floating-point dtype, got {resolved}"
        raise TypeError(msg)
    return resolved


def consistency_scalings(  # noqa: DOC502  # TypeError raised by _promote_sigma
    sigma: Any,
    *,
    sigma_min: float = 0.002,
    sigma_data: float = 0.5,
) -> tuple[jax.Array, jax.Array]:
    """Compute EDM boundary-conditioned ``(c_skip, c_out)`` for consistency models.

    At ``sigma == sigma_min``, ``delta == 0`` gives ``c_skip == 1.0`` and
    ``c_out == 0.0`` exactly in IEEE-754 arithmetic.

    Args:
        sigma: Noise level array of shape ``(B,)`` (or broadcastable).
        sigma_min: Minimum noise level where ``f(x, sigma_min) = x``.
        sigma_data: Data standard deviation scale.

    Returns:
        Tuple ``(c_skip, c_out)`` matching ``sigma``'s shape in floating dtype.

    Raises:
        TypeError: If ``sigma`` has boolean dtype.
    """
    s = _promote_sigma(sigma)
    delta = s - sigma_min
    sd2 = sigma_data**2
    c_skip = sd2 / (delta**2 + sd2)
    c_out = (sigma_data * delta) / jnp.sqrt(sd2 + s**2)
    return c_skip, c_out


def consistency_preconditioning(  # noqa: DOC502  # TypeError raised by _promote_sigma
    sigma: Any,
    *,
    sigma_min: float = 0.002,
    sigma_data: float = 0.5,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute full EDM preconditioning ``(c_skip, c_out, c_in, c_noise)``.

    Follows Karras et al. (2022, Table 1) and Song et al. (2023, Eq. 7):
    ``c_in = 1 / sqrt(sigma^2 + sigma_data^2)`` and
    ``c_noise = 0.25 * log(sigma)``.

    Args:
        sigma: Positive noise level array of shape ``(B,)`` (or broadcastable).
        sigma_min: Minimum noise level where ``f(x, sigma_min) = x``.
        sigma_data: Data standard deviation scale.

    Returns:
        Tuple ``(c_skip, c_out, c_in, c_noise)`` matching ``sigma``'s shape.

    Raises:
        TypeError: If ``sigma`` has boolean dtype.
    """
    s = _promote_sigma(sigma)
    c_skip, c_out = consistency_scalings(s, sigma_min=sigma_min, sigma_data=sigma_data)
    sd2 = sigma_data**2
    c_in = jax.lax.rsqrt(sd2 + s**2)
    c_noise = 0.25 * jnp.log(s)
    return c_skip, c_out, c_in, c_noise


def karras_sigmas(  # noqa: DOC503  # TypeError raised by _validate_floating_dtype
    num_steps: int,
    *,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    dtype: jnp.dtype | None = None,
) -> jax.Array:
    """Build a descending Karras et al. (2022) noise schedule from ``sigma_max`` to ``sigma_min``.

    Pins exact endpoints so ``sigmas[0] == sigma_max`` and ``sigmas[-1] == sigma_min``
    in the output dtype without power-roundtrip drift below ``sigma_min``.

    Args:
        num_steps: Number of discrete noise levels (``>= 2``).
        sigma_min: Smallest noise level.
        sigma_max: Largest noise level.
        rho: Schedule curvature exponent.
        dtype: Optional floating output dtype; defaults to ``float64`` when
            ``jax.enable_x64`` is active and ``float32`` otherwise.

    Returns:
        Descending 1D array of shape ``(num_steps,)`` in ``dtype``.

    Raises:
        TypeError: If ``dtype`` is not a floating-point dtype.
        ValueError: If ``num_steps < 2``, ``sigma_min <= 0``, ``sigma_max <= sigma_min``,
            or ``rho <= 0``.
    """
    if num_steps < 2:
        msg = f"num_steps must be >= 2, got {num_steps}"
        raise ValueError(msg)
    if sigma_min <= 0.0 or sigma_max <= sigma_min:
        msg = f"Expected 0 < sigma_min < sigma_max, got {sigma_min}, {sigma_max}"
        raise ValueError(msg)
    validate_positive_float(rho, "rho")

    out_dtype = _validate_floating_dtype(dtype)
    ramp = jnp.linspace(0.0, 1.0, num_steps, dtype=out_dtype)
    inv_rho = 1.0 / rho
    max_inv = jnp.asarray(sigma_max**inv_rho, dtype=out_dtype)
    min_inv = jnp.asarray(sigma_min**inv_rho, dtype=out_dtype)
    sigmas = (max_inv + ramp * (min_inv - max_inv)) ** rho
    return (
        sigmas.at[0]
        .set(jnp.asarray(sigma_max, dtype=out_dtype))
        .at[-1]
        .set(jnp.asarray(sigma_min, dtype=out_dtype))
    )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ConsistencyConfig(ConfigDocument):
    """Typed configuration for :class:`ConsistencyModel`.

    Attributes:
        sigma_min: Boundary noise level where ``f(x, sigma_min) = x``.
        sigma_max: Maximum noise level for prior sampling.
        sigma_data: Nominal standard deviation of the data distribution.
        rho: Karras schedule exponent.
        loss_type: Per-sample consistency distance (``"pseudo_huber"`` or ``"l2"``).
        huber_c: Optional Pseudo-Huber scale ``c``; when ``None``, defaults to
            ``0.00054 * sqrt(d)`` per Song & Dhariwal (2024).
        use_edm_preconditioning: When ``True`` (default, matching Song et al.
            2023 and Karras et al. 2022), scales backbone inputs by
            ``c_in(sigma) = 1 / sqrt(sigma^2 + sigma_data^2)`` and passes
            ``c_noise(sigma) = 0.25 * log(sigma)`` as the noise conditioning.
            Set ``False`` if the injected backbone applies its own input and
            noise scaling.
        weight_by_gap: When ``True``, applies Song & Dhariwal (2024) iCT
            weighting ``1 / (sigma_next - sigma_curr)`` to per-sample
            consistency losses.
        x0_projection: Projection of each denoised output while sampling, or ``None``
            to keep it as predicted. openai/consistency_models clips each denoised image
            to ``[-1, 1]``, which is ``StaticThresholdConfig(min_value=-1.0, max_value=1.0)``.
    """

    sigma_min: float = 0.002
    sigma_max: float = 80.0
    sigma_data: float = 0.5
    rho: float = 7.0
    loss_type: ConsistencyLossType = "pseudo_huber"
    huber_c: float | None = None
    use_edm_preconditioning: bool = True
    weight_by_gap: bool = False
    x0_projection: CleanEstimateProjection | None = None

    def __post_init__(self) -> None:
        """Validate consistency model noise and loss parameters."""
        if self.sigma_min <= 0.0 or self.sigma_max <= self.sigma_min:
            msg = f"Expected 0 < sigma_min < sigma_max, got {self.sigma_min}, {self.sigma_max}"
            raise ValueError(msg)
        validate_positive_float(self.sigma_data, "sigma_data")
        validate_positive_float(self.rho, "rho")
        if self.loss_type not in ("pseudo_huber", "l2"):
            msg = f"loss_type must be 'pseudo_huber' or 'l2', got {self.loss_type!r}"
            raise ValueError(msg)
        if self.huber_c is not None:
            validate_positive_float(self.huber_c, "huber_c")

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> Self:
        """Load the config, with the projection class its ``projection_type`` names."""
        projection = config_dict.get("x0_projection")
        if isinstance(projection, dict):
            config_dict = config_dict | {
                "x0_projection": load_clean_estimate_projection(projection)
            }
        return super(ConsistencyConfig, cls).from_dict(config_dict)


class ConsistencyModel(nnx.Module):
    """Backbone-injected Consistency Model supporting 1-step and multi-step sampling.

    For Consistency Distillation or EMA-stabilized training, maintain the
    target model with ``flax.nnx.EMA`` and pass the averaged model as
    ``target_model`` to :meth:`consistency_training_loss`.
    """

    def __init__(self, backbone: nnx.Module, config: ConsistencyConfig) -> None:
        """Initialize :class:`ConsistencyModel`.

        Args:
            backbone: Time-conditioned Flax NNX module callable as
                ``backbone(x, noise_cond, **kwargs) -> Array`` matching
                ``x.shape``. When ``config.use_edm_preconditioning=True``,
                ``x`` is scaled by ``c_in(sigma)`` and ``noise_cond`` is
                ``0.25 * log(sigma)``.
            config: Typed :class:`ConsistencyConfig`.
        """
        self.backbone = backbone
        self.config = config

    def __call__(self, x: jax.Array, sigma: Any, **backbone_kwargs: Any) -> jax.Array:
        """Evaluate the boundary-conditioned consistency function ``f_theta(x, sigma)``.

        Args:
            x: Noisy input tensor with leading batch axis ``B``.
            sigma: Per-sample noise levels of shape ``(B,)``.
            **backbone_kwargs: Extra conditioning arguments forwarded to ``backbone``.

        Returns:
            Denoised prediction matching ``x.shape``.
        """
        s = _promote_sigma(sigma)
        if self.config.use_edm_preconditioning:
            c_skip, c_out, c_in, c_noise = consistency_preconditioning(
                s,
                sigma_min=self.config.sigma_min,
                sigma_data=self.config.sigma_data,
            )
            raw = self.backbone(expand_dims_to_match(c_in, x.ndim) * x, c_noise, **backbone_kwargs)
        else:
            c_skip, c_out = consistency_scalings(
                s,
                sigma_min=self.config.sigma_min,
                sigma_data=self.config.sigma_data,
            )
            raw = self.backbone(x, s, **backbone_kwargs)

        return expand_dims_to_match(c_skip, x.ndim) * x + expand_dims_to_match(c_out, x.ndim) * raw

    def per_sample_consistency_loss(  # noqa: PLR0913  # explicit kw-only training inputs + rngs
        self,
        x_clean: jax.Array,
        *,
        sigma_curr: jax.Array,
        sigma_next: jax.Array,
        noise: jax.Array,
        target_model: ConsistencyModel | None = None,
        rngs: nnx.Rngs | None = None,
        **backbone_kwargs: Any,
    ) -> jax.Array:
        """Compute unreduced per-sample Consistency Training (CT / iCT) losses.

        Uses the same noise realization ``noise`` at ``sigma_curr`` and ``sigma_next``
        with ``stop_gradient`` on the target branch (``target_model`` — e.g. an
        ``nnx.EMA`` copy — or ``self``). When ``rngs`` is supplied, clones it before
        the online forward pass so both branches replay identical dropout masks
        (matching the JAX consistency-models reference). Applies
        ``1 / (sigma_next - sigma_curr)`` weighting when ``config.weight_by_gap=True``
        (Song & Dhariwal 2024).

        Args:
            x_clean: Clean data batch with leading axis ``B``.
            sigma_curr: Lower adjacent noise levels of shape ``(B,)``.
            sigma_next: Higher adjacent noise levels of shape ``(B,)``.
            noise: Base noise tensor matching ``x_clean.shape``.
            target_model: Optional EMA target :class:`ConsistencyModel` (for
                example maintained via ``flax.nnx.EMA``); defaults to ``self``
                under ``jax.lax.stop_gradient``.
            rngs: Optional ``nnx.Rngs`` forwarded to both branches with cloned
                state so stochastic layers (such as dropout) share identical masks.
            **backbone_kwargs: Extra conditioning arguments forwarded to ``backbone``.

        Returns:
            Per-sample consistency losses of shape ``(B,)``.
        """
        s_curr = _promote_sigma(sigma_curr)
        s_next = _promote_sigma(sigma_next)
        x_next = x_clean + expand_dims_to_match(s_next, x_clean.ndim) * noise
        x_curr = x_clean + expand_dims_to_match(s_curr, x_clean.ndim) * noise

        teacher = self if target_model is None else target_model
        if rngs is not None:
            teacher_rngs = nnx.clone(rngs)
            pred_next = self(x_next, s_next, rngs=rngs, **backbone_kwargs)
            pred_curr = jax.lax.stop_gradient(
                teacher(x_curr, s_curr, rngs=teacher_rngs, **backbone_kwargs)
            )
        else:
            pred_next = self(x_next, s_next, **backbone_kwargs)
            pred_curr = jax.lax.stop_gradient(teacher(x_curr, s_curr, **backbone_kwargs))

        diff = pred_next - pred_curr
        batch = x_clean.shape[0]
        flat_diff = diff.reshape(batch, -1)
        if self.config.loss_type == "l2":
            per_sample = jnp.mean(flat_diff**2, axis=-1)
        else:
            dim = flat_diff.shape[-1]
            c = self.config.huber_c if self.config.huber_c is not None else 0.00054 * (dim**0.5)
            per_sample = jnp.sqrt(jnp.sum(flat_diff**2, axis=-1) + c**2) - c

        if self.config.weight_by_gap:
            per_sample = per_sample / (s_next - s_curr)
        return per_sample

    def consistency_training_loss(  # noqa: PLR0913  # mirrors per_sample_consistency_loss
        self,
        x_clean: jax.Array,
        *,
        sigma_curr: jax.Array,
        sigma_next: jax.Array,
        noise: jax.Array,
        target_model: ConsistencyModel | None = None,
        rngs: nnx.Rngs | None = None,
        **backbone_kwargs: Any,
    ) -> jax.Array:
        """Compute scalar mean Consistency Training (CT / iCT) loss over a batch.

        Delegates to :meth:`per_sample_consistency_loss` and takes the batch
        mean. Call :meth:`per_sample_consistency_loss` directly when custom
        per-sample weighting or masking is required.

        Args:
            x_clean: Clean data batch with leading axis ``B``.
            sigma_curr: Lower adjacent noise levels of shape ``(B,)``.
            sigma_next: Higher adjacent noise levels of shape ``(B,)``.
            noise: Base noise tensor matching ``x_clean.shape``.
            target_model: Optional EMA target :class:`ConsistencyModel` (for
                example maintained via ``flax.nnx.EMA``); defaults to ``self``
                under ``jax.lax.stop_gradient``.
            rngs: Optional ``nnx.Rngs`` forwarded to both branches with cloned
                state for identical dropout masks.
            **backbone_kwargs: Extra conditioning arguments forwarded to ``backbone``.

        Returns:
            Scalar mean consistency training loss.
        """
        return jnp.mean(
            self.per_sample_consistency_loss(
                x_clean,
                sigma_curr=sigma_curr,
                sigma_next=sigma_next,
                noise=noise,
                target_model=target_model,
                rngs=rngs,
                **backbone_kwargs,
            )
        )

    def _project_denoised(
        self,
        denoised: jax.Array,
        *,
        sigma: jax.Array,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> jax.Array:
        """Apply the active ``x0_projection`` to a denoised sampling output.

        The process is variance-exploding, ``x = x0 + sigma * eps``, so the projector gets
        ``alpha = 1`` with the step's ``sigma``.
        """
        active_projection = self.config.x0_projection if x0_projection is None else x0_projection
        if active_projection is None:
            return denoised
        return project_clean_estimate(
            denoised, active_projection, alpha=jnp.ones_like(sigma), sigma=sigma
        )

    def _resolve_sample_init(
        self,
        shape: tuple[int, ...],
        *,
        init_key: jax.Array,
        sigmas: jax.Array | None,
        dtype: jnp.dtype | None,
        noise: jax.Array | None,
    ) -> tuple[jnp.dtype, jax.Array, jax.Array]:
        """Validate sampling inputs and return ``(out_dtype, z0, sigma_init)``."""
        if sigmas is not None and (sigmas.ndim != 1 or sigmas.shape[0] < 1):
            msg = f"sigmas must be a non-empty 1D array, got shape {sigmas.shape}"
            raise ValueError(msg)
        resolved_dtype = (
            dtype if dtype is not None else (sigmas.dtype if sigmas is not None else None)
        )
        out_dtype = _validate_floating_dtype(resolved_dtype)
        if noise is not None and noise.shape != shape:
            msg = f"noise must have shape {shape}, got {noise.shape}"
            raise ValueError(msg)
        z0 = (
            jax.random.normal(init_key, shape, dtype=out_dtype)
            if noise is None
            else jnp.asarray(noise, dtype=out_dtype)
        )
        sigma_init = (
            jnp.asarray(self.config.sigma_max, dtype=out_dtype)
            if sigmas is None
            else jnp.asarray(sigmas[0], dtype=out_dtype)
        )
        return out_dtype, z0, sigma_init

    # PLR0913: the count every model's sample takes, then the options of multistep sampling.
    # DOC502: TypeError and ValueError are raised by _resolve_sample_init.
    def sample(  # noqa: DOC502, PLR0913
        self,
        n_samples: int = 1,
        *,
        shape: tuple[int, ...],
        key: jax.Array,
        sigmas: jax.Array | None = None,
        dtype: jnp.dtype | None = None,
        noise: jax.Array | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
        **backbone_kwargs: Any,
    ) -> jax.Array:
        """Generate samples via 1-step (``sigmas=None``) or multistep consistency sampling.

        Follows Song et al. (2023, Algorithm 1): evaluates ``f_theta`` at
        ``sigmas[0]`` and refines across subsequent levels with
        ``sigma_t > sigma_min``. Any trailing level ``sigma_t <= sigma_min``
        (such as the final entry of :func:`karras_sigmas`) is skipped via
        ``jax.lax.cond`` without spending a redundant identity network call.
        Each denoised output passes through the active ``x0_projection``.

        Args:
            n_samples: Number of samples to draw.
            shape: Shape of one sample.
            key: JAX PRNG key.
            sigmas: Optional 1D descending noise levels ``(K,)`` (``K >= 1``)
                for multistep sampling. When ``None``, performs exact
                single-step generation from ``sigma_max``.
            dtype: Optional floating output dtype; defaults to ``sigmas.dtype``
                when ``sigmas`` is given, else active JAX default float dtype.
            noise: Optional caller-supplied initial base noise tensor of shape
                ``(n_samples, *shape)`` (for correlated or manifold-isotropic
                priors); drawn from standard normal when ``None``.
            x0_projection: Optional runtime :class:`CleanEstimateProjector` or
                declarative projection config overriding ``self.config.x0_projection``.
            **backbone_kwargs: Extra conditioning arguments forwarded to ``backbone``.

        Returns:
            Generated samples of shape ``(n_samples, *shape)``.

        Raises:
            TypeError: If ``dtype`` (or ``sigmas.dtype``) is not floating-point.
            ValueError: If ``sigmas`` is not a non-empty 1D array or ``noise``
                does not match ``(n_samples, *shape)``.
        """
        batch_shape = (n_samples, *shape)
        init_key, step_key = jax.random.split(key)
        out_dtype, z0, sigma_init = self._resolve_sample_init(
            batch_shape, init_key=init_key, sigmas=sigmas, dtype=dtype, noise=noise
        )
        levels = sigma_init[None] if sigmas is None else jnp.asarray(sigmas, dtype=out_dtype)
        step_keys = jax.random.split(step_key, levels.shape[0] - 1)
        return run_in_inference_mode(
            _draw_consistently,
            self,
            z0,
            levels,
            step_keys,
            backbone_kwargs,
            x0_projection=x0_projection,
        )


def _draw_consistently(  # noqa: PLR0913  # internal inference helper
    model: ConsistencyModel,
    noise: jax.Array,
    levels: jax.Array,
    keys: jax.Array,
    forward_arguments: dict[str, Any],
    *,
    x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
) -> jax.Array:
    """Denoise ``noise`` scaled to ``levels[0]``, then renoise to and denoise at each later level.

    A level at or below ``sigma_min`` is skipped without calling the network.
    """
    n_samples = noise.shape[0]
    sigma_min = jnp.asarray(model.config.sigma_min, dtype=levels.dtype)
    sigma_min_sq = sigma_min**2

    def denoise(model: ConsistencyModel, x: jax.Array, sigma: jax.Array) -> jax.Array:
        sigmas = jnp.full((n_samples,), sigma, dtype=levels.dtype)
        return model._project_denoised(
            model(x, sigmas, **forward_arguments),
            sigma=sigmas,
            x0_projection=x0_projection,
        )

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def refine(
        carry: tuple[ConsistencyModel, jax.Array], inputs: tuple[jax.Array, jax.Array]
    ) -> tuple[ConsistencyModel, jax.Array]:
        model, x = carry
        sigma, key = inputs

        def renoise_and_denoise(model: ConsistencyModel, x: jax.Array) -> jax.Array:
            var_diff = sigma**2 - sigma_min_sq
            # Double-where guards sqrt(0) reverse-mode gradient against NaN.
            safe_diff = jnp.where(var_diff > 0.0, var_diff, jnp.ones_like(var_diff))
            noise_scale = jnp.where(var_diff > 0.0, jnp.sqrt(safe_diff), 0.0)
            step_noise = jax.random.normal(key, x.shape, dtype=levels.dtype)
            return denoise(model, x + noise_scale * step_noise, sigma)

        def keep(model: ConsistencyModel, x: jax.Array) -> jax.Array:
            del model
            return x

        return model, nnx.cond(sigma > sigma_min, renoise_and_denoise, keep, model, x)

    x = denoise(model, noise * levels[0], levels[0])
    return refine((model, x), (levels[1:], keys))[1]
