"""Advanced image augmentation for generative models.

This module provides JAX-compatible image augmentation techniques
for training robust generative models.
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.rng import stream_key

from artifex.generative_models.core.configuration import ImageAugmentationConfig
from artifex.generative_models.extensions.base import AugmentationExtension


_STREAM = "augment"


class AdvancedImageAugmentation(AugmentationExtension):
    """Advanced image augmentation for generative models.

    Every random method draws from the ``augment`` stream of the ``rngs`` passed to it. Each
    transform the configuration enables is applied to a share of the images, its ``probability``.
    """

    config: ImageAugmentationConfig

    def __init__(
        self,
        config: ImageAugmentationConfig,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize image augmentation module.

        Args:
            config: Typed image augmentation configuration
            rngs: Random number generator keys

        Raises:
            TypeError: If config is not a supported type
        """
        if not isinstance(config, ImageAugmentationConfig):
            raise TypeError(f"config must be ImageAugmentationConfig, got {type(config).__name__}")
        super().__init__(config, rngs=rngs)

    def _metadata_float(self, key: str, default: float) -> float:
        """Read optional augmentation metadata with a typed default."""
        metadata = self.config.metadata
        if metadata is None:
            return default
        return float(metadata.get(key, default))

    def augment(self, images: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Apply the transforms the configuration enables.

        Args:
            images: Images [batch, height, width, channels] with values in [0, 1].
            rngs: Random keys holding an ``augment`` or a ``default`` stream.

        Returns:
            Augmented images, of the same shape.

        Raises:
            TypeError: If ``rngs`` is missing.
        """
        if rngs is None:
            raise TypeError(
                "rngs must be an nnx.Rngs in training mode, where every transform draws a key; "
                "call .eval() to pass images through unchanged"
            )
        augmented = images
        if self.config.random_flip_horizontal:
            augmented = self.apply_horizontal_flip(augmented, rngs=rngs)
        if self.config.random_flip_vertical:
            augmented = self.apply_vertical_flip(augmented, rngs=rngs)
        if self.config.random_rotation > 0:
            rotated = self._apply_random_rotations(
                augmented, max_rotation=self.config.random_rotation, rngs=rngs
            )
            augmented = self._mix(augmented, rotated, self.config.probability, rngs=rngs)
        if self.config.color_jitter:
            jittered = self._apply_color_jitter(augmented, rngs=rngs)
            augmented = self._mix(augmented, jittered, self.config.probability, rngs=rngs)
        return augmented

    @staticmethod
    def _mix(
        images: jax.Array, transformed: jax.Array, probability: float, *, rngs: nnx.Rngs
    ) -> jax.Array:
        """Take each image from ``transformed`` with ``probability``, else from ``images``."""
        chosen = jax.random.bernoulli(
            stream_key(rngs, _STREAM), probability, (images.shape[0], *(1,) * (images.ndim - 1))
        )
        return jnp.where(chosen, transformed, images)

    def _apply_random_rotations(
        self, images: jax.Array, *, max_rotation: float, rngs: nnx.Rngs
    ) -> jax.Array:
        """Apply random in-plane rotations."""
        batch_size, height, width, _ = images.shape

        angles = jax.random.uniform(
            stream_key(rngs, _STREAM),
            (batch_size,),
            minval=-max_rotation,
            maxval=max_rotation,
        )
        zeros = jnp.zeros((batch_size,))
        ones = jnp.ones((batch_size,))
        return jax.vmap(self._transform_single_image)(images, angles, zeros, zeros, ones)

    def _transform_single_image(
        self, image: jax.Array, angle: jax.Array, tx: jax.Array, ty: jax.Array, scale: jax.Array
    ) -> jax.Array:
        """Apply geometric transformation to a single image."""
        height, width = image.shape[:2]

        # Create transformation matrix
        # Centre of the pixel grid, whose coordinates run from 0 to the size minus one
        cx, cy = (width - 1) / 2, (height - 1) / 2

        # Rotation matrix
        cos_a, sin_a = jnp.cos(jnp.radians(angle)), jnp.sin(jnp.radians(angle))

        # Combined transformation matrix (scale, rotate, translate)
        transform_matrix = jnp.array(
            [
                [scale * cos_a, -scale * sin_a, tx + cx - scale * cos_a * cx + scale * sin_a * cy],
                [scale * sin_a, scale * cos_a, ty + cy - scale * sin_a * cx - scale * cos_a * cy],
                [0, 0, 1],
            ]
        )

        # Apply transformation using bilinear interpolation
        transformed = self._apply_affine_transform(image, transform_matrix)

        return transformed

    def _apply_affine_transform(self, image: jax.Array, transform_matrix: jax.Array) -> jax.Array:
        """Apply affine transformation using bilinear interpolation."""
        height, width = image.shape[:2]

        # Create coordinate grid
        y_coords, x_coords = jnp.mgrid[0:height, 0:width]
        coords = jnp.stack([x_coords.flatten(), y_coords.flatten(), jnp.ones(height * width)])

        # Apply inverse transformation
        inv_transform = jnp.linalg.inv(transform_matrix)
        transformed_coords = jnp.dot(inv_transform, coords)

        # Extract x, y coordinates
        x_new = transformed_coords[0].reshape(height, width)
        y_new = transformed_coords[1].reshape(height, width)

        # Bilinear interpolation
        transformed = self._bilinear_interpolate(image, x_new, y_new)

        return transformed

    def _bilinear_interpolate(
        self, image: jax.Array, x_coords: jax.Array, y_coords: jax.Array
    ) -> jax.Array:
        """Perform bilinear interpolation."""
        height, width = image.shape[:2]

        # Clamp coordinates to image bounds
        x_coords = jnp.clip(x_coords, 0, width - 1)
        y_coords = jnp.clip(y_coords, 0, height - 1)

        # Get integer coordinates
        x0 = jnp.floor(x_coords).astype(jnp.int32)
        x1 = jnp.minimum(x0 + 1, width - 1)
        y0 = jnp.floor(y_coords).astype(jnp.int32)
        y1 = jnp.minimum(y0 + 1, height - 1)

        # Get fractional parts
        fx = x_coords - x0
        fy = y_coords - y0

        # Bilinear interpolation
        if len(image.shape) == 3:  # Color image
            i00 = image[y0, x0]
            i01 = image[y1, x0]
            i10 = image[y0, x1]
            i11 = image[y1, x1]
        else:  # Grayscale
            i00 = image[y0, x0, None]
            i01 = image[y1, x0, None]
            i10 = image[y0, x1, None]
            i11 = image[y1, x1, None]

        # Interpolate
        fx = fx[..., None]
        fy = fy[..., None]

        interpolated = (
            i00 * (1 - fx) * (1 - fy) + i10 * fx * (1 - fy) + i01 * (1 - fx) * fy + i11 * fx * fy
        )

        if len(image.shape) == 2:
            interpolated = interpolated.squeeze(-1)

        return interpolated

    def _apply_color_jitter(self, images: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Apply typed brightness and contrast jitter."""
        batch_size = images.shape[0]

        brightness_factors = jax.random.uniform(
            stream_key(rngs, _STREAM),
            (batch_size, 1, 1, 1),
            minval=self.config.brightness_range[0],
            maxval=self.config.brightness_range[1],
        )

        contrast_factors = jax.random.uniform(
            stream_key(rngs, _STREAM),
            (batch_size, 1, 1, 1),
            minval=self.config.contrast_range[0],
            maxval=self.config.contrast_range[1],
        )

        # Apply brightness
        adjusted = images * brightness_factors

        # Apply contrast (around mean)
        mean_values = jnp.mean(adjusted, axis=(1, 2, 3), keepdims=True)
        adjusted = mean_values + contrast_factors * (adjusted - mean_values)

        # Clamp to valid range
        adjusted = jnp.clip(adjusted, 0.0, 1.0)

        return adjusted

    def _apply_saturation(self, images: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Apply saturation adjustment to color images."""
        batch_size = images.shape[0]

        # Generate random saturation factors
        saturation_factors = jax.random.uniform(
            stream_key(rngs, _STREAM),
            (batch_size, 1, 1, 1),
            minval=1.0 - self._metadata_float("saturation_range", 0.1),
            maxval=1.0 + self._metadata_float("saturation_range", 0.1),
        )

        # Convert to grayscale (luminance)
        # Use standard RGB to grayscale conversion weights
        gray = 0.299 * images[..., 0:1] + 0.587 * images[..., 1:2] + 0.114 * images[..., 2:3]
        gray = jnp.repeat(gray, 3, axis=-1)

        # Interpolate between grayscale and original
        saturated = gray + saturation_factors * (images - gray)

        return saturated

    def _apply_noise_injection(self, images: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Apply Gaussian noise injection."""
        noise = jax.random.normal(stream_key(rngs, _STREAM), images.shape) * self._metadata_float(
            "noise_level", 0.05
        )

        noisy_images = images + noise
        noisy_images = jnp.clip(noisy_images, 0.0, 1.0)

        return noisy_images

    def _apply_blur(self, images: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Apply random blur to images."""
        blurred = jax.vmap(self._gaussian_blur)(images)
        return self._mix(images, blurred, self._metadata_float("blur_probability", 0.5), rngs=rngs)

    def _gaussian_blur(self, image: jax.Array, sigma: float = 1.0) -> jax.Array:
        """Blur one image [H, W] or [H, W, C] with a 3 by 3 Gaussian, repeating edge pixels."""
        offsets = np.arange(-1, 2)
        weights = np.exp(-(offsets**2) / (2.0 * sigma**2))
        weights = (weights / weights.sum()).astype(np.float32)

        blurred = image
        for axis in (0, 1):
            padding = [(1, 1) if dimension == axis else (0, 0) for dimension in range(image.ndim)]
            padded = jnp.pad(blurred, padding, mode="edge")
            size = image.shape[axis]
            before, centre, after = (
                jax.lax.slice_in_dim(padded, start, start + size, axis=axis) for start in range(3)
            )
            blurred = weights[0] * before + weights[1] * centre + weights[2] * after
        return blurred

    def apply_horizontal_flip(self, images: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Flip each image [N, H, W, ...] left to right with the configured probability."""
        return self._mix(images, jnp.flip(images, axis=2), self.config.probability, rngs=rngs)

    def apply_vertical_flip(self, images: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        """Flip each image [N, H, W, ...] top to bottom with the configured probability."""
        return self._mix(images, jnp.flip(images, axis=1), self.config.probability, rngs=rngs)

    def apply_cutout(
        self,
        images: jax.Array,
        cutout_size: int = 16,
        num_cutouts: int = 1,
        *,
        rngs: nnx.Rngs,
    ) -> jax.Array:
        """Apply cutout augmentation (random rectangular masks)."""
        batch_size, height, width, _channels = images.shape

        result = images
        for _ in range(num_cutouts):
            # Generate random cutout positions for all images in batch
            key = stream_key(rngs, _STREAM)
            key_y, key_x = jax.random.split(key)
            ys = jax.random.randint(key_y, (batch_size,), 0, height - cutout_size + 1)
            xs = jax.random.randint(key_x, (batch_size,), 0, width - cutout_size + 1)

            # Create cutout mask for each image using vmap
            def make_cutout_mask(y: jax.Array, x: jax.Array) -> jax.Array:
                """Create a binary mask with a rectangular cutout."""
                row_mask = (jnp.arange(height) >= y) & (jnp.arange(height) < y + cutout_size)
                col_mask = (jnp.arange(width) >= x) & (jnp.arange(width) < x + cutout_size)
                return ~(row_mask[:, None] & col_mask[None, :])  # (H, W), True = keep

            masks = jax.vmap(make_cutout_mask)(ys, xs)  # (batch, H, W)
            masks = masks[..., None]  # (batch, H, W, 1) for broadcasting over channels
            result = jnp.where(masks, result, 0.0)

        return result

    def create_augmentation_sequence(self, augmentation_types: list[str]) -> list[str]:
        """Create a sequence of augmentations to apply."""
        available_augmentations = ["geometric", "color", "noise", "blur", "flip", "cutout"]

        # Filter valid augmentation types
        valid_augmentations = [aug for aug in augmentation_types if aug in available_augmentations]

        return valid_augmentations
