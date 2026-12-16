"""CelebA face images with their binary attributes (Liu et al., 2015, arXiv:1411.7766).

The dataset holds arrays. :func:`artifex.benchmarks.datasets.celeba_hub.load_celeba` reads them
from the Hugging Face Hub.
"""

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image


CELEBA_ATTRIBUTES = (
    "5_o_Clock_Shadow",
    "Arched_Eyebrows",
    "Attractive",
    "Bags_Under_Eyes",
    "Bald",
    "Bangs",
    "Big_Lips",
    "Big_Nose",
    "Black_Hair",
    "Blond_Hair",
    "Blurry",
    "Brown_Hair",
    "Bushy_Eyebrows",
    "Chubby",
    "Double_Chin",
    "Eyeglasses",
    "Goatee",
    "Gray_Hair",
    "Heavy_Makeup",
    "High_Cheekbones",
    "Male",
    "Mouth_Slightly_Open",
    "Mustache",
    "Narrow_Eyes",
    "No_Beard",
    "Oval_Face",
    "Pale_Skin",
    "Pointy_Nose",
    "Receding_Hairline",
    "Rosy_Cheeks",
    "Sideburns",
    "Smiling",
    "Straight_Hair",
    "Wavy_Hair",
    "Wearing_Earrings",
    "Wearing_Hat",
    "Wearing_Lipstick",
    "Wearing_Necklace",
    "Wearing_Necktie",
    "Young",
)
"""The 40 attributes of CelebA, in the order of its annotation file."""

EVALUATED_ATTRIBUTES = (
    "Male",
    "Young",
    "Smiling",
    "Eyeglasses",
    "Black_Hair",
    "Blond_Hair",
    "Brown_Hair",
    "Bangs",
    "Wearing_Hat",
)
"""The attributes used as ground-truth factors by the disentanglement metrics."""


class CelebADataset:
    """Face images in ``[0, 1]`` with a 0 or 1 for each chosen attribute."""

    def __init__(
        self,
        images: np.ndarray,
        attributes: np.ndarray,
        attribute_names: Sequence[str] = EVALUATED_ATTRIBUTES,
    ) -> None:
        """Hold the images and their attributes.

        Args:
            images: Images of shape ``(samples, height, width, 3)``.
            attributes: Attributes of shape ``(samples, len(attribute_names))``.
            attribute_names: The name of each attribute column.

        Raises:
            ValueError: If the shapes of the images, attributes and names disagree.
        """
        expected = (len(images), len(attribute_names))
        if attributes.shape != expected:
            raise ValueError(f"attributes must have shape {expected}, got {attributes.shape}")
        self.images = images
        self.attributes = attributes
        self.attribute_names = tuple(attribute_names)

    @classmethod
    def from_columns(
        cls,
        columns: Mapping[str, np.ndarray],
        image_size: int,
        attribute_names: Sequence[str] = EVALUATED_ATTRIBUTES,
    ) -> "CelebADataset":
        """Build the dataset from the columns of CelebA.

        Args:
            columns: The ``image`` column, 8-bit RGB, and one column per attribute.
            image_size: Height and width the images are resized to.
            attribute_names: The attributes to keep.

        Returns:
            The dataset.
        """
        size = (image_size, image_size)
        images = [np.asarray(Image.fromarray(image).resize(size)) for image in columns["image"]]
        return cls(
            np.stack(images).astype(np.float32) / 255.0,
            np.stack([columns[name] for name in attribute_names], axis=1).astype(np.float32),
            attribute_names,
        )

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.images)

    def __getitem__(self, idx: int | slice) -> dict[str, jax.Array]:
        """Return one sample, or consecutive ones.

        Args:
            idx: Index of the sample, or a slice of them.

        Returns:
            The ``images`` and ``attributes`` arrays.
        """
        return {
            "images": jnp.asarray(self.images[idx]),
            "attributes": jnp.asarray(self.attributes[idx]),
        }

    def get_batch(self, batch_size: int, start_idx: int = 0) -> dict[str, jax.Array]:
        """Return consecutive samples, fewer than ``batch_size`` at the end of the dataset.

        Args:
            batch_size: Number of samples.
            start_idx: Index of the first sample.

        Returns:
            The ``images`` and ``attributes`` arrays of the samples.

        Raises:
            IndexError: If ``start_idx`` is not the index of a sample.
        """
        if not 0 <= start_idx < len(self):
            raise IndexError(f"start_idx {start_idx} is outside a dataset of {len(self)} samples")
        return self[slice(start_idx, start_idx + batch_size)]
