"""Read CelebA from the Hugging Face Hub.

Needs the ``benchmarks`` extra.
"""

from typing import Literal

from artifex.benchmarks.datasets.celeba import CelebADataset, EVALUATED_ATTRIBUTES
from artifex.utils.extras import missing_extra


try:
    import datasets
except ImportError as error:
    raise missing_extra("datasets", "benchmarks") from error


DATASET = "flwrlabs/celeba"
CONFIGURATION = "img_align+identity+attr"


def load_celeba(
    split: Literal["train", "valid", "test"] = "valid",
    *,
    num_samples: int = 1000,
    image_size: int = 128,
    seed: int = 0,
) -> CelebADataset:
    """Load a uniform random sample of a split.

    The rows of a split are grouped by person, so its first rows show few people and some of
    their attributes are constant. The first call downloads the files of the split, and only
    those, into the Hugging Face cache.

    Args:
        split: The official split.
        num_samples: Number of samples.
        image_size: Height and width the images are resized to.
        seed: Seed of the sample.

    Returns:
        The dataset, with the attributes the disentanglement metrics use.
    """
    rows = datasets.load_dataset(
        DATASET,
        data_files={split: f"{CONFIGURATION}/{split}-*.parquet"},
        split=split,
        revision="2d738f56e0e7f925ea36ae7c808ea925264aacec",
    )
    sample = rows.shuffle(seed=seed).select(range(num_samples))
    columns = sample.select_columns(["image", *EVALUATED_ATTRIBUTES]).with_format("numpy")[:]
    return CelebADataset.from_columns(columns, image_size)
