"""Geometric datasets for benchmark evaluation."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from substrax.rng import stream_key

from artifex.benchmarks.datasets.base import BATCH_STREAM
from artifex.benchmarks.datasets.modelnet import download_modelnet40
from artifex.benchmarks.datasets.shapes import read_shapes, sample_points, Shape, synthetic_shapes
from artifex.benchmarks.runtime_guards import demo_mode_from_mapping, require_demo_mode
from artifex.generative_models.core.configuration import DataConfig


# Name of each ShapeNet Core category by its WordNet synset.
SHAPENET_SYNSETS = {
    "02691156": "airplane",
    "02747177": "ashcan",
    "02773838": "bag",
    "02801938": "basket",
    "02808440": "bathtub",
    "02818832": "bed",
    "02828884": "bench",
    "02834778": "bicycle",
    "02843684": "birdhouse",
    "02871439": "bookshelf",
    "02876657": "bottle",
    "02880940": "bowl",
    "02924116": "bus",
    "02933112": "cabinet",
    "02942699": "camera",
    "02946921": "can",
    "02954340": "cap",
    "02958343": "car",
    "02992529": "cellphone",
    "03001627": "chair",
    "03046257": "clock",
    "03085013": "keyboard",
    "03207941": "dishwasher",
    "03211117": "display",
    "03261776": "earphone",
    "03325088": "faucet",
    "03337140": "file",
    "03467517": "guitar",
    "03513137": "helmet",
    "03593526": "jar",
    "03624134": "knife",
    "03636649": "lamp",
    "03642806": "laptop",
    "03691459": "loudspeaker",
    "03710193": "mailbox",
    "03759954": "microphone",
    "03761084": "microwave",
    "03790512": "motorbike",
    "03797390": "mug",
    "03928116": "piano",
    "03938244": "pillow",
    "03948459": "pistol",
    "03991062": "pot",
    "04004475": "printer",
    "04074963": "remote_control",
    "04090263": "rifle",
    "04099429": "rocket",
    "04225987": "skateboard",
    "04256520": "sofa",
    "04330267": "stove",
    "04379243": "table",
    "04401088": "telephone",
    "04460130": "tower",
    "04468005": "train",
    "04530566": "vessel",
    "04554684": "washer",
}

# Fraction of the shapes in each split.
SHAPENET_SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
_DATA_STREAM = "data"


class ShapeNetDataset:
    """Point clouds sampled from ShapeNet shapes, with their categories.

    ShapeNet Core needs a registered account, so the dataset reads the shapes from a directory
    the user filled: ``<data_path>/<synset>/<model>/...`` with one ``.obj``, ``.off`` or ``.ply``
    file per model, which is the layout of the official archives. Two other sources exist for
    demos and need ``demo_mode``: box models made in memory, and ModelNet40.

    The same seed gives the same points, splits and batches.
    """

    data_rng_collection: str = _DATA_STREAM
    rng_collection: str = BATCH_STREAM

    def __init__(self, data_path: str | Path, config: DataConfig, *, rngs: nnx.Rngs) -> None:
        """Load the shapes and sample their points.

        Args:
            data_path: Directory of the shapes.
            config: Dataset configuration. Its metadata may have:

                - synsets: Categories to load (default: airplane, car and chair).
                - num_points: Points per shape (default: 2048).
                - normalize: Center each cloud and scale it to the unit sphere (default: True).
                - split_ratios: Fractions of the ``train`` and ``val`` splits. ``test`` gets the
                  rest (default: ``SHAPENET_SPLITS``).
                - load_meshes: Keep the meshes, as loaded, under ``meshes`` (default: False).
                - data_source: ``"shapenet"`` reads ``data_path`` (default). ``"synthetic"``
                  makes box models. ``"modelnet"`` downloads the ModelNet40 shapes of the
                  categories to ``data_path``.
                - demo_mode: Allow the last two sources, and make box models when ``data_path``
                  does not exist.
                - models_per_synset: Number of box models per category (default: 20).
                - batch_size: Default size of a batch (default: 32).
            rngs: Random streams. ``data`` draws the points and the splits, ``batch`` the
                batches.

        Raises:
            TypeError: If config is not a DataConfig.
            ValueError: If a category is unknown.
        """
        if not isinstance(config, DataConfig):
            raise TypeError(f"config must be DataConfig, got {type(config).__name__}")

        self.config = config
        self.data_path = Path(data_path)
        self.demo_mode = demo_mode_from_mapping(config.metadata)
        self.num_points = config.metadata.get("num_points", 2048)
        self.synsets = config.metadata.get("synsets", ["02691156", "02958343", "03001627"])
        self.normalize = config.metadata.get("normalize", True)
        self.load_meshes = config.metadata.get("load_meshes", False)

        unknown = sorted(set(self.synsets) - SHAPENET_SYNSETS.keys())
        if unknown:
            raise ValueError(f"unknown ShapeNet synsets {unknown}")

        seed = jax.random.key_data(stream_key(rngs, self.data_rng_collection))
        random = np.random.default_rng(np.asarray(seed))
        self.data = self._split(self._load_items(random), random)

    def _shapes(self, random: np.random.Generator) -> Iterator[Shape]:
        """Return the shapes of the configured source."""
        source = self.config.metadata.get("data_source", "shapenet")
        if source not in {"shapenet", "synthetic", "modelnet"}:
            raise ValueError(
                f"unknown data_source {source!r}. Available: 'shapenet', 'synthetic', 'modelnet'"
            )
        if source != "shapenet":
            require_demo_mode(
                enabled=self.demo_mode,
                component=f"ShapeNetDataset with data_source={source!r}",
                detail="Its shapes are not ShapeNet's.",
            )
        is_present = self.data_path.exists()
        if source == "synthetic" or (source == "shapenet" and self.demo_mode and not is_present):
            names = {synset_id: SHAPENET_SYNSETS[synset_id] for synset_id in self.synsets}
            count = self.config.metadata.get("models_per_synset", 20)
            return synthetic_shapes(names, count, random)
        if source == "modelnet":
            download_modelnet40(self.data_path, self.synsets)
        elif not is_present:
            raise RuntimeError(
                f"ShapeNetDataset requires benchmark-grade ShapeNet assets at {self.data_path}. "
                "Download ShapeNet Core with your account and extract it there, or pass "
                "demo_mode=True to run a demo on box models."
            )
        return read_shapes(self.data_path, self.synsets)

    def _load_items(self, random: np.random.Generator) -> list[dict[str, Any]]:
        """Sample the points of each shape and attach its labels."""
        label_by_synset = {synset_id: label for label, synset_id in enumerate(sorted(self.synsets))}
        items = []
        for shape in self._shapes(random):
            points = sample_points(shape, self.num_points, random)
            item = {
                "point_clouds": _to_unit_sphere(points) if self.normalize else points,
                "labels": label_by_synset[shape.synset_id],
                "synset_ids": shape.synset_id,
                "model_ids": shape.model_id,
            }
            if self.load_meshes:
                item["meshes"] = shape.mesh
            items.append(item)
        return items

    def _split(
        self, items: list[dict[str, Any]], random: np.random.Generator
    ) -> dict[str, dict[str, Any]]:
        """Assign the items to the splits at random. ``train`` gets at least one."""
        ratios = self.config.metadata.get("split_ratios", SHAPENET_SPLITS)
        order = random.permutation(len(items))
        train_end = max(1, int(len(items) * ratios["train"]))
        val_end = train_end + int(len(items) * ratios["val"])
        ranges = {
            "train": order[:train_end],
            "val": order[train_end:val_end],
            "test": order[val_end:],
        }
        return {
            split: self._stack([items[index] for index in indices])
            for split, indices in ranges.items()
        }

    def _stack(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Return the columns of some items, the numeric ones as arrays."""
        names = ["synset_ids", "model_ids", *(["meshes"] if self.load_meshes else [])]
        clouds = np.empty((len(items), self.num_points, 3), np.float32)
        for index, item in enumerate(items):
            clouds[index] = item["point_clouds"]
        return {
            "point_clouds": jnp.asarray(clouds),
            "labels": jnp.asarray([item["labels"] for item in items], dtype=jnp.int32),
            **{name: [item[name] for item in items] for name in names},
        }

    def __len__(self) -> int:
        """Return total number of samples across all splits."""
        return sum(self.get_split_size(split) for split in self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a single sample by index, counting through the splits in order.

        Args:
            idx: Sample index

        Returns:
            Dictionary with sample data

        Raises:
            IndexError: If the index is negative or not below the length.
        """
        offset = 0
        for split in self.data:
            size = self.get_split_size(split)
            if offset <= idx < offset + size:
                return self.get_sample(idx - offset, split=split)
            offset += size
        raise IndexError(f"Index {idx} out of range for dataset of size {offset}")

    def get_batch(
        self,
        batch_size: int | None = None,
        split: str | None = None,
        *,
        rngs: nnx.Rngs,
    ) -> dict[str, jax.Array]:
        """Draw a batch from a split, with replacement.

        Args:
            batch_size: Number of samples (default: the configured batch size).
            split: The split (default: the configured split).
            rngs: Call-time random streams; ``batch`` draws the indices.

        Returns:
            The point clouds and their labels.

        Raises:
            ValueError: If the split does not exist or is empty.
        """
        if split is None:
            split = self.config.split
        if batch_size is None:
            batch_size = int(self.config.metadata.get("batch_size", 32))
        if split not in self.data:
            raise ValueError(f"Split '{split}' not available. Available: {list(self.data)}")
        size = self.get_split_size(split)
        if size == 0:
            raise ValueError(f"No data available for split '{split}'")

        indices = jax.random.randint(stream_key(rngs, self.rng_collection), (batch_size,), 0, size)
        return {name: self.data[split][name][indices] for name in ("point_clouds", "labels")}

    def get_dataset_info(self) -> dict[str, Any]:
        """Get complete dataset information."""
        return {
            "name": "ShapeNet",
            "data_path": str(self.data_path),
            "num_points": self.num_points,
            "synsets": self.synsets,
            "synset_names": [SHAPENET_SYNSETS[synset_id] for synset_id in self.synsets],
            "normalize": self.normalize,
            "splits": list(self.data),
            "load_meshes": self.load_meshes,
            **{f"{split}_size": self.get_split_size(split) for split in self.data},
        }

    def get_split_size(self, split: str) -> int:
        """Get the number of samples of a split."""
        return len(self.data[split]["model_ids"])

    def get_sample(self, index: int, split: str = "train") -> dict[str, Any]:
        """Get a single sample of a split.

        Args:
            index: Index within the split.
            split: The split.

        Returns:
            Dictionary with sample data

        Raises:
            ValueError: If the split does not exist.
            IndexError: If the index is not below the size of the split.
        """
        if split not in self.data:
            raise ValueError(f"Split '{split}' not available")
        if index >= self.get_split_size(split):
            raise IndexError(f"Index {index} out of range for split '{split}'")
        return {name: values[index] for name, values in self.data[split].items()}

    def get_synset_info(self) -> dict[str, str]:
        """Get the name of each loaded category by its synset."""
        return {synset_id: SHAPENET_SYNSETS[synset_id] for synset_id in self.synsets}


def _to_unit_sphere(points: np.ndarray) -> np.ndarray:
    """Center a cloud and scale its farthest point to distance 1. Equal points become zeros."""
    centered = points - points.mean(axis=0)
    radius = np.linalg.norm(centered, axis=1).max()
    return centered / radius if radius > 0 else centered


class GeometricDatasetRegistry:
    """Registry for geometric datasets used in benchmarks."""

    _datasets: dict[str, type[ShapeNetDataset]] = {
        "shapenet": ShapeNetDataset,
    }

    @classmethod
    def register_dataset(cls, name: str, dataset_class: type[ShapeNetDataset]) -> None:
        """Register a new dataset class."""
        cls._datasets[name] = dataset_class

    @classmethod
    def get_dataset(
        cls, name: str, data_path: str, config: DataConfig, *, rngs: nnx.Rngs
    ) -> ShapeNetDataset:
        """Get a dataset instance by name.

        Args:
            name: Registered name.
            data_path: Directory of the dataset.
            config: Configuration of the dataset.
            rngs: Random streams of the dataset.

        Returns:
            The dataset.

        Raises:
            ValueError: If no dataset has that name.
        """
        if name not in cls._datasets:
            raise ValueError(
                f"Dataset '{name}' not registered. Available: {list(cls._datasets.keys())}"
            )

        dataset_class = cls._datasets[name]

        return dataset_class(data_path, config, rngs=rngs)

    @classmethod
    def list_datasets(cls) -> list[str]:
        """List all registered datasets."""
        return list(cls._datasets.keys())
