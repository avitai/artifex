"""Tests for geometric dataset using DataConfig."""

from pathlib import Path

import flax.nnx as nnx
import numpy as np
import pytest
import trimesh

from artifex.benchmarks.datasets.geometric import ShapeNetDataset
from artifex.generative_models.core.configuration import DataConfig, EvaluationConfig


@pytest.fixture
def rngs():
    """Standard fixture for rngs."""
    return nnx.Rngs(42)


@pytest.fixture
def shapenet_config(tmp_path):
    """Create a DataConfig for ShapeNet testing."""
    return DataConfig(
        name="shapenet_test_config",
        dataset_name="shapenet",
        data_dir=tmp_path,
        split="train",
        num_workers=2,
        metadata={
            "synsets": ["02691156"],  # Just airplane for testing
            "num_points": 1024,
            "normalize": True,
            "batch_size": 8,
            "data_source": "synthetic",  # Use synthetic data for testing
            "demo_mode": True,
            "version": "v2",
            "type": "shapenet",
        },
    )


class TestShapeNetDatasetWithDataConfig:
    """Test ShapeNetDataset with DataConfig."""

    def test_shapenet_init_with_data_configuration(self, shapenet_config, rngs):
        """Test creating ShapeNet dataset with DataConfig."""
        dataset = ShapeNetDataset(
            data_path=str(shapenet_config.data_dir), config=shapenet_config, rngs=rngs
        )

        assert isinstance(dataset.config, DataConfig)
        assert dataset.config.dataset_name == "shapenet"
        assert dataset.num_points == 1024
        assert dataset.normalize is True
        assert dataset.synsets == ["02691156"]

    def test_shapenet_rejects_dict_config(self, rngs, tmp_path):
        """Test that ShapeNetDataset rejects dict config."""
        dict_config = {
            "dataset_name": "shapenet",
            "batch_size": 32,
            "synsets": ["02691156"],
            "num_points": 2048,
        }

        with pytest.raises(TypeError, match="config must be DataConfig"):
            ShapeNetDataset(data_path=tmp_path, config=dict_config, rngs=rngs)

    def test_shapenet_rejects_evaluation_configuration(self, rngs, tmp_path):
        """Test that ShapeNetDataset rejects EvaluationConfig."""
        config = EvaluationConfig(name="eval_config", metrics=("mse",), eval_batch_size=32)

        with pytest.raises(TypeError, match="config must be DataConfig"):
            ShapeNetDataset(data_path=tmp_path, config=config, rngs=rngs)

    def test_shapenet_get_batch_uses_config(self, shapenet_config, rngs):
        """Test that get_batch uses DataConfig metadata."""
        dataset = ShapeNetDataset(
            data_path=str(shapenet_config.data_dir), config=shapenet_config, rngs=rngs
        )

        # The dataset should create synthetic data
        batch = dataset.get_batch(rngs=rngs)

        # Check batch structure
        assert "point_clouds" in batch
        assert "labels" in batch

        # Check batch size from config
        assert batch["point_clouds"].shape[0] == 8  # batch_size from metadata
        assert batch["point_clouds"].shape[1] == 1024  # num_points from metadata
        assert batch["point_clouds"].shape[2] == 3  # 3D points

    def test_shapenet_dataset_info(self, shapenet_config, rngs):
        """Test dataset info with DataConfig."""
        dataset = ShapeNetDataset(
            data_path=str(shapenet_config.data_dir), config=shapenet_config, rngs=rngs
        )

        info = dataset.get_dataset_info()

        assert info["name"] == "ShapeNet"
        assert info["num_points"] == 1024
        assert info["synsets"] == ["02691156"]
        assert info["normalize"] is True
        assert "train_size" in info
        assert "val_size" in info
        assert "test_size" in info

    def test_shapenet_uses_split_from_config(self, shapenet_config, rngs):
        """Test that dataset uses split from DataConfig."""
        # Test with train split (synthetic data always has at least 1 model in train)
        dataset = ShapeNetDataset(
            data_path=str(shapenet_config.data_dir), config=shapenet_config, rngs=rngs
        )

        # Get batch should use train split by default
        batch = dataset.get_batch(rngs=rngs)
        assert batch is not None
        assert "point_clouds" in batch


AIRPLANE = "02691156"
CAR = "02958343"
CHAIR = "03001627"


def _config(**metadata: object) -> DataConfig:
    """Return a small demo configuration."""
    return DataConfig(
        name="shapes",
        dataset_name="shapenet",
        metadata={"num_points": 32, "demo_mode": True, "models_per_synset": 4, **metadata},
    )


def _store(directory: Path, synset_id: str, model_id: str) -> None:
    """Store a box as a ShapeNet Core v2 model."""
    path = directory / synset_id / model_id / "models/model_normalized.obj"
    path.parent.mkdir(parents=True)
    trimesh.creation.box([1.0, 1.0, 1.0]).export(path)


def test_box_models_are_not_written_to_the_data_directory(tmp_path: Path) -> None:
    """A demo must not mix its box models with the shapes of a real directory."""
    ShapeNetDataset(tmp_path / "shapes", _config(data_source="synthetic"), rngs=nnx.Rngs(0))

    assert list(tmp_path.iterdir()) == []


def test_the_seed_fixes_the_dataset(tmp_path: Path) -> None:
    """The points and the splits come from the random streams of the caller only."""
    first, second, other = (
        ShapeNetDataset(tmp_path / "shapes", _config(), rngs=nnx.Rngs(seed)).data["train"]
        for seed in (0, 0, 1)
    )

    np.testing.assert_array_equal(first["point_clouds"], second["point_clouds"])
    assert first["model_ids"] == second["model_ids"]
    assert not np.array_equal(first["point_clouds"], other["point_clouds"])


def test_a_label_means_the_same_category_in_every_split(tmp_path: Path) -> None:
    """A split without some categories keeps the labels of the others."""
    config = _config(synsets=[CHAIR, AIRPLANE, CAR], models_per_synset=3)
    splits = [
        split
        for seed in range(5)
        for split in ShapeNetDataset(tmp_path / "shapes", config, rngs=nnx.Rngs(seed)).data.values()
    ]

    pairs = {
        (synset_id, int(label))
        for split in splits
        for synset_id, label in zip(split["synset_ids"], split["labels"], strict=True)
    }

    assert pairs == {(AIRPLANE, 0), (CAR, 1), (CHAIR, 2)}
    assert any(AIRPLANE not in split["synset_ids"] for split in splits if split["synset_ids"])


def test_stored_models_are_loaded_with_their_names(tmp_path: Path) -> None:
    """The directory of the official archives is read without demo mode."""
    for model_id in ("a", "b", "c"):
        _store(tmp_path, AIRPLANE, model_id)
    config = _config(synsets=[AIRPLANE], demo_mode=False, load_meshes=True)

    dataset = ShapeNetDataset(tmp_path, config, rngs=nnx.Rngs(0))

    samples = [dataset[index] for index in range(len(dataset))]
    assert {sample["model_ids"] for sample in samples} == {"a", "b", "c"}
    assert all(len(sample["meshes"].faces) == 12 for sample in samples)


def test_normalized_clouds_touch_the_unit_sphere(tmp_path: Path) -> None:
    """Each cloud has mean zero and its farthest point at distance one."""
    dataset = ShapeNetDataset(tmp_path / "shapes", _config(), rngs=nnx.Rngs(0))

    clouds = np.asarray(dataset.data["train"]["point_clouds"], np.float64)

    # Each coordinate is below 1 and was rounded to float32 once, so a mean moves by at most one
    # unit roundoff and a norm by at most sqrt(3) of them.
    roundoff = np.finfo(np.float32).eps / 2
    np.testing.assert_allclose(clouds.mean(axis=1), 0.0, atol=2 * roundoff)
    radii = np.linalg.norm(clouds, axis=2).max(axis=1)
    np.testing.assert_allclose(radii, 1.0, rtol=2 * roundoff)


def test_an_unknown_source_is_an_error(tmp_path: Path) -> None:
    """A misspelled source does not silently become another one."""
    with pytest.raises(ValueError, match="unknown data_source 'shapnet'"):
        ShapeNetDataset(tmp_path, _config(data_source="shapnet"), rngs=nnx.Rngs(0))


def test_an_unknown_category_is_an_error(tmp_path: Path) -> None:
    """A synset that ShapeNet does not have is named."""
    with pytest.raises(ValueError, match="00000000"):
        ShapeNetDataset(tmp_path, _config(synsets=["00000000"]), rngs=nnx.Rngs(0))


def test_modelnet_needs_demo_mode(tmp_path: Path) -> None:
    """ModelNet40 shapes are refused before any download when a benchmark asks for ShapeNet."""
    with pytest.raises(RuntimeError, match="demo"):
        ShapeNetDataset(
            tmp_path, _config(data_source="modelnet", demo_mode=False), rngs=nnx.Rngs(0)
        )
