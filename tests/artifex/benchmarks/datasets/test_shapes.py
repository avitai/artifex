"""Shapes read from a directory, made in memory, or taken from the ModelNet40 archive."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from artifex.benchmarks.datasets import modelnet
from artifex.benchmarks.datasets.shapes import read_shapes, sample_points, Shape, synthetic_shapes


AIRPLANE = "02691156"
CHAIR = "03001627"
TRIANGLE = "3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_models_are_named_after_their_directory(tmp_path: Path) -> None:
    """Every ShapeNet model file has the same name, so the directory tells the models apart."""
    for model in ("b", "a"):
        _write(tmp_path / AIRPLANE / model / "models/model_normalized.off", "OFF\n" + TRIANGLE)
    _write(tmp_path / CHAIR / "chair_0001.off", "OFF\n" + TRIANGLE)

    shapes = list(read_shapes(tmp_path, [AIRPLANE, CHAIR]))

    assert [(shape.synset_id, shape.model_id) for shape in shapes] == [
        (AIRPLANE, "a"),
        (AIRPLANE, "b"),
        (CHAIR, "chair_0001"),
    ]


def test_a_category_without_files_is_an_error(tmp_path: Path) -> None:
    """A missing category is named instead of being left out of the dataset."""
    _write(tmp_path / AIRPLANE / "a.off", "OFF\n" + TRIANGLE)

    with pytest.raises(FileNotFoundError, match=CHAIR):
        list(read_shapes(tmp_path, [AIRPLANE, CHAIR]))


def test_synthetic_shapes_follow_the_seed() -> None:
    """The same seed builds the same meshes, and another seed builds others."""

    def vertices(seed: int) -> np.ndarray:
        shapes = synthetic_shapes({CHAIR: "chair"}, 2, np.random.default_rng(seed))
        return np.concatenate([shape.mesh.vertices for shape in shapes])

    np.testing.assert_array_equal(vertices(0), vertices(0))
    assert not np.array_equal(vertices(0), vertices(1))


def test_points_lie_on_the_surface() -> None:
    """The points of a unit box are on its faces."""
    shape = Shape(synset_id=CHAIR, model_id="box", mesh=trimesh.creation.box([2.0, 2.0, 2.0]))

    points = sample_points(shape, 64, np.random.default_rng(0))

    assert points.shape == (64, 3)
    np.testing.assert_allclose(np.abs(points).max(axis=1), 1.0, rtol=4 * np.finfo(np.float64).eps)


def test_a_shape_without_faces_is_an_error() -> None:
    """A model file without faces is named."""
    shape = Shape(synset_id=CHAIR, model_id="empty", mesh=trimesh.Trimesh())

    with pytest.raises(ValueError, match="03001627/empty"):
        sample_points(shape, 16, np.random.default_rng(0))


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Serve a small archive with the layout of ModelNet40, with one of its broken headers."""
    path = tmp_path / "source/ModelNet40.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w") as files:
        files.writestr("ModelNet40/airplane/train/airplane_0001.off", "OFF\n" + TRIANGLE)
        files.writestr("ModelNet40/airplane/test/airplane_0002.off", "OFF" + TRIANGLE)
        files.writestr("ModelNet40/chair/train/chair_0001.off", "OFF\n" + TRIANGLE)
        files.writestr("__MACOSX/ModelNet40/chair/train/._chair_0001.off", "metadata")
    monkeypatch.setattr(modelnet, "URL", path.as_uri())
    monkeypatch.setattr(modelnet, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_modelnet_shapes_are_stored_by_category(tmp_path: Path, archive: Path) -> None:
    """Only the wanted categories are stored, and the loader reads them."""
    directory = tmp_path / "shapes"

    modelnet.download_modelnet40(directory, [AIRPLANE])

    assert [path.name for path in directory.iterdir()] == [AIRPLANE]
    shapes = list(read_shapes(directory, [AIRPLANE]))
    assert [shape.model_id for shape in shapes] == ["airplane_0001", "airplane_0002"]
    assert all(len(shape.mesh.faces) == 1 for shape in shapes)


def test_stored_modelnet_categories_are_not_downloaded_again(tmp_path: Path, archive: Path) -> None:
    """The archive is read only when a category is missing."""
    directory = tmp_path / "shapes"
    modelnet.download_modelnet40(directory, [AIRPLANE])
    archive.unlink()

    modelnet.download_modelnet40(directory, [AIRPLANE])

    assert (directory / AIRPLANE / "airplane_0001.off").is_file()


def test_another_archive_is_refused(
    tmp_path: Path, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive with another checksum leaves nothing behind."""
    monkeypatch.setattr(modelnet, "SHA256", "0" * 64)
    directory = tmp_path / "shapes"

    with pytest.raises(ValueError, match="SHA-256"):
        modelnet.download_modelnet40(directory, [AIRPLANE])

    assert list(directory.iterdir()) == []


def test_a_category_modelnet_lacks_is_an_error(tmp_path: Path) -> None:
    """A telephone is refused before any download."""
    with pytest.raises(ValueError, match="04401088"):
        modelnet.download_modelnet40(tmp_path, ["04401088"])
