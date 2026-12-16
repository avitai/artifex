"""Labelled 3D shapes: read from a directory, or made in memory.

Needs the ``benchmarks`` extra.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from artifex.utils.extras import missing_extra


try:
    import trimesh
except ImportError as error:
    raise missing_extra("trimesh", "benchmarks") from error


MESH_SUFFIXES = frozenset({".obj", ".off", ".ply"})


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """One labelled shape.

    Attributes:
        synset_id: WordNet synset of its category.
        model_id: Name of the shape, unique within its category.
        mesh: Its surface.
    """

    synset_id: str
    model_id: str
    mesh: trimesh.Trimesh


def read_shapes(directory: Path, synset_ids: Sequence[str]) -> Iterator[Shape]:
    """Read the shapes of some categories from a directory in the ShapeNet layout.

    The layout is ``<synset>/<model>/...``, with one mesh file anywhere below the directory of
    the model, or ``<synset>/<model>.<suffix>``.

    Args:
        directory: The directory.
        synset_ids: The categories to read.

    Yields:
        The shapes, in the order of their paths.

    Raises:
        FileNotFoundError: If the directory has no mesh file for one of the categories.
    """
    for synset_id in synset_ids:
        category = directory / synset_id
        paths = sorted(path for path in category.rglob("*") if path.suffix in MESH_SUFFIXES)
        if not paths:
            raise FileNotFoundError(f"no .obj, .off or .ply file for {synset_id} in {category}")
        for path in paths:
            yield Shape(
                synset_id=synset_id,
                model_id=Path(path.relative_to(category).parts[0]).stem,
                mesh=trimesh.load_mesh(path),
            )


def sample_points(shape: Shape, count: int, random: np.random.Generator) -> np.ndarray:
    """Draw points from the surface of a shape, uniform by area.

    Args:
        shape: The shape.
        count: Number of points.
        random: Source of the draw.

    Returns:
        Points with shape ``(count, 3)``.

    Raises:
        ValueError: If the mesh has no faces or has non-finite coordinates.
    """
    name = f"{shape.synset_id}/{shape.model_id}"
    if len(shape.mesh.faces) == 0:
        raise ValueError(f"shape {name} has no faces")
    points = np.asarray(trimesh.sample.sample_surface(shape.mesh, count, seed=random)[0])
    if not np.isfinite(points).all():
        raise ValueError(f"shape {name} has non-finite coordinates")
    return points


def synthetic_shapes(
    categories: Mapping[str, str], count: int, random: np.random.Generator
) -> Iterator[Shape]:
    """Build box models of airplanes, cars and chairs, and a box for every other category.

    Args:
        categories: Name of each category by its synset.
        count: Number of shapes of each category.
        random: Source of the noise on the vertices.

    Yields:
        The shapes. They come in five sizes.
    """
    for synset_id, name in categories.items():
        build = _BUILDERS.get(name, _box)
        for variant in range(count):
            scale = 1.0 + (variant % 5) * 0.2
            mesh = build(scale)
            mesh.vertices = mesh.vertices + random.normal(0.0, 0.02 * scale, mesh.vertices.shape)
            yield Shape(synset_id=synset_id, model_id=f"synthetic_{variant:03d}", mesh=mesh)


def _block(extents: Sequence[float], center: Sequence[float] = (0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    """Return a box with the given side lengths and center."""
    block = trimesh.creation.box(extents=extents)
    block.apply_translation(center)
    return block


def _box(scale: float) -> trimesh.Trimesh:
    """Return a box stretched along the first axis."""
    return _block([scale, 1.0, 1.0])


def _airplane(scale: float) -> trimesh.Trimesh:
    """Return a fuselage, a wing and a vertical fin."""
    return trimesh.util.concatenate(
        [
            _block([4.0 * scale, 0.5, 0.6]),
            _block([1.5, 3.0 * scale, 0.1]),
            _block([0.5, 0.3, 1.2], center=[1.5 * scale, 0.0, 0.5]),
        ]
    )


def _car(scale: float) -> trimesh.Trimesh:
    """Return a body and a roof."""
    return trimesh.util.concatenate(
        [
            _block([3.0 * scale, 1.5, 1.0]),
            _block([2.0 * scale, 1.5, 0.8], center=[0.0, 0.0, 0.9]),
        ]
    )


def _chair(scale: float) -> trimesh.Trimesh:
    """Return a seat, a backrest and four legs."""
    legs = [
        _block([0.05, 0.05, 1.0], center=[x * scale, y * scale, -0.5 * scale])
        for x in (-0.4, 0.4)
        for y in (-0.4, 0.4)
    ]
    return trimesh.util.concatenate(
        [
            _block([scale, 1.0, 0.1]),
            _block([0.1, 1.0, 1.2 * scale], center=[0.45 * scale, 0.0, 0.6 * scale]),
            *legs,
        ]
    )


_BUILDERS: dict[str, Callable[[float], trimesh.Trimesh]] = {
    "airplane": _airplane,
    "car": _car,
    "chair": _chair,
}
