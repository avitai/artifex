"""Download ModelNet40 and store its shapes in the ShapeNet layout.

ModelNet40 (Wu et al. 2015, "3D ShapeNets: A Deep Representation for Volumetric Shapes") is a
public archive of meshes. ShapeNet itself needs a registered account.
"""

import hashlib
import logging
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath


logger = logging.getLogger(__name__)


URL = "https://modelnet.cs.princeton.edu/ModelNet40.zip"
SHA256 = "42dc3e656932e387f554e25a4eb2cc0e1a1bd3ab54606e2a9eae444c60e536ac"

# ModelNet40 class of each ShapeNet category that has one with the same meaning.
CLASS_BY_SYNSET = {
    "02691156": "airplane",
    "02808440": "bathtub",
    "02818832": "bed",
    "02828884": "bench",
    "02871439": "bookshelf",
    "02876657": "bottle",
    "02880940": "bowl",
    "02958343": "car",
    "03001627": "chair",
    "03085013": "keyboard",
    "03211117": "monitor",
    "03467517": "guitar",
    "03636649": "lamp",
    "03642806": "laptop",
    "03928116": "piano",
    "04256520": "sofa",
    "04379243": "table",
}


def download_modelnet40(directory: Path, synset_ids: Sequence[str]) -> None:
    """Store the ModelNet40 shapes of some categories as ``<synset>/<model>.off``.

    Categories already in the directory are kept, so the 2 GB archive is downloaded only when
    one is missing. The train and test shapes of the archive are stored together.

    Args:
        directory: Where to store the shapes.
        synset_ids: The ShapeNet categories to store.

    Raises:
        ValueError: If ModelNet40 has no class for a category, or the downloaded archive is not
            the expected one.
    """
    unknown = sorted(set(synset_ids) - CLASS_BY_SYNSET.keys())
    if unknown:
        raise ValueError(
            f"ModelNet40 has no class for {unknown}. Available: {sorted(CLASS_BY_SYNSET)}"
        )
    missing = {
        CLASS_BY_SYNSET[synset_id]: synset_id
        for synset_id in synset_ids
        if not (directory / synset_id).exists()
    }
    if not missing:
        return
    directory.mkdir(parents=True, exist_ok=True)
    # The workspace is on the same file system, so a category appears complete, in one rename.
    with tempfile.TemporaryDirectory(dir=directory, prefix=".modelnet40-") as name:
        workspace = Path(name)
        archive = workspace / "ModelNet40.zip"
        logger.info("Downloading %s", URL)
        with urllib.request.urlopen(URL) as response, archive.open("wb") as file:  # nosec B310
            shutil.copyfileobj(response, file)
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != SHA256:
            raise ValueError(f"{URL} has SHA-256 {digest}, expected {SHA256}")
        _extract(archive, workspace, missing)
        for synset_id in missing.values():
            (workspace / synset_id).rename(directory / synset_id)


def _extract(archive: Path, workspace: Path, synset_by_class: dict[str, str]) -> None:
    """Write the meshes of the wanted classes to ``<workspace>/<synset>/<model>.off``."""
    with zipfile.ZipFile(archive) as files:
        for member in files.namelist():
            # ModelNet40/<class>/<train or test>/<model>.off
            parts = PurePosixPath(member).parts
            if len(parts) != 4 or parts[0] != "ModelNet40" or not member.endswith(".off"):
                continue
            synset_id = synset_by_class.get(parts[1])
            if synset_id is None:
                continue
            target = workspace / synset_id / parts[3]
            target.parent.mkdir(exist_ok=True)
            with files.open(member) as source, target.open("wb") as file:
                shutil.copyfileobj(source, file)
