"""Tests for the registry a fresh process starts with."""

import subprocess
import sys


_LIST_SHIPPED_MODALITIES = """
from flax import nnx

from artifex.generative_models.modalities.registry import get_modality, list_modalities

for name, modality_class in sorted(list_modalities().items()):
    print(name, modality_class.__name__, type(get_modality(name, rngs=nnx.Rngs(0))).__name__)
"""


def test_a_fresh_process_finds_the_shipped_modalities() -> None:
    """The registry holds the shipped modalities without a registration call."""
    result = subprocess.run(
        [sys.executable, "-c", _LIST_SHIPPED_MODALITIES],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "image ImageModality ImageModality",
        "protein ProteinModality ProteinModality",
    ]
