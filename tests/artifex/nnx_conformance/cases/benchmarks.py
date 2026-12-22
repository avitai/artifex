"""Cases for the benchmark ``nnx.Module`` helpers and the protein dataset."""

from __future__ import annotations

import jax
from datarax.core.index_words import to_words
from flax import nnx
from substrax.testing.nnx_conformance import Case

from tests.artifex.nnx_conformance.cases.inputs import BATCH, normal, uniform


_BENCHMARKS = "artifex.benchmarks"
_METRICS = f"{_BENCHMARKS}.metrics"
_IMAGE = (16, 16, 3)

_images = uniform(_IMAGE, _IMAGE)
"""Real and generated images in [0, 1]."""


class _Predictor(nnx.Module):
    """A model the generative adapter wraps: ``__call__(x, *, rngs)``, as the adapter calls it."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(5, 4, rngs=rngs)

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        del rngs
        return self.linear(x)


class _PointCloudModel(nnx.Module):
    """A protein model the point-cloud adapter wraps: ``predict(x, *, rngs)`` to (B, P, 3)."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(5, 4 * 3, rngs=rngs)

    def predict(self, x: jax.Array, *, rngs: nnx.Rngs) -> jax.Array:
        del rngs
        return self.linear(x).reshape(x.shape[0], 4, 3)


def cases() -> dict[str, Case]:
    """Return the benchmark cases, by the qualified name of the class each builds."""

    from artifex.benchmarks.metrics import style_metrics  # noqa: PLC0415
    from artifex.benchmarks.model_adapters import (  # noqa: PLC0415
        generative,
        protein_adapters,
    )
    from artifex.data.protein import dataset  # noqa: PLC0415

    synthetic_proteins = 8
    return {
        f"{_METRICS}.style_metrics.InceptionV3Feature": Case(
            build=lambda r: style_metrics.InceptionV3Feature(rngs=r),
            inputs=uniform(_IMAGE, minval=-1.0),
        ),
        f"{_METRICS}.style_metrics._StyleLPIPS": Case(
            build=lambda r: style_metrics._StyleLPIPS(rngs=r),  # noqa: SLF001
            inputs=_images,
            call=lambda module, first, second: module.compute_distance(first, second),
        ),
        f"{_BENCHMARKS}.model_adapters.generative.NNXGenerativeModelAdapter": Case(
            build=lambda r: generative.NNXGenerativeModelAdapter(_Predictor(rngs=r)),
            inputs=normal(5),
            # predict requires rngs (generative.py:68-71), as its tests pass them.
            call=lambda module, x, *, rngs: module.predict(x, rngs=rngs),
            rng_streams=("dropout",),
        ),
        f"{_BENCHMARKS}.model_adapters.protein_adapters.ProteinPointCloudAdapter": Case(
            build=lambda r: protein_adapters.ProteinPointCloudAdapter(_PointCloudModel(rngs=r)),
            inputs=normal(5),
            call=lambda module, x, *, rngs: module.predict(x, rngs=rngs),
            rng_streams=("sample",),
        ),
        "artifex.data.protein.dataset.ProteinDataset": Case(
            # Built as create_synthetic_protein_dataset builds it, and read through get_records,
            # the traced-index path datarax's compiled pipeline uses (dataset.py:401-409).
            build=lambda r: dataset.create_synthetic_protein_dataset(
                num_proteins=synthetic_proteins, min_seq_length=5, max_seq_length=8, random_seed=0
            ),
            inputs=lambda key: (
                to_words(jax.random.randint(key, (BATCH,), 0, synthetic_proteins)),
            ),
            call=lambda module, indices: module.get_records(indices),
            is_differentiable=False,
        ),
    }


EXEMPT: dict[str, str] = {
    f"{_BENCHMARKS}.suites.stylegan3_suite.StyleGAN3Benchmark": (
        "a demo-only benchmark runner (RuntimeError without demo_mode, stylegan3_suite.py:142-149)"
        " that builds a full StyleGAN3 generator, discriminator and two datasets and whose"
        " run_training returns constants (R333) and whose discriminator crashes on its own images"
        " (R413); its networks are checked by the GAN family's cases"
    ),
}
