# Audio

**Module:** `artifex.benchmarks.metrics.audio`

**Source:** `src/artifex/benchmarks/metrics/audio.py`

Distances between generated and reference audio. Both metrics take two batches of waveforms of
one shape, `(batch, samples)`, and lower values are better.

## `SpectralMetric`

The spectral convergence: the norm of the difference between the magnitude spectra, divided by the
norm of the reference spectrum. Zero means equal magnitudes; the phases are not compared.
`create_spectral_metric()` builds one.

## `MelCepstralMetric`

The mel-cepstral distortion in decibels, averaged over frames. It compares cepstral coefficients 1
to 13 of the mel spectrum. Coefficient 0 is the loudness of the frame and is left out, as in
[Skerry-Ryan et al., 2018, section 4.2](https://arxiv.org/abs/1803.09047), so two signals that
differ only by a constant gain have distance zero. The frames are compared in order, without time
alignment. `create_mcd_metric()` builds one.
