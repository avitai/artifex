# Temporal

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.audio_processing.temporal`

**Source:** `src/artifex/generative_models/extensions/audio_processing/temporal.py`

Energy, onset and rhythm features of a waveform. `AudioTemporalConfig` sets the sample rate and
the frame. Every method but `segment_by_energy()` takes audio of shape `(samples,)` or
`(batch, samples)` and compiles. `segment_by_energy()` takes one signal and returns a Python list,
whose length depends on the data.

## Top-Level Module Exports

- `TemporalAnalysis`

## Class APIs

### `TemporalAnalysis`

- `compute_zero_crossing_rate()`
- `compute_energy()`
- `compute_rms()`
- `estimate_tempo()`
- `compute_onset_strength()`
- `detect_beats()`
- `compute_rhythm_features()`
- `compute_temporal_features()`
- `compute_pulse_clarity()`
- `active_frames()`
- `segment_by_energy()`
