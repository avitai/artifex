# Spectral

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.audio_processing.spectral`

**Source:** `src/artifex/generative_models/extensions/audio_processing/spectral.py`

Short-time spectra, mel spectra and the features computed from them. `AudioSpectralConfig` sets
the frame, the window and the mel bands. Every method takes audio of shape `(samples,)` or
`(batch, samples)`, at least `n_fft` samples long, and compiles. Frames are centred on every
`hop_length` samples, with zeros past both ends of the signal.

## Top-Level Module Exports

- `SpectralAnalysis`

## Class APIs

### `SpectralAnalysis`

- `compute_stft()`
- `compute_spectrogram()`
- `compute_mel_spectrogram()`
- `compute_log_mel_spectrogram()`
- `compute_mfcc()`
- `compute_spectral_centroid()`
- `compute_spectral_bandwidth()`
- `compute_spectral_rolloff()`
- `inverse_mel_spectrogram()`
- `extract_spectral_features()`
