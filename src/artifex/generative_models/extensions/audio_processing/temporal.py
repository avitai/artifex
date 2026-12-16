"""Time-domain features of audio signals: energy, zero crossings, tempo and beats.

Except for ``segment_by_energy``, every method takes one signal ``[length]`` or a batch
``[batch, length]`` and returns arrays whose shape depends only on the input's shape, so it runs
under ``jit`` and ``vmap``.
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.signal import get_window
from substrax.math import safe_norm

from artifex.generative_models.core.configuration import AudioTemporalConfig
from artifex.generative_models.extensions.audio_processing.waveform import waveform_from
from artifex.generative_models.extensions.base import ModelExtension


_BEAT_NEIGHBOURHOOD = 5
"""Frames a beat must be the largest of, centred on it."""


def _autocorrelation(values: jax.Array) -> jax.Array:
    """Autocorrelation over the last axis at lags zero to its length minus one."""

    def single(signal: jax.Array) -> jax.Array:
        return jnp.correlate(signal, signal, mode="full")[signal.shape[0] - 1 :]

    return jnp.vectorize(single, signature="(n)->(n)")(values)


def _pick_beats(candidates: jax.Array, minimum_gap: jax.Array) -> jax.Array:
    """Keep each candidate frame at least ``minimum_gap`` frames after the one kept before it."""

    def step(last: jax.Array, frame: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        index, is_candidate = frame
        is_beat = is_candidate & (index - last >= minimum_gap)
        return jnp.where(is_beat, index, last), is_beat

    indices = jnp.arange(candidates.shape[0], dtype=jnp.float32)
    _, beats = jax.lax.scan(step, jnp.array(-jnp.inf), (indices, candidates))
    return beats


class TemporalAnalysis(ModelExtension):
    """Temporal pattern analysis for audio generation."""

    config: AudioTemporalConfig

    def __init__(self, config: AudioTemporalConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize temporal analysis module.

        Args:
            config: Sample rate and framing of the analysis.
            rngs: Random number generators (the analysis draws nothing).

        Raises:
            TypeError: If ``config`` is not an ``AudioTemporalConfig``.
        """
        if not isinstance(config, AudioTemporalConfig):
            raise TypeError(f"config must be AudioTemporalConfig, got {type(config).__name__}")
        super().__init__(config, rngs=rngs)

        self.sample_rate = config.sample_rate
        self.frame_length = config.frame_length
        self.hop_length = config.hop_length

    def _frames(self, signal: jax.Array, frame_length: int) -> jax.Array:
        """Cut the last axis into ``[..., frames, frame_length]``, one frame per whole window."""
        count = max(0, (signal.shape[-1] - frame_length) // self.hop_length + 1)
        starts = np.arange(count)[:, None] * self.hop_length
        return signal[..., starts + np.arange(frame_length)]

    def compute_zero_crossing_rate(self, audio: jax.Array) -> jax.Array:
        """Compute the share of neighbouring samples in each frame that change sign.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Zero crossing rate [frames] or [batch, frames]
        """
        is_negative = audio < 0
        crossings = is_negative[..., 1:] != is_negative[..., :-1]
        return jnp.mean(self._frames(crossings, self.frame_length - 1), axis=-1)

    def compute_energy(self, audio: jax.Array) -> jax.Array:
        """Compute short-time energy.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Energy [frames] or [batch, frames]
        """
        return jnp.sum(self._frames(audio, self.frame_length) ** 2, axis=-1)

    def compute_rms(self, audio: jax.Array) -> jax.Array:
        """Compute root mean square energy.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            RMS energy [frames] or [batch, frames]
        """
        frames = self._frames(audio, self.frame_length)
        return safe_norm(frames, axis=-1) / math.sqrt(self.frame_length)

    def compute_onset_strength(self, audio: jax.Array) -> jax.Array:
        """Compute onset strength, the summed rise of the magnitude spectrum between frames.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Onset strength [frames] or [batch, frames], zero for the first frame
        """
        window = np.asarray(get_window("hann", self.frame_length), dtype=np.float32)
        spectra = jnp.abs(jnp.fft.rfft(self._frames(audio, self.frame_length) * window))
        rise = jnp.sum(jnp.maximum(jnp.diff(spectra, axis=-2), 0), axis=-1)
        return jnp.pad(rise, [(0, 0)] * (rise.ndim - 1) + [(1, 0)])

    def estimate_tempo(
        self, audio: jax.Array, tempo_range: tuple[float, float] = (60, 200)
    ) -> jax.Array:
        """Estimate tempo from the strongest period of the onset strength.

        Args:
            audio: Audio signal [length] or [batch, length]
            tempo_range: Range of tempos to consider (BPM). A signal shorter than the slowest
                tempo's period is searched up to the longest period it holds.

        Returns:
            Estimated tempo in BPM [scalar] or [batch]

        Raises:
            ValueError: If the signal is too short to hold any period in the range.
        """
        onset_strength = self.compute_onset_strength(audio)
        frames_per_minute = 60 * self.sample_rate / self.hop_length
        slowest, fastest = tempo_range
        shortest_lag = max(1, math.ceil(frames_per_minute / fastest))
        longest_lag = min(math.floor(frames_per_minute / slowest), onset_strength.shape[-1] - 1)
        if longest_lag < shortest_lag:
            raise ValueError(
                f"a signal of {audio.shape[-1]} samples gives {onset_strength.shape[-1]} frames, "
                f"too few to hold a period between {slowest} and {fastest} BPM"
            )
        candidates = _autocorrelation(onset_strength)[..., shortest_lag : longest_lag + 1]
        return frames_per_minute / (jnp.argmax(candidates, axis=-1) + shortest_lag)

    def detect_beats(self, audio: jax.Array, tempo: jax.Array | None = None) -> jax.Array:
        """Mark the frames that start a beat.

        A beat is a frame whose onset strength is above the signal's mean, is the largest within
        two frames on either side, and comes at least half a beat period after the previous beat.

        Args:
            audio: Audio signal [length] or [batch, length]
            tempo: Known tempo in BPM [scalar] or [batch]; estimated when omitted

        Returns:
            One boolean per frame [frames] or [batch, frames]. Frame ``i`` starts at sample
            ``i * hop_length``.
        """
        onset_strength = self.compute_onset_strength(audio)
        if tempo is None:
            tempo = self.estimate_tempo(audio)
        half_period = 30 * self.sample_rate / self.hop_length / jnp.asarray(tempo)

        margin = _BEAT_NEIGHBOURHOOD // 2
        local_maximum = jax.lax.reduce_window(
            onset_strength,
            -jnp.inf,
            jax.lax.max,
            (1,) * (onset_strength.ndim - 1) + (_BEAT_NEIGHBOURHOOD,),
            (1,) * onset_strength.ndim,
            [(0, 0)] * (onset_strength.ndim - 1) + [(margin, margin)],
        )
        mean = jnp.mean(onset_strength, axis=-1, keepdims=True)
        candidates = (onset_strength == local_maximum) & (onset_strength > mean)
        return jnp.vectorize(_pick_beats, signature="(n),()->(n)")(candidates, half_period)

    def compute_rhythm_features(self, audio: jax.Array) -> dict[str, jax.Array]:
        """Compute complete rhythm features.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Dictionary of rhythm features
        """
        tempo = self.estimate_tempo(audio)
        return {
            "tempo": tempo,
            "onset_strength": self.compute_onset_strength(audio),
            "beats": self.detect_beats(audio, tempo),
        }

    def compute_temporal_features(self, audio: jax.Array) -> dict[str, jax.Array]:
        """Extract complete temporal features.

        Args:
            audio: Audio signal [length] or [batch, length]

        Returns:
            Dictionary of temporal features
        """
        return {
            "zero_crossing_rate": self.compute_zero_crossing_rate(audio),
            "energy": self.compute_energy(audio),
            "rms": self.compute_rms(audio),
            **self.compute_rhythm_features(audio),
        }

    def compute_pulse_clarity(self, audio: jax.Array) -> jax.Array:
        """Compute pulse clarity, the largest over the mean autocorrelation past lag zero.

        Args:
            audio: Audio signal [length] or [batch, length], at least two frames long

        Returns:
            Pulse clarity [scalar] or [batch], zero for a signal without onsets
        """
        correlation = _autocorrelation(self.compute_onset_strength(audio))[..., 1:]
        mean = jnp.mean(correlation, axis=-1)
        has_pulse = mean > 0
        return jnp.where(
            has_pulse, jnp.max(correlation, axis=-1) / jnp.where(has_pulse, mean, 1.0), 0.0
        )

    def active_frames(self, audio: jax.Array, threshold: float = 0.1) -> jax.Array:
        """Mark the frames whose energy is above a share of the signal's largest.

        Args:
            audio: Audio signal [length] or [batch, length]
            threshold: Share of the largest frame energy

        Returns:
            One boolean per frame [frames] or [batch, frames]
        """
        energy = self.compute_energy(audio)
        return energy > threshold * jnp.max(energy, axis=-1, keepdims=True, initial=0.0)

    def segment_by_energy(self, audio: jax.Array, threshold: float = 0.1) -> list[tuple[int, int]]:
        """List the runs of active frames in one signal as sample ranges.

        The number of runs depends on the signal's values, so this runs on the host. Inside a
        compiled function use :meth:`active_frames`.

        Args:
            audio: Audio signal [length]
            threshold: Share of the largest frame energy

        Returns:
            (start, end) sample indices. A run that reaches the last frame ends with the signal.

        Raises:
            ValueError: If ``audio`` is a batch.
        """
        if audio.ndim != 1:
            raise ValueError(
                f"segment_by_energy takes one signal [length], got shape {audio.shape}; signals in "
                "a batch have different numbers of segments"
            )
        active = np.asarray(self.active_frames(audio, threshold)).astype(np.int8)
        edges = np.diff(active, prepend=0, append=0)
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return [
            (
                int(start) * self.hop_length,
                audio.shape[0] if end == active.size else int(end) * self.hop_length,
            )
            for start, end in zip(starts, ends, strict=True)
        ]

    def __call__(self, inputs: Any, model_outputs: Any, **kwargs: Any) -> dict[str, Any]:
        """Extract the features of the waveform a model produced.

        Args:
            inputs: Original inputs to the model.
            model_outputs: The waveform, or a dictionary holding it as ``audio``, ``waveform`` or
                ``generated_audio``.
            **kwargs: Additional keyword arguments.

        Returns:
            The features under ``temporal_features``; empty when the extension is disabled.
        """
        del inputs, kwargs
        if not self.enabled:
            return {}
        audio = waveform_from(model_outputs)
        return {
            "temporal_features": {
                **self.compute_temporal_features(audio),
                "pulse_clarity": self.compute_pulse_clarity(audio),
                "active_frames": self.active_frames(audio),
            }
        }
