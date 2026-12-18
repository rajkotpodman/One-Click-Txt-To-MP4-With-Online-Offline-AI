from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf


class BaseBGMEngine(ABC):
    """Abstract base class for pluggable background music generators."""

    @abstractmethod
    def generate_bgm(
        self,
        mood: str,
        duration_sec: float,
        output_path: Path,
        lora: Optional[str] = None,
        seed: int = 42,
    ) -> Path:
        """Generate a stereo BGM WAV file of duration_sec at output_path."""


def _one_pole_lowpass(stereo: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Simple pure-NumPy one-pole IIR low-pass filter to keep BGM warm under speech."""
    if stereo.size == 0:
        return stereo
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / float(sr)
    alpha = dt / (rc + dt)

    out = np.empty_like(stereo)
    prev = stereo[0].copy()
    out[0] = prev
    for idx in range(1, stereo.shape[0]):
        prev = prev + alpha * (stereo[idx] - prev)
        out[idx] = prev
    return out


class ProceduralAmbientBGMEngine(BaseBGMEngine):
    """Lightweight CPU-only procedural 48kHz stereo hum-free ambient note/arpeggio generator."""

    SAMPLE_RATE = 48000

    @staticmethod
    def _select_mood_pattern(mood: str) -> Tuple[str, List[float], float, float, float]:
        """Return (mode, note_freqs, step_sec, decay_sec, cutoff_hz) without continuous hum."""
        lowered = mood.lower()
        if any(k in lowered for k in ("melancholic", "rain", "sad", "grief", "piano")):
            # Slow Am9 minor chord & gentle plucked notes
            return ("sad", [220.0, 261.63, 329.63, 392.0, 246.94, 196.0], 1.15, 1.4, 1100.0)
        if any(k in lowered for k in ("tense", "dark", "footsteps", "locked", "danger", "strings")):
            # Suspense D minor / tritone arpeggio + subtle gated low pulse
            return ("tense", [146.83, 174.61, 207.65, 220.0, 174.61, 130.81], 0.42, 0.55, 950.0)
        # Warm Cmaj9 cinematic arpeggio
        return ("warm", [261.63, 329.63, 392.0, 493.88, 293.66, 392.0], 0.85, 1.1, 1250.0)

    def generate_bgm(
        self,
        mood: str,
        duration_sec: float,
        output_path: Path,
        lora: Optional[str] = None,
        seed: int = 42,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        dur = max(1.0, float(duration_sec))
        num_samples = int(round(dur * self.SAMPLE_RATE))
        mode, notes, step_sec, decay_sec, cutoff_hz = self._select_mood_pattern(mood)

        left = np.zeros(num_samples, dtype=np.float32)
        right = np.zeros(num_samples, dtype=np.float32)

        step_samples = max(1, int(round(step_sec * self.SAMPLE_RATE)))
        note_len = int(round(decay_sec * self.SAMPLE_RATE))
        attack_samples = max(1, int(round(0.025 * self.SAMPLE_RATE)))

        t_note = np.linspace(0.0, decay_sec, note_len, endpoint=False, dtype=np.float32)
        env = np.exp(-3.8 * t_note / max(0.1, decay_sec)).astype(np.float32)
        env[: min(attack_samples, note_len)] *= np.linspace(
            0.0, 1.0, min(attack_samples, note_len), dtype=np.float32
        )

        rng = np.random.default_rng(seed)
        step_idx = 0
        pos = 0
        while pos < num_samples:
            freq = notes[step_idx % len(notes)]
            end = min(num_samples, pos + note_len)
            seg_len = end - pos
            seg_t = t_note[:seg_len]
            seg_env = env[:seg_len]

            # Warm fundamental + gentle octave/fifth harmonic (no continuous hum)
            tone = (
                0.75 * np.sin(2.0 * np.pi * freq * seg_t)
                + 0.25 * np.sin(2.0 * np.pi * (freq * 2.0) * seg_t)
            ) * seg_env

            if mode == "tense" and step_idx % 2 == 0:
                # Subtle gated low pulse on downbeats
                pulse_env = np.exp(-8.0 * seg_t).astype(np.float32)
                tone += 0.35 * np.sin(2.0 * np.pi * (freq * 0.5) * seg_t) * pulse_env

            pan = 0.5 + float(rng.uniform(-0.22, 0.22))
            left[pos:end] += tone * (1.0 - pan)
            right[pos:end] += tone * pan

            pos += step_samples
            step_idx += 1

        stereo = np.stack([left, right], axis=-1).astype(np.float32)
        stereo = _one_pole_lowpass(stereo, self.SAMPLE_RATE, cutoff_hz=cutoff_hz)

        # Smooth outer fade-in / fade-out
        fade_samples = min(int(0.8 * self.SAMPLE_RATE), num_samples // 4)
        if fade_samples > 0:
            ramp_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)[:, None]
            ramp_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)[:, None]
            stereo[:fade_samples] *= ramp_in
            stereo[-fade_samples:] *= ramp_out

        # Normalize to -18 dBFS RMS
        rms = float(np.sqrt(np.mean(stereo ** 2)))
        target_rms = 10.0 ** (-18.0 / 20.0)
        if rms > 1e-6:
            stereo = stereo * (target_rms / rms)
        peak = float(np.max(np.abs(stereo)))
        if peak > 0.95:
            stereo = stereo * (0.95 / peak)

        sf.write(str(output_path), stereo, self.SAMPLE_RATE, subtype="PCM_16")
        return output_path


def _get_acestep_engine() -> BaseBGMEngine:
    from openaudiodrama.audio.acestep_bgm import AceStepBGMEngine

    return AceStepBGMEngine()


BGM_ENGINE_REGISTRY = {
    "procedural": ProceduralAmbientBGMEngine,
    "acestep_gpu": _get_acestep_engine,
}


def get_bgm_engine(engine_name: str) -> BaseBGMEngine:
    """Return an instantiated BGM engine from BGM_ENGINE_REGISTRY."""
    normalized = engine_name.strip().lower()
    factory = BGM_ENGINE_REGISTRY.get(normalized)
    if factory is None:
        raise ValueError(f"Unsupported BGM engine: {engine_name!r}")
    return factory()


def build_bgm_engine(engine_name: str) -> BaseBGMEngine:
    """Factory returning a BGM engine by name ('procedural' or 'acestep_gpu')."""
    return get_bgm_engine(engine_name)
