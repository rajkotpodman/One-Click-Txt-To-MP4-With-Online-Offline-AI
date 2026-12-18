from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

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
    """Lightweight CPU-only procedural 48kHz stereo hum-free ambient pad generator."""

    SAMPLE_RATE = 48000

    @staticmethod
    def _select_profile(mood: str) -> tuple[List[float], float, float]:
        lowered = mood.lower()
        if any(k in lowered for k in ("melancholic", "rain", "sad", "grief", "piano")):
            # Am9 slow melancholic pad
            return [110.0, 164.81, 220.0, 261.63, 329.63], 0.14, 950.0
        if any(k in lowered for k in ("tense", "dark", "footsteps", "locked", "danger", "strings")):
            # Dark D minor/tritone pulsing drone
            return [73.42, 110.0, 146.83, 207.65], 0.38, 750.0
        # Warm Cmaj9 cinematic pad
        return [130.81, 196.0, 246.94, 293.66, 329.63], 0.10, 1100.0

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
        t = np.linspace(0.0, dur, num_samples, endpoint=False, dtype=np.float32)

        freqs, pulse_hz, cutoff_hz = self._select_profile(mood)
        rng = np.random.default_rng(seed)

        left = np.zeros(num_samples, dtype=np.float32)
        right = np.zeros(num_samples, dtype=np.float32)

        for idx, freq in enumerate(freqs):
            detune = 1.0 + (0.0025 if idx % 2 == 0 else -0.0025)
            phase_l = float(rng.uniform(0.0, 2.0 * np.pi))
            phase_r = float(rng.uniform(0.0, 2.0 * np.pi))
            weight = 1.0 / (1.0 + 0.35 * idx)

            left += weight * np.sin(2.0 * np.pi * freq * t + phase_l)
            right += weight * np.sin(2.0 * np.pi * (freq * detune) * t + phase_r)

        # Gentle LFO movement
        lfo = 0.78 + 0.22 * np.sin(2.0 * np.pi * pulse_hz * t)
        stereo = np.stack([left * lfo, right * lfo], axis=-1).astype(np.float32)

        # Warm low-pass so BGM never masks vocal clarity
        stereo = _one_pole_lowpass(stereo, self.SAMPLE_RATE, cutoff_hz=cutoff_hz)

        # Smooth fade-in and fade-out
        fade_samples = min(int(1.0 * self.SAMPLE_RATE), num_samples // 4)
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
