from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import soundfile as sf

_EMOTION_SPEED_MAP = {
    "sad": 0.90,
    "softly": 0.90,
    "whisper": 0.90,
    "tense": 1.06,
    "angry": 1.06,
    "cheerful": 1.04,
    "dramatic": 0.95,
    "neutral": 1.00,
}


def emotion_to_speed(emotion: str) -> float:
    """Map an emotion label to a deterministic TTS speaking rate."""
    return _EMOTION_SPEED_MAP.get(emotion.strip().lower(), 1.00)


class BaseTTSEngine(ABC):
    """Abstract base class for OpenAudioDrama TTS synthesis backends."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        speaker: str,
        emotion: str,
        output_path: Path,
        voice_design: str = "",
        seed: int = 42,
        speed_multiplier: float = 1.0,
    ) -> Path:
        """Synthesize speech to a WAV file at output_path and return the path."""


class DummyTTSEngine(BaseTTSEngine):
    """Zero-dependency offline TTS engine that writes a 0.4s 24kHz mono sine tone."""

    SAMPLE_RATE = 24000
    DURATION_SEC = 0.4

    def synthesize(
        self,
        text: str,
        speaker: str,
        emotion: str,
        output_path: Path,
        voice_design: str = "",
        seed: int = 42,
        speed_multiplier: float = 1.0,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        clamped_mult = max(0.75, min(1.25, float(speed_multiplier)))
        effective_duration = self.DURATION_SEC / clamped_mult
        num_samples = int(self.SAMPLE_RATE * effective_duration)
        t = np.linspace(0.0, effective_duration, num_samples, endpoint=False, dtype=np.float32)
        tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)

        sf.write(str(output_path), tone, self.SAMPLE_RATE, subtype="PCM_16")
        return output_path
