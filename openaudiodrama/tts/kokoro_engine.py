from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import soundfile as sf

from openaudiodrama.tts.base import BaseTTSEngine, emotion_to_speed

KOKORO_RELEASE_BASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"

VOICE_POOL = [
    "af_heart",
    "af_bella",
    "am_fenrir",
    "am_michael",
    "bf_emma",
    "bm_george",
]

EXPLICIT_VOICE_MAP: Dict[str, str] = {
    "narrator": "af_heart",
    "elena": "af_bella",
    "dr. vance": "am_fenrir",
    "dr_vance": "am_fenrir",
}


def resolve_voice(speaker: str) -> str:
    """Deterministically map a speaker name to a built-in English Kokoro voice."""
    normalized = " ".join(speaker.strip().lower().split())
    if normalized in EXPLICIT_VOICE_MAP:
        return EXPLICIT_VOICE_MAP[normalized]

    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(VOICE_POOL)
    return VOICE_POOL[idx]


def _download_file_atomic(url: str, destination: Path) -> None:
    """Download a file to a temporary path in the same directory, then atomically replace."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with urllib.request.urlopen(url, timeout=120) as response:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, destination)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class KokoroCPUEngine(BaseTTSEngine):
    """Lightweight offline CPU TTS engine powered by kokoro-onnx."""

    def __init__(self, model_dir: Path | str = Path("models/kokoro")) -> None:
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / KOKORO_MODEL_FILENAME
        self.voices_path = self.model_dir / KOKORO_VOICES_FILENAME
        self._kokoro = None

    def _ensure_models(self) -> None:
        if not self.model_path.exists() or self.model_path.stat().st_size == 0:
            url = f"{KOKORO_RELEASE_BASE_URL}/{KOKORO_MODEL_FILENAME}"
            print(f"[KokoroCPUEngine] Downloading {KOKORO_MODEL_FILENAME}...")
            _download_file_atomic(url, self.model_path)

        if not self.voices_path.exists() or self.voices_path.stat().st_size == 0:
            url = f"{KOKORO_RELEASE_BASE_URL}/{KOKORO_VOICES_FILENAME}"
            print(f"[KokoroCPUEngine] Downloading {KOKORO_VOICES_FILENAME}...")
            _download_file_atomic(url, self.voices_path)

    def _get_kokoro(self):
        if self._kokoro is None:
            self._ensure_models()
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        return self._kokoro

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

        voice = resolve_voice(speaker)
        raw_speed = emotion_to_speed(emotion) * float(speed_multiplier)
        speed = max(0.75, min(1.25, raw_speed))
        kokoro = self._get_kokoro()

        samples, sample_rate = kokoro.create(
            text,
            voice=voice,
            speed=speed,
            lang="en-us",
        )
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak > 0.99:
            audio = audio * (0.99 / peak)

        sf.write(str(output_path), audio, int(sample_rate), subtype="PCM_16")
        return output_path
