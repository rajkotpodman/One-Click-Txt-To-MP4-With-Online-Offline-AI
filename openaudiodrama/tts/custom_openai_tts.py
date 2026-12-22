from __future__ import annotations

import io
import json
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin
from openaudiodrama.tts.base import BaseTTSEngine, emotion_to_speed


class CustomOpenAITTSEngine(BaseTTSEngine):
    """Generic OpenAI-compatible TTS adapter supporting POST <base_url>/audio/speech."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "tts-1",
        voice: str = "alloy",
        response_format: str = "wav",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.model = (model or "tts-1").strip()
        self.voice = (voice or "alloy").strip()
        self.response_format = (response_format or "wav").strip().lower()
        self.timeout = float(timeout)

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
        del speaker, voice_design, seed
        if not self.base_url:
            raise RuntimeError("Custom TTS base_url is required.")

        endpoint = f"{self.base_url}/audio/speech"
        speed = max(0.75, min(1.25, emotion_to_speed(emotion) * float(speed_multiplier)))
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": self.response_format,
            "speed": round(speed, 2),
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "OpenAudioDrama/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                audio_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"Custom TTS HTTP {exc.code} at {endpoint}: {exc.reason}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Custom TTS request failed at {endpoint}: {exc}") from exc

        if not audio_bytes:
            raise RuntimeError(f"Custom TTS returned empty audio from {endpoint}")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_normalized_wav(audio_bytes, output_path)
        return output_path

    def _write_normalized_wav(self, audio_bytes: bytes, output_path: Path) -> None:
        """Decode WAV directly via soundfile, or transcode MP3/FLAC/OGG via FFmpeg to 24kHz mono WAV."""
        try:
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if sr != 24000:
                new_len = max(1, int(round(len(data) * 24000 / sr)))
                data = np.interp(
                    np.linspace(0.0, 1.0, new_len, endpoint=False),
                    np.linspace(0.0, 1.0, len(data), endpoint=False),
                    data,
                ).astype(np.float32)
            sf.write(str(output_path), data, 24000, subtype="PCM_16")
            return
        except Exception:
            pass

        with tempfile.TemporaryDirectory(prefix="oad_ctts_") as tmp_dir:
            raw_file = Path(tmp_dir) / f"raw.{self.response_format}"
            raw_file.write_bytes(audio_bytes)
            ffmpeg_bin = get_ffmpeg_bin()
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(raw_file),
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-c:a",
                    "pcm_s16le",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not output_path.exists():
                raise RuntimeError(
                    f"FFmpeg failed to convert Custom TTS audio: {(proc.stderr or '')[-400:]}"
                )
