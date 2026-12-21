from __future__ import annotations

import asyncio
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin
from openaudiodrama.tts.base import BaseTTSEngine, emotion_to_speed

_LANGUAGE_VOICE_MAP: Dict[str, str] = {
    "hi": "hi-IN-MadhurNeural",
    "gu": "gu-IN-NiranjanNeural",
    "mr": "mr-IN-ManoharNeural",
    "ta": "ta-IN-ValluvarNeural",
    "te": "te-IN-MohanNeural",
    "bn": "bn-IN-BashkarNeural",
    "en": "en-US-AndrewNeural",
}

_FALLBACK_VOICE_MAP: Dict[str, str] = {
    "hi": "hi-IN-SwaraNeural",
    "gu": "gu-IN-DhwaniNeural",
    "en": "en-US-AriaNeural",
}


def resolve_edge_voice(language: str = "hi", speaker: str = "host") -> str:
    """Resolve an Edge TTS neural voice for a language."""
    norm_lang = language.strip().lower().split("-")[0] or "hi"
    return _LANGUAGE_VOICE_MAP.get(norm_lang, "hi-IN-MadhurNeural")


def speed_to_edge_rate(speed: float) -> str:
    """Convert a float speed multiplier (e.g. 0.90, 1.06) to Edge TTS rate string."""
    pct = int(round((float(speed) - 1.0) * 100))
    pct = max(-30, min(30, pct))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def pitch_to_edge_pitch(pitch_hz: int) -> str:
    """Convert an integer Hz offset to Edge TTS pitch string (e.g. '+4Hz', '-6Hz')."""
    clamped = max(-25, min(25, int(pitch_hz)))
    return f"+{clamped}Hz" if clamped >= 0 else f"{clamped}Hz"


def scene_prosody_for_mood(bgm_mood: str) -> tuple[float, int, int]:
    """Return (rate, pitch_hz, inter_line_pause_ms) tuned for scene mood."""
    lowered = bgm_mood.lower()
    if any(k in lowered for k in ("tense", "suspense", "dark", "danger")):
        return (1.07, 4, 320)
    if any(k in lowered for k in ("calm", "sad", "melancholic", "rain")):
        return (0.92, -6, 650)
    return (0.98, 0, 450)


async def _synthesize_mp3_async(
    text: str, voice: str, rate: str, mp3_path: Path, pitch: str = "+0Hz"
) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(str(mp3_path))


def _run_async(coro) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return

    # If an event loop is already running (e.g. Gradio/Jupyter), run in a worker thread.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, coro).result()


class EdgeTTSEngine(BaseTTSEngine):
    """Lightweight CPU-friendly neural TTS engine via Microsoft Edge TTS (hi-IN-MadhurNeural)."""

    def __init__(
        self,
        language: str = "hi",
        voice: Optional[str] = None,
        max_attempts: int = 3,
    ) -> None:
        self.language = language
        self.voice = voice
        self.max_attempts = max(1, int(max_attempts))

    def synthesize(
        self,
        text: str,
        speaker: str,
        emotion: str,
        output_path: Path,
        voice_design: str = "",
        seed: int = 42,
        speed_multiplier: float = 1.0,
        language: Optional[str] = None,
        pitch_hz: int = 0,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        active_lang = language or self.language
        primary_voice = self.voice or resolve_edge_voice(active_lang, speaker)
        fallback_voice = _FALLBACK_VOICE_MAP.get(
            active_lang.strip().lower().split("-")[0], primary_voice
        )

        speed = max(0.75, min(1.25, emotion_to_speed(emotion) * float(speed_multiplier)))
        rate = speed_to_edge_rate(speed)
        pitch = pitch_to_edge_pitch(pitch_hz)
        ffmpeg_bin = get_ffmpeg_bin()

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_attempts):
            chosen_voice = primary_voice if attempt < self.max_attempts - 1 else fallback_voice
            tmp_mp3: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=output_path.parent,
                    prefix=f".{output_path.stem}.",
                    suffix=".mp3",
                    delete=False,
                ) as tmp_f:
                    tmp_mp3 = Path(tmp_f.name)

                _run_async(_synthesize_mp3_async(text, chosen_voice, rate, tmp_mp3, pitch=pitch))
                if not tmp_mp3.exists() or tmp_mp3.stat().st_size == 0:
                    raise RuntimeError("edge-tts produced an empty MP3 file.")

                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        str(tmp_mp3),
                        "-ar",
                        "24000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(output_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return output_path
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_attempts - 1:
                    time.sleep(1.0 * (attempt + 1))
            finally:
                if tmp_mp3 is not None and tmp_mp3.exists():
                    tmp_mp3.unlink(missing_ok=True)

        raise RuntimeError(f"EdgeTTSEngine failed after {self.max_attempts} attempts: {last_exc}")
