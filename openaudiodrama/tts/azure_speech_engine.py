from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Dict, Optional
from xml.sax.saxutils import escape

from openaudiodrama.tts.base import BaseTTSEngine, emotion_to_speed

_DEFAULT_VOICES: Dict[str, str] = {
    "hi": "hi-IN-SwaraNeural",
    "gu": "gu-IN-DhwaniNeural",
    "mr": "mr-IN-AarohiNeural",
    "en": "en-US-JennyNeural",
}

_LANG_CODE_MAP: Dict[str, str] = {
    "hi": "hi-IN",
    "gu": "gu-IN",
    "mr": "mr-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "bn": "bn-IN",
    "en": "en-US",
}


class AzureSpeechTTSEngine(BaseTTSEngine):
    """Azure AI Speech (F0 Neural) TTS engine with SSML prosody support."""

    def __init__(
        self,
        language: str = "hi",
        voice_name: Optional[str] = None,
        speech_key: Optional[str] = None,
        speech_region: Optional[str] = None,
    ) -> None:
        self.language = language
        self.voice_name = voice_name or os.environ.get("AZURE_SPEECH_VOICE", "").strip() or None
        self.speech_key = speech_key or os.environ.get("AZURE_SPEECH_KEY", "").strip() or None
        self.speech_region = (
            speech_region or os.environ.get("AZURE_SPEECH_REGION", "").strip() or None
        )

    @staticmethod
    def build_ssml(
        text: str,
        lang_code: str,
        voice: str,
        rate_pct: int,
        pitch_hz: int,
    ) -> str:
        rate_str = f"+{rate_pct}%" if rate_pct >= 0 else f"{rate_pct}%"
        pitch_str = f"+{pitch_hz}Hz" if pitch_hz >= 0 else f"{pitch_hz}Hz"
        return (
            f"<speak version='1.0' xml:lang='{escape(lang_code)}'>"
            f"<voice name='{escape(voice)}'>"
            f"<prosody rate='{rate_str}' pitch='{pitch_str}'>"
            f"{escape(text)}"
            f"</prosody></voice></speak>"
        )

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

        if not self.speech_key or not self.speech_region:
            raise RuntimeError(
                "AzureSpeechTTSEngine requires AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            )

        lang_short = (language or self.language).strip().lower().split("-")[0] or "hi"
        lang_code = _LANG_CODE_MAP.get(lang_short, f"{lang_short}-IN")
        voice = self.voice_name or _DEFAULT_VOICES.get(lang_short, "hi-IN-SwaraNeural")

        speed = max(0.75, min(1.25, emotion_to_speed(emotion) * float(speed_multiplier)))
        rate_pct = int(round((speed - 1.0) * 100))
        clamped_pitch = max(-25, min(25, int(pitch_hz)))

        ssml = self.build_ssml(
            text=text,
            lang_code=lang_code,
            voice=voice,
            rate_pct=rate_pct,
            pitch_hz=clamped_pitch,
        ).encode("utf-8")

        url = f"https://{self.speech_region}.tts.speech.microsoft.com/cognitiveservices/v1"
        headers = {
            "Ocp-Apim-Subscription-Key": self.speech_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm",
            "User-Agent": "OpenAudioDrama",
        }
        req = urllib.request.Request(url, data=ssml, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                wav_bytes = resp.read()
        except Exception as exc:
            raise RuntimeError(f"AzureSpeechTTSEngine request failed: {exc}") from exc

        if not wav_bytes:
            raise RuntimeError("AzureSpeechTTSEngine returned empty audio bytes.")
        output_path.write_bytes(wav_bytes)
        return output_path
