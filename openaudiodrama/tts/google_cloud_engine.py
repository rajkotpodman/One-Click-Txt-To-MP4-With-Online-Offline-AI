from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, Optional

from openaudiodrama.tts.base import BaseTTSEngine, emotion_to_speed

_DEFAULT_VOICES: Dict[str, str] = {
    "hi": "hi-IN-Chirp3-HD-Aoede",
    "gu": "gu-IN-Wavenet-A",
    "en": "en-US-Chirp3-HD-Aoede",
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


class GoogleCloudTTSEngine(BaseTTSEngine):
    """Google Cloud TTS engine supporting Chirp 3: HD and Neural2 hi-IN voices."""

    ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"

    def __init__(
        self,
        language: str = "hi",
        voice_name: Optional[str] = None,
        api_key: Optional[str] = None,
        access_token: Optional[str] = None,
    ) -> None:
        self.language = language
        self.voice_name = voice_name or os.environ.get("GOOGLE_TTS_VOICE", "").strip() or None
        self.api_key = (
            api_key
            or os.environ.get("GOOGLE_TTS_API_KEY", "").strip()
            or os.environ.get("GOOGLE_CLOUD_TTS_API_KEY", "").strip()
            or None
        )
        self.access_token = (
            access_token
            or os.environ.get("GOOGLE_TTS_ACCESS_TOKEN", "").strip()
            or None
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

        if not self.api_key and not self.access_token:
            raise RuntimeError(
                "GoogleCloudTTSEngine requires GOOGLE_TTS_API_KEY (or GOOGLE_TTS_ACCESS_TOKEN)."
            )

        lang_short = (language or self.language).strip().lower().split("-")[0] or "hi"
        lang_code = _LANG_CODE_MAP.get(lang_short, f"{lang_short}-IN")
        voice = self.voice_name or _DEFAULT_VOICES.get(lang_short, f"{lang_code}-Neural2-A")

        speaking_rate = max(0.5, min(2.0, emotion_to_speed(emotion) * float(speed_multiplier)))
        audio_config: Dict[str, object] = {
            "audioEncoding": "LINEAR16",
            "sampleRateHertz": 24000,
            "speakingRate": round(speaking_rate, 3),
        }
        # Chirp3-HD voices ignore/reject pitch in some regions; only set pitch for Neural2/Wavenet
        if "chirp" not in voice.lower() and pitch_hz:
            audio_config["pitch"] = max(-20.0, min(20.0, float(pitch_hz) / 2.0))

        payload = json.dumps(
            {
                "input": {"text": text},
                "voice": {"languageCode": lang_code, "name": voice},
                "audioConfig": audio_config,
            }
        ).encode("utf-8")

        url = f"{self.ENDPOINT}?key={self.api_key}" if self.api_key else self.ENDPOINT
        headers = {"Content-Type": "application/json"}
        if self.access_token and not self.api_key:
            headers["Authorization"] = f"Bearer {self.access_token}"

        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"GoogleCloudTTSEngine request failed: {exc}") from exc

        audio_b64 = data.get("audioContent")
        if not audio_b64:
            raise RuntimeError("GoogleCloudTTSEngine response missing 'audioContent'.")

        output_path.write_bytes(base64.b64decode(audio_b64))
        return output_path
