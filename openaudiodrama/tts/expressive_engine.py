from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from openaudiodrama.tts.azure_speech_engine import AzureSpeechTTSEngine
from openaudiodrama.tts.base import BaseTTSEngine
from openaudiodrama.tts.edge_tts_engine import EdgeTTSEngine
from openaudiodrama.tts.google_cloud_engine import GoogleCloudTTSEngine

DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = ("google_cloud", "azure_speech", "edge_tts")


def parse_fallback_chain(raw: Optional[str]) -> List[str]:
    """Parse a comma-separated TTS priority chain (default: google_cloud,azure_speech,edge_tts)."""
    source = raw if raw is not None else os.environ.get("OPENAUDIODRAMA_TTS_PRIORITY", "")
    if not source.strip():
        return list(DEFAULT_FALLBACK_CHAIN)
    return [part.strip().lower() for part in source.split(",") if part.strip()]


class ExpressivePodcastTTSEngine(BaseTTSEngine):
    """Multi-provider TTS engine with configurable priority & auto-fallback chain."""

    def __init__(
        self,
        language: str = "hi",
        priority_chain: Optional[Sequence[str]] = None,
    ) -> None:
        self.language = language
        self.priority_chain = (
            [p.strip().lower() for p in priority_chain if p.strip()]
            if priority_chain is not None
            else parse_fallback_chain(None)
        )
        self._factories: Dict[str, Callable[[], BaseTTSEngine]] = {
            "google_cloud": lambda: GoogleCloudTTSEngine(language=self.language),
            "azure_speech": lambda: AzureSpeechTTSEngine(language=self.language),
            "edge_tts": lambda: EdgeTTSEngine(language=self.language),
        }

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

        errors: List[str] = []
        for provider_name in self.priority_chain:
            factory = self._factories.get(provider_name)
            if factory is None:
                errors.append(f"{provider_name}: unknown provider")
                continue

            try:
                backend = factory()
                res = backend.synthesize(
                    text=text,
                    speaker=speaker,
                    emotion=emotion,
                    output_path=output_path,
                    voice_design=voice_design,
                    seed=seed,
                    speed_multiplier=speed_multiplier,
                    language=language or self.language,
                    pitch_hz=pitch_hz,
                )
                print(f"[TTS SERVED] provider={provider_name} -> {output_path.name}")
                return res
            except Exception as exc:
                errors.append(f"{provider_name}: {exc}")
                print(f"[TTS FALLBACK] {provider_name} failed ({exc}); trying next provider...")

        raise RuntimeError(
            "All TTS providers in fallback chain failed: " + " | ".join(errors)
        )
