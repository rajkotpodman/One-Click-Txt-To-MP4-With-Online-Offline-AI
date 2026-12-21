from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from openaudiodrama.tts.edge_tts_engine import (
    EdgeTTSEngine,
    pitch_to_edge_pitch,
    resolve_edge_voice,
    scene_prosody_for_mood,
    speed_to_edge_rate,
)
from openaudiodrama.tts.expressive_engine import ExpressivePodcastTTSEngine


def test_edge_voice_and_rate_helpers():
    assert resolve_edge_voice("hi") == "hi-IN-MadhurNeural"
    assert resolve_edge_voice("gu") == "gu-IN-NiranjanNeural"
    assert speed_to_edge_rate(1.0) == "+0%"
    assert speed_to_edge_rate(0.90) == "-10%"
    assert speed_to_edge_rate(1.06) == "+6%"
    assert pitch_to_edge_pitch(4) == "+4Hz"
    assert pitch_to_edge_pitch(-6) == "-6Hz"

    r_tense, p_tense, pause_tense = scene_prosody_for_mood("tense dark suspense")
    r_calm, p_calm, pause_calm = scene_prosody_for_mood("melancholic calm sad")
    r_warm, p_warm, pause_warm = scene_prosody_for_mood("warm hopeful")
    assert r_tense > r_warm > r_calm
    assert p_tense > p_warm > p_calm
    assert pause_tense < pause_warm < pause_calm


def test_expressive_engine_falls_back_to_edge_tts_without_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GOOGLE_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_TTS_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)
    engine = ExpressivePodcastTTSEngine(language="hi")
    out_wav = tmp_path / "expr.wav"

    with patch("openaudiodrama.tts.edge_tts_engine.EdgeTTSEngine.synthesize", return_value=out_wav) as mock_fb:
        res = engine.synthesize(
            "नमस्ते",
            "host",
            "tense",
            out_wav,
            speed_multiplier=1.07,
            pitch_hz=4,
        )

    assert res == out_wav
    assert mock_fb.called
    assert mock_fb.call_args.kwargs["pitch_hz"] == 4
    assert mock_fb.call_args.kwargs["speed_multiplier"] == 1.07


def test_edge_tts_engine_retries_with_fallback_and_writes_wav(tmp_path: Path):
    calls = []

    async def fake_synth(
        text: str, voice: str, rate: str, mp3_path: Path, pitch: str = "+0Hz"
    ) -> None:
        calls.append((voice, rate, pitch))
        if len(calls) == 1:
            raise RuntimeError("transient network error")
        mp3_path.write_bytes(b"fake-mp3-bytes")

    def fake_ffmpeg(cmd, check=True, capture_output=True, text=True):
        out_wav = Path(cmd[-1])
        sf.write(str(out_wav), np.zeros(2400, dtype=np.float32), 24000, subtype="PCM_16")
        return None

    engine = EdgeTTSEngine(language="hi", max_attempts=2)
    out_wav = tmp_path / "line_001.wav"

    with (
        patch("openaudiodrama.tts.edge_tts_engine._synthesize_mp3_async", side_effect=fake_synth),
        patch("openaudiodrama.tts.edge_tts_engine.subprocess.run", side_effect=fake_ffmpeg),
        patch("openaudiodrama.tts.edge_tts_engine.time.sleep", return_value=None),
    ):
        result = engine.synthesize("नमस्ते दुनिया", "host", "neutral", out_wav)

    assert result == out_wav
    assert out_wav.exists()
    assert calls[0][0] == "hi-IN-MadhurNeural"
    assert calls[1][0] == "hi-IN-SwaraNeural"
