import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from openaudiodrama.schema import DialogueLine, Scene, StoryManifest
from openaudiodrama.tts.azure_speech_engine import AzureSpeechTTSEngine
from openaudiodrama.tts.expressive_engine import ExpressivePodcastTTSEngine
from openaudiodrama.tts.google_cloud_engine import GoogleCloudTTSEngine
from openaudiodrama.tts.runner import run_tts_pipeline


def _dummy_wav_bytes() -> bytes:
    import io

    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_google_cloud_tts_requires_credentials_and_synthesizes_mocked(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GOOGLE_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_TTS_ACCESS_TOKEN", raising=False)

    engine_missing = GoogleCloudTTSEngine(language="hi")
    with pytest.raises(RuntimeError, match="GOOGLE_TTS_API_KEY"):
        engine_missing.synthesize("नमस्ते", "host", "neutral", tmp_path / "missing.wav")

    wav_b64 = base64.b64encode(_dummy_wav_bytes()).decode("ascii")
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({"audioContent": wav_b64}).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    engine = GoogleCloudTTSEngine(language="hi", api_key="fake-key")
    out_wav = tmp_path / "gcloud.wav"
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        res = engine.synthesize("नमस्ते", "host", "tense", out_wav, speed_multiplier=1.05)

    assert res == out_wav
    assert out_wav.exists() and out_wav.stat().st_size > 1000
    sent_req = mock_open.call_args.args[0]
    body = json.loads(sent_req.data.decode("utf-8"))
    assert body["voice"]["languageCode"] == "hi-IN"
    assert "Chirp3-HD" in body["voice"]["name"]


def test_azure_speech_tts_requires_credentials_and_builds_ssml(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)

    engine_missing = AzureSpeechTTSEngine(language="hi")
    with pytest.raises(RuntimeError, match="AZURE_SPEECH_KEY"):
        engine_missing.synthesize("नमस्ते", "host", "neutral", tmp_path / "missing.wav")

    mock_resp = MagicMock()
    mock_resp.read.return_value = _dummy_wav_bytes()
    mock_resp.__enter__.return_value = mock_resp

    engine = AzureSpeechTTSEngine(
        language="hi", speech_key="fake-azure-key", speech_region="centralindia"
    )
    out_wav = tmp_path / "azure.wav"
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        res = engine.synthesize("नमस्ते", "host", "calm", out_wav, pitch_hz=-4)

    assert res == out_wav
    assert out_wav.exists() and out_wav.stat().st_size > 1000
    sent_req = mock_open.call_args.args[0]
    ssml = sent_req.data.decode("utf-8")
    assert "hi-IN-SwaraNeural" in ssml
    assert "pitch='-4Hz'" in ssml


def test_auto_fallback_chain_google_to_azure_to_edge(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GOOGLE_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_TTS_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "fake-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")

    chain = ExpressivePodcastTTSEngine(
        language="hi",
        priority_chain=["google_cloud", "azure_speech", "edge_tts"],
    )
    out_wav = tmp_path / "chain.wav"

    # Google fails (no key) -> Azure succeeds
    with patch(
        "openaudiodrama.tts.azure_speech_engine.AzureSpeechTTSEngine.synthesize",
        return_value=out_wav,
    ) as mock_azure:
        res = chain.synthesize("नमस्ते", "host", "neutral", out_wav)
    assert res == out_wav
    assert mock_azure.called


def test_runner_per_scene_and_per_line_engine_overrides(tmp_path: Path):
    manifest = StoryManifest(
        project_name="routing_test",
        language="hi",
        scenes=[
            Scene(
                scene_id="scene_001",
                chapter=1,
                title="Cloud Scene",
                bgm_mood="tense",
                tts_engine="google_cloud",
                lines=[
                    DialogueLine(id="line_001", text="Line 1"),
                    DialogueLine(id="line_002", text="Line 2", tts_engine="edge_tts"),
                ],
            ),
            Scene(
                scene_id="scene_002",
                chapter=2,
                title="Azure Scene",
                bgm_mood="warm",
                tts_engine="azure_speech",
                lines=[DialogueLine(id="line_003", text="Line 3")],
            ),
        ],
    )
    manifest_path = tmp_path / "manifest.json"
    manifest.save(manifest_path)

    called = []

    def _fake_synth(tag):
        def _inner(*args, **kwargs):
            out = kwargs.get("output_path") or args[3]
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(_dummy_wav_bytes())
            called.append(tag)
            return Path(out)
        return _inner

    with (
        patch("openaudiodrama.tts.google_cloud_engine.GoogleCloudTTSEngine.synthesize", side_effect=_fake_synth("google_cloud")),
        patch("openaudiodrama.tts.azure_speech_engine.AzureSpeechTTSEngine.synthesize", side_effect=_fake_synth("azure_speech")),
        patch("openaudiodrama.tts.edge_tts_engine.EdgeTTSEngine.synthesize", side_effect=_fake_synth("edge_tts")),
    ):
        run_tts_pipeline(manifest_path, tmp_path / "audio", engine_name="edge_tts")

    assert called == ["google_cloud", "edge_tts", "azure_speech"]
