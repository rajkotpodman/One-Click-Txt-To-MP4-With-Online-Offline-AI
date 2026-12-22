from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import soundfile as sf

from openaudiodrama.ai_providers import (
    AIProviderConfig,
    fetch_available_models,
    load_provider_defaults,
    save_provider_defaults,
)
from openaudiodrama.tts.custom_openai_tts import CustomOpenAITTSEngine
from openaudiodrama.video import is_rich_svg


def test_fetch_available_models_online_offline_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_headers: Dict[str, str] = {}

    class _FakeResp:
        def __init__(self, body: Dict[str, Any]) -> None:
            self._body = body

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(self._body).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: float = 10.0):
        del timeout
        seen_headers.clear()
        seen_headers.update(dict(req.header_items()))
        return _FakeResp({"data": [{"id": "model-b"}, {"id": "model-a"}]})

    monkeypatch.setattr("openaudiodrama.ai_providers.urllib.request.urlopen", _fake_urlopen)

    models, msg = fetch_available_models("https://api.example.com/v1", "sk-secret-123")
    assert models == ["model-a", "model-b"]
    assert "Fetched 2 model(s)" in msg
    assert seen_headers.get("Authorization") == "Bearer sk-secret-123"

    # Offline local server without API key
    models_off, _ = fetch_available_models("http://localhost:11434/v1", "")
    assert models_off == ["model-a", "model-b"]
    assert "Authorization" not in seen_headers

    # Error handling
    def _fail_urlopen(req: Any, timeout: float = 10.0):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("openaudiodrama.ai_providers.urllib.request.urlopen", _fail_urlopen)
    empty_models, err_msg = fetch_available_models("http://localhost:11434/v1", "")
    assert empty_models == []
    assert "Could not reach" in err_msg


def test_save_and_load_provider_defaults_excludes_api_keys(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ai_providers.json"
    save_provider_defaults(
        {
            "text_llm": AIProviderConfig(
                role="text_llm",
                provider_mode="Custom AI (Any URL + API)",
                base_url="http://localhost:11434/v1",
                api_key="super-secret-key-should-not-persist",
                model="qwen2.5:14b",
            )
        },
        path=cfg_path,
    )
    raw = cfg_path.read_text(encoding="utf-8")
    assert "super-secret-key-should-not-persist" not in raw
    loaded = load_provider_defaults(cfg_path)
    assert loaded["text_llm"].base_url == "http://localhost:11434/v1"
    assert loaded["text_llm"].model == "qwen2.5:14b"
    assert loaded["text_llm"].api_key == ""


def test_custom_openai_tts_synthesizes_wav_and_handles_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = io.BytesIO()
    sr = 24000
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 0.3, int(sr * 0.3), endpoint=False))
    sf.write(buf, tone.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    captured: Dict[str, Any] = {}

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return wav_bytes

    def _fake_urlopen(req: Any, timeout: float = 60.0):
        del timeout
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    monkeypatch.setattr("openaudiodrama.tts.custom_openai_tts.urllib.request.urlopen", _fake_urlopen)

    engine = CustomOpenAITTSEngine(
        base_url="http://localhost:8880/v1",
        api_key="tok-123",
        model="kokoro",
        voice="af_sarah",
    )
    out_wav = tmp_path / "line_001.wav"
    res_path = engine.synthesize("Hello world", "host", "neutral", out_wav)
    assert res_path == out_wav
    assert out_wav.exists() and out_wav.stat().st_size > 1000
    assert captured["url"] == "http://localhost:8880/v1/audio/speech"
    assert captured["headers"].get("Authorization") == "Bearer tok-123"
    assert captured["body"]["voice"] == "af_sarah"

    # Missing base_url raises RuntimeError
    bad_engine = CustomOpenAITTSEngine(base_url="")
    with pytest.raises(RuntimeError, match="base_url is required"):
        bad_engine.synthesize("Hello", "host", "neutral", tmp_path / "bad.wav")


def test_is_rich_svg_rejects_box_only_and_accepts_multi_element_svg() -> None:
    box_only = (
        '<svg viewBox="0 0 900 780">'
        '<rect x="100" y="100" width="200" height="120"/>'
        '<rect x="400" y="100" width="200" height="120"/>'
        "</svg>"
    )
    assert not is_rich_svg(box_only)

    no_viewbox = (
        "<svg>"
        '<circle cx="10" cy="10" r="5"/><circle cx="20" cy="20" r="5"/>'
        '<circle cx="30" cy="30" r="5"/><circle cx="40" cy="40" r="5"/>'
        '<circle cx="50" cy="50" r="5"/><circle cx="60" cy="60" r="5"/>'
        "</svg>"
    )
    assert not is_rich_svg(no_viewbox)

    rich_svg = (
        '<svg viewBox="0 0 900 780" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="450" cy="390" r="210" stroke="#38BDF8" stroke-width="3" fill="none"/>'
        '<circle cx="450" cy="390" r="120" stroke="#FBBF24" stroke-width="3" fill="none"/>'
        '<ellipse cx="450" cy="390" rx="240" ry="90" stroke="#38BDF8" stroke-width="2" fill="none"/>'
        '<path d="M210 390 Q450 220 690 390" stroke="#EF4444" stroke-width="4" fill="none"/>'
        '<line x1="210" y1="390" x2="690" y2="390" stroke="#F8FAFC" stroke-width="2"/>'
        '<polygon points="450,280 520,390 450,500 380,390" stroke="#38BDF8" stroke-width="3" fill="none"/>'
        "</svg>"
    )
    assert is_rich_svg(rich_svg)
