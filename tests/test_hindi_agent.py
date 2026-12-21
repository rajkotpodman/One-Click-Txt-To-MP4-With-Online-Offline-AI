import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from openaudiodrama.agent.auth import (
    get_provider_key,
    is_valid_gemini_key_format,
    load_saved_credentials,
    save_credentials,
    validate_gemini_key,
    validate_groq_key,
)
from openaudiodrama.agent.autopilot import run_autopilot
from openaudiodrama.agent.script_expander import _call_gemini, expand_hindi_script


def test_expand_hindi_script_gemini_and_groq_auto_fallback(tmp_path: Path, monkeypatch):
    src = tmp_path / "raw_hi.txt"
    src.write_text("पहली लाइन।\nदूसरी लाइन।\n", encoding="utf-8")

    # 1. Explicit Gemini with valid AIza key path
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGeminiKey")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    out_gem = tmp_path / "gem_expanded.txt"
    with patch(
        "openaudiodrama.agent.script_expander._call_gemini",
        return_value="1. मानव जैसी पहली लाइन।\n2. दूसरी और तीसरी लाइन।\nतीसरी लाइन।",
    ) as mock_gem:
        res_gem = expand_hindi_script(src, out_gem, provider="gemini", target_lines=3)
    assert res_gem == out_gem
    assert mock_gem.called
    assert len(out_gem.read_text(encoding="utf-8").splitlines()) == 3

    # 2. Auto mode skips rejected AQ. Gemini key and uses Groq cleanly
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.rejected-key")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_groq_key")
    out_groq = tmp_path / "groq_expanded.txt"
    with (
        patch(
            "openaudiodrama.agent.script_expander._call_gemini",
            side_effect=AssertionError("AQ. key must be skipped in auto mode"),
        ),
        patch(
            "openaudiodrama.agent.script_expander._call_groq",
            return_value="ग्रोक की पहली लाइन।\nग्रोक की दूसरी लाइन।",
        ) as mock_groq,
    ):
        res_groq = expand_hindi_script(src, out_groq, provider="auto")
    assert res_groq == out_groq
    assert mock_groq.called
    assert "ग्रोक की पहली लाइन।" in out_groq.read_text(encoding="utf-8")


def test_gemini_uses_x_goog_api_key_header_for_aq_and_aiza_keys():
    assert is_valid_gemini_key_format("AQ.Ab8RN6Test") is True
    assert is_valid_gemini_key_format("AIzaSyTest") is True
    assert is_valid_gemini_key_format("invalid-key") is False

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = json.dumps(
        {"candidates": [{"content": {"parts": [{"text": "नमस्ते।"}]}}]}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        out = _call_gemini("नमस्ते", "AQ.Ab8RN6Test")

    assert out == "नमस्ते।"
    req = mock_open.call_args.args[0]
    assert req.headers.get("X-goog-api-key") == "AQ.Ab8RN6Test"
    assert "?key=" not in req.full_url


def test_run_autopilot_e2e_with_dummy_tts_and_no_secrets_in_meta(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-should-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "secret-should-not-leak-2")

    src = tmp_path / "story.txt"
    src.write_text("आज मौसम अच्छा है।\nहम सब आगे बढ़ेंगे।\n", encoding="utf-8")

    work_dir = tmp_path / "autopilot_work"
    out_mp4 = tmp_path / "final_shorts.mp4"

    result = run_autopilot(
        input_txt=src,
        out_mp4=out_mp4,
        work_dir=work_dir,
        provider="none",
        engine="dummy",
        duration=2.0,
    )

    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    meta_path = Path(result["run_meta_path"])
    assert meta_path.exists()
    meta_text = meta_path.read_text(encoding="utf-8")
    assert "secret-should-not-leak" not in meta_text
    meta = json.loads(meta_text)
    assert meta["line_count"] == 2
    assert meta["engine"] == "dummy"
    assert Path(meta["expanded_txt"]).name == "story_expanded_human_speech_hi.txt"
    assert Path(meta["manifest_path"]).name == "story_manifest.json"
    assert meta["mp4_bytes"] > 1000


def test_auth_credential_store_and_validation(tmp_path: Path, monkeypatch):
    cred_path = tmp_path / "creds.json"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    save_credentials(
        {"GEMINI_API_KEY": "AQ.test-key", "GROQ_API_KEY": "gsk_test"},
        path=cred_path,
    )
    loaded = load_saved_credentials(cred_path)
    assert loaded["GEMINI_API_KEY"] == "AQ.test-key"
    assert loaded["GROQ_API_KEY"] == "gsk_test"
    assert get_provider_key("GEMINI_API_KEY", path=cred_path) == "AQ.test-key"

    mock_ok = MagicMock()
    mock_ok.status = 200
    mock_ok.__enter__.return_value = mock_ok
    with patch("urllib.request.urlopen", return_value=mock_ok):
        assert validate_gemini_key("AQ.test-key")[0] is True
        assert validate_groq_key("gsk_test")[0] is True


def test_studio_ui_requires_llm_key_and_embeds_pro_buttons(tmp_path: Path, monkeypatch):
    import gradio as gr
    import pytest

    from app.studio_ui import _STUDIO_THEME_HTML, _ui_run_one_click_hindi_mp4

    assert "https://wa.me/919898048483" in _STUDIO_THEME_HTML
    assert "https://wa.me/c/919898048483" in _STUDIO_THEME_HTML
    assert "pro-btn btn-buy-pro" in _STUDIO_THEME_HTML
    assert "pro-btn btn-store" in _STUDIO_THEME_HTML

    sample_txt = tmp_path / "hi.txt"
    sample_txt.write_text("नमस्ते।\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("app.studio_ui.get_provider_key", lambda *args, **kwargs: "")

    with pytest.raises(gr.Error, match="At least one LLM API key is required"):
        _ui_run_one_click_hindi_mp4(
            uploaded_txt=None,
            selected_txt_path=str(sample_txt),
            groq_key_input="",
            gemini_key_input="",
            provider="groq",
            voice="hi-IN-SwaraNeural",
            preview_60s=False,
            gcloud_key="",
            gcloud_voice="",
            azure_key="",
            azure_region="",
        )
