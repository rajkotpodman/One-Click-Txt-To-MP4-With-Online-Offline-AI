from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from app.studio_ui import (
    _STUDIO_THEME_HTML,
    VISUAL_MODE_BOTH,
    VISUAL_MODE_KARAOKE,
    VISUAL_MODE_TOPIC,
    _ui_run_one_click_hindi_mp4,
)


def _setup_mock_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: Dict[str, Any],
) -> Path:
    monkeypatch.chdir(tmp_path)
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "story.txt"
    src.write_text("यह परीक्षण स्क्रिप्ट है।\n", encoding="utf-8")

    exp_txt = ws / "story_expanded_human_speech_hi.txt"
    exp_txt.write_text("यह परीक्षण स्क्रिप्ट है।\n", encoding="utf-8")
    mp3 = ws / "story_master" / "story_podcast.mp3"
    mp3.parent.mkdir(parents=True, exist_ok=True)
    mp3.write_bytes(b"ID3mp3")
    srt = ws / "story_master" / "story_podcast.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nनमस्ते\n", encoding="utf-8")
    run_meta = ws / "story_master" / "run_meta.json"
    run_meta.write_text('{"line_count": 1}\n', encoding="utf-8")

    def _fake_autopilot(**kwargs: Any) -> Dict[str, Any]:
        calls["autopilot"] = kwargs
        karaoke_out = ws / "story_shorts_karaoke.mp4"
        if kwargs.get("render_karaoke", True):
            karaoke_out.write_bytes(b"MP4KARAOKE")
        return {
            "expanded_txt": str(exp_txt),
            "mp3_path": str(mp3),
            "srt_path": str(srt),
            "mp4_path": str(karaoke_out) if kwargs.get("render_karaoke", True) else None,
            "run_meta_path": str(run_meta),
            "line_count": 1,
            "duration_sec": 12.5,
        }

    def _fake_plan_scenes(**kwargs: Any) -> Any:
        calls["plan_scenes"] = kwargs
        Path(kwargs["output_path"]).write_text('{"scenes": []}\n', encoding="utf-8")
        return SimpleNamespace(scenes=[1, 2, 3, 4, 5, 6, 7, 8])

    def _fake_render_cards(**kwargs: Any) -> Dict[str, Any]:
        calls["render_cards"] = kwargs
        cards_dir = Path(kwargs["out_dir"])
        cards_dir.mkdir(parents=True, exist_ok=True)
        png = cards_dir / "scene_01.png"
        png.write_bytes(b"PNG")
        (cards_dir / "render_manifest.json").write_text('{"cards": []}\n', encoding="utf-8")
        return {"cards": [{"scene_index": 1, "png_path": str(png)}]}

    def _fake_compose_topic(**kwargs: Any) -> Dict[str, Any]:
        calls["compose_topic"] = kwargs
        out_mp4 = Path(kwargs["output_path"])
        out_mp4.write_bytes(b"MP4TOPIC")
        topic_meta = ws / "story_master" / "story_topic_meta.json"
        topic_meta.write_text('{"duration_delta_sec": 0.0}\n', encoding="utf-8")
        return {"output_mp4": str(out_mp4), "duration_delta_sec": 0.0}

    monkeypatch.setattr("app.studio_ui.run_autopilot", _fake_autopilot)
    monkeypatch.setattr("app.studio_ui.plan_scenes", _fake_plan_scenes)
    monkeypatch.setattr("app.studio_ui.render_scene_cards", _fake_render_cards)
    monkeypatch.setattr("app.studio_ui.compose_topic_video", _fake_compose_topic)
    return src


def test_whatsapp_buttons_preserved_in_studio_ui() -> None:
    assert "https://wa.me/919898048483" in _STUDIO_THEME_HTML
    assert "https://wa.me/c/919898048483" in _STUDIO_THEME_HTML
    assert "pro-btn btn-buy-pro" in _STUDIO_THEME_HTML
    assert "pro-btn btn-store" in _STUDIO_THEME_HTML


@pytest.mark.parametrize(
    ("mode", "expect_karaoke", "expect_topic"),
    [
        (VISUAL_MODE_KARAOKE, True, False),
        (VISUAL_MODE_TOPIC, False, True),
        (VISUAL_MODE_BOTH, True, True),
    ],
)
def test_one_click_visual_modes_and_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expect_karaoke: bool,
    expect_topic: bool,
) -> None:
    calls: Dict[str, Any] = {}
    src = _setup_mock_pipeline(tmp_path, monkeypatch, calls)

    res = _ui_run_one_click_hindi_mp4(
        uploaded_txt=None,
        selected_txt_path=str(src),
        groq_key_input="gsk_test_secret_12345",
        gemini_key_input="",
        provider="groq",
        voice="hi-IN-SwaraNeural",
        preview_60s=False,
        gcloud_key="",
        gcloud_voice="",
        azure_key="",
        azure_region="",
        visual_mode=mode,
        force_cards=True,
        burn_captions=True,
        keep_temp=True,
    )

    (
        primary_mp4,
        mp3_path,
        dl_primary,
        dl_karaoke,
        dl_mp3,
        dl_srt,
        dl_plan,
        dl_topic_meta,
        dl_run_meta,
        gallery,
        audio_diag,
        status,
    ) = res

    assert calls["autopilot"]["render_karaoke"] is expect_karaoke
    assert bool(dl_karaoke) is expect_karaoke
    assert bool(dl_plan) is expect_topic
    assert bool(dl_topic_meta) is expect_topic
    assert primary_mp4 is not None and dl_primary == primary_mp4
    assert mp3_path == dl_mp3
    assert dl_srt.endswith(".srt")
    assert dl_run_meta.endswith("run_meta.json")
    assert "gsk_test_secret_12345" not in status
    assert "gsk_test_secret_12345" not in audio_diag

    if expect_topic:
        assert calls["render_cards"]["force"] is True
        assert calls["compose_topic"]["burn_captions"] is True
        assert calls["compose_topic"]["keep_temp"] is True
        assert calls["compose_topic"]["force"] is True
        assert len(gallery) == 1
        assert primary_mp4.endswith("story_topic_video_9x16.mp4")
    else:
        assert gallery == []
        assert primary_mp4.endswith("story_shorts_karaoke.mp4")


def test_pasted_txt_and_preview_30s_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: Dict[str, Any] = {}
    _setup_mock_pipeline(tmp_path, monkeypatch, calls)

    res = _ui_run_one_click_hindi_mp4(
        uploaded_txt=None,
        selected_txt_path="",
        groq_key_input="gsk_test_secret_12345",
        gemini_key_input="",
        provider="groq",
        voice="hi-IN-SwaraNeural",
        preview_60s=False,
        gcloud_key="",
        gcloud_voice="",
        azure_key="",
        azure_region="",
        visual_mode=VISUAL_MODE_TOPIC,
        pasted_txt="यह नया पेस्ट किया गया हिंदी स्क्रिप्ट है।\nदूसरी लाइन यहाँ है।\n",
        preview_30s_only=True,
    )
    assert calls["compose_topic"]["max_duration_sec"] == 30.0
    assert str(res[0]).endswith("_topic_preview_30s.mp4")
