from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest

from openaudiodrama.video.scene_planner import (
    ScenePlan,
    VisualScene,
    plan_scenes,
    sanitize_svg_code,
)


def _write_sample_srt(path: Path, cue_count: int = 20, step_sec: float = 5.0) -> float:
    lines: List[str] = []
    sample_texts = [
        "[HOST] अमेरिका ने चीन की इलेक्ट्रिक कारों पर नया टैरिफ लगाया है।",
        "[HOST] बीवाईडी बीस हजार डॉलर में दो हजार किलोमीटर रेंज दे रही है।",
        "[HOST] टेस्ला की कीमत पचास हजार डॉलर से ज्यादा है।",
        "[HOST] मेक्सिको के रास्ते कारें अमेरिकी बाजार में आ रही थीं।",
        "[HOST] किल स्विच और 360 डिग्री कैमरा से सुरक्षा खतरा बढ़ गया है।",
        "[HOST] 1985 के प्लाज़ा अकॉर्ड से आज की तुलना की जा रही है।",
    ]
    for idx in range(cue_count):
        start = idx * step_sec
        end = start + (step_sec - 0.3)
        sm, ss = divmod(int(start), 60)
        em, es = divmod(int(end), 60)
        sms = int(round((start - int(start)) * 1000))
        ems = int(round((end - int(end)) * 1000))
        text = sample_texts[idx % len(sample_texts)]
        lines.append(
            f"{idx + 1}\n"
            f"00:{sm:02d}:{ss:02d},{sms:03d} --> 00:{em:02d}:{es:02d},{ems:03d}\n"
            f"{text}\n"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return cue_count * step_sec


def test_scene_plan_invariants_reject_gaps_and_bad_bounds() -> None:
    valid_scenes = [
        VisualScene(
            scene_index=i + 1,
            template="title_hook" if i in (0, 7) else "stat_callout",
            badge="KEY POINT",
            headline=f"सीन {i + 1} मुख्य शीर्षक",
            subline="संक्षिप्त विश्लेषण और असर",
            items=["तथ्य एक", "तथ्य दो"],
            accent_color="cyan",
            icon_hint="chart",
            start_sec=float(i * 10),
            end_sec=float((i + 1) * 10),
        )
        for i in range(8)
    ]
    plan = ScenePlan(
        stem="demo",
        audio_duration_sec=80.0,
        generator="offline_fallback",
        scenes=valid_scenes,
    )
    assert len(plan.scenes) == 8

    # Gap between scene 1 and scene 2 must fail validation
    bad_scenes = [s.model_copy() for s in valid_scenes]
    bad_scenes[1].start_sec = 10.5
    with pytest.raises(ValueError, match="Gap or overlap"):
        ScenePlan(
            stem="demo",
            audio_duration_sec=80.0,
            generator="offline_fallback",
            scenes=bad_scenes,
        )

    # Headline > 8 words must fail validation
    with pytest.raises(ValueError, match="exceeds 8 words"):
        VisualScene(
            scene_index=1,
            template="title_hook",
            badge="BADGE",
            headline="एक दो तीन चार पाँच छह सात आठ नौ दस",
            subline="संक्षिप्त विवरण",
            items=["A", "B"],
            accent_color="cyan",
            icon_hint="car",
            start_sec=0.0,
            end_sec=10.0,
        )


def test_plan_scenes_offline_fallback_and_atomic_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_path = tmp_path / "sample_expanded_human_speech_hi.txt"
    script_path.write_text("यह एक परीक्षण हिंदी स्क्रिप्ट है।\nटैरिफ 100% बढ़ गया है।\n", encoding="utf-8")
    srt_path = tmp_path / "sample.srt"
    total_dur = _write_sample_srt(srt_path, cue_count=20, step_sec=5.0)
    audio_path = tmp_path / "sample_podcast.mp3"
    audio_path.write_bytes(b"ID3dummy")
    out_path = tmp_path / "sample_scene_plan.json"

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.get_provider_key",
        lambda *args, **kwargs: "",
    )
    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.probe_audio_duration",
        lambda _p: total_dur,
    )

    plan = plan_scenes(
        script_path=script_path,
        srt_path=srt_path,
        audio_path=audio_path,
        output_path=out_path,
        stem="sample",
        target_scenes=10,
    )

    assert plan.generator == "offline_fallback"
    assert 8 <= len(plan.scenes) <= 12
    assert plan.scenes[0].start_sec == 0.0
    assert abs(plan.scenes[-1].end_sec - total_dur) <= 0.2
    for i in range(1, len(plan.scenes)):
        assert plan.scenes[i].start_sec == plan.scenes[i - 1].end_sec
        assert plan.scenes[i].start_sec < plan.scenes[i].end_sec

    assert out_path.exists()
    reloaded = ScenePlan.load(out_path)
    assert reloaded.stem == "sample"
    assert len(reloaded.scenes) == len(plan.scenes)


def test_plan_scenes_with_mocked_groq_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_path = tmp_path / "ev_expanded_human_speech_hi.txt"
    script_path.write_text("अमेरिका और चीन के बीच इलेक्ट्रिक कार जंग।\n", encoding="utf-8")
    srt_path = tmp_path / "ev.srt"
    total_dur = _write_sample_srt(srt_path, cue_count=20, step_sec=6.0)
    audio_path = tmp_path / "ev_podcast.mp3"
    audio_path.write_bytes(b"ID3dummy")
    out_path = tmp_path / "ev_scene_plan.json"

    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.get_provider_key",
        lambda *args, **kwargs: "gsk_mocked_key",
    )
    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.probe_audio_duration",
        lambda _p: total_dur,
    )

    mock_scenes = [
        {
            "start_cue": i * 2 + 1,
            "end_cue": (i + 1) * 2,
            "template": (
                "title_hook"
                if i in (0, 9)
                else ("comparison_bars" if i == 1 else "warning_grid")
            ),
            "badge": "EV TRADE WAR",
            "headline": f"सीन {i + 1} टैरिफ असर",
            "subline": "अमेरिकी बाजार पर सीधा प्रभाव",
            "items": ["BYD $20K", "Tesla $50K", "100% टैरिफ"],
            "accent_color": "cyan" if i % 2 == 0 else "red",
            "icon_hint": "car",
        }
        for i in range(10)
    ]

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            payload = {
                "choices": [
                    {"message": {"content": json.dumps({"scenes": mock_scenes})}}
                ]
            }
            return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.urllib.request.urlopen",
        lambda *args, **kwargs: _FakeResp(),
    )

    plan = plan_scenes(
        script_path=script_path,
        srt_path=srt_path,
        audio_path=audio_path,
        output_path=out_path,
        stem="ev",
    )

    assert plan.generator == "groq"
    assert plan.model == "openai/gpt-oss-120b"
    assert len(plan.scenes) == 10
    assert plan.scenes[0].start_sec == 0.0
    assert plan.scenes[1].start_sec == 12.0  # aligned tightly to cue 3 start (2 * 6.0s)
    assert abs(plan.scenes[-1].end_sec - total_dur) <= 0.2
    assert out_path.exists()


def test_svg_sanitization_and_groq_visual_type_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unsafe_svg = (
        '<svg viewBox="0 0 900 780" onload="alert(1)">'
        "<script>evil()</script>"
        '<circle cx="450" cy="390" r="200" stroke="#38BDF8" stroke-width="3"/>'
        '<circle cx="450" cy="390" r="120" stroke="#FBBF24" stroke-width="3"/>'
        '<ellipse cx="450" cy="390" rx="220" ry="90" stroke="#38BDF8" stroke-width="2"/>'
        '<path d="M230 390 Q450 240 670 390" stroke="#EF4444" stroke-width="4"/>'
        '<line x1="230" y1="390" x2="670" y2="390" stroke="#F8FAFC" stroke-width="2"/>'
        '<polygon points="450,290 520,390 450,490 380,390" stroke="#38BDF8" stroke-width="3"/>'
        "</svg>"
    )
    sanitized = sanitize_svg_code(unsafe_svg)
    assert sanitized is not None
    assert "<script>" not in sanitized
    assert "onload=" not in sanitized
    assert "<circle" in sanitized

    assert sanitize_svg_code("<svg><circle></svg") is None
    assert sanitize_svg_code("not svg at all") is None

    script_path = tmp_path / "topic_expanded_human_speech_hi.txt"
    script_path.write_text("अंतरिक्ष मिशन और नई तकनीक।\n", encoding="utf-8")
    srt_path = tmp_path / "topic.srt"
    total_dur = _write_sample_srt(srt_path, cue_count=16, step_sec=5.0)
    audio_path = tmp_path / "topic_podcast.mp3"
    audio_path.write_bytes(b"ID3dummy")

    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.get_provider_key",
        lambda *args, **kwargs: "gsk_mocked_key",
    )
    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.probe_audio_duration",
        lambda _p: total_dur,
    )

    mock_scenes = [
        {
            "start_cue": i * 2 + 1,
            "end_cue": (i + 1) * 2,
            "visual_type": "route_map" if i == 0 else "schematic",
            "badge": "TECH RISK",
            "headline": f"सीन {i + 1} मुख्य विश्लेषण",
            "items": ["ORBIT", "SENSOR"],
            "accent_color": "cyan",
            "icon_hint": "cpu",
            "focus_zones": ["wide", "left", "right", "center"],
            "svg_code": unsafe_svg if i == 0 else "<broken_svg",
        }
        for i in range(8)
    ]

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": json.dumps({"scenes": mock_scenes})}}]}
            ).encode("utf-8")

    monkeypatch.setattr(
        "openaudiodrama.video.scene_planner.urllib.request.urlopen",
        lambda *args, **kwargs: _FakeResp(),
    )

    plan = plan_scenes(
        script_path=script_path,
        srt_path=srt_path,
        audio_path=audio_path,
        output_path=tmp_path / "topic_scene_plan.json",
        stem="topic",
        target_scenes=8,
    )
    assert plan.scenes[0].template == "flowchart_route"
    assert plan.scenes[0].svg_code is not None and "onload=" not in plan.scenes[0].svg_code
    assert plan.scenes[1].template == "warning_grid"
    assert plan.scenes[1].svg_code is None  # invalid SVG cleanly falls back to built-in template
