from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import List

import pytest
from PIL import Image

from openaudiodrama.video import (
    ScenePlan,
    VisualScene,
    clamp_xfade_duration,
    compose_topic_video,
    compute_segment_plan,
)
from openaudiodrama.video.topic_video_composer import (
    build_ken_burns_vf,
    build_xfade_filter_complex,
    write_safe_bottom_ass,
)


def _make_scenes(durations: List[float]) -> List[VisualScene]:
    scenes: List[VisualScene] = []
    t = 0.0
    for idx, dur in enumerate(durations):
        scenes.append(
            VisualScene(
                scene_index=idx + 1,
                template="title_hook" if idx in (0, len(durations) - 1) else "stat_callout",
                badge="KEY POINT",
                headline=f"सीन {idx + 1} मुख्य शीर्षक",
                subline="संक्षिप्त विश्लेषण",
                items=["तथ्य 1", "तथ्य 2"],
                accent_color="cyan",
                icon_hint="chart",
                start_sec=round(t, 3),
                end_sec=round(t + dur, 3),
            )
        )
        t += dur
    return scenes


def test_clamp_xfade_and_segment_plan_exact_math() -> None:
    short_scenes = _make_scenes([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # 0.25 * 1.0 = 0.25s max allowed
    clamped = clamp_xfade_duration(short_scenes, requested_xfade_sec=0.5)
    assert clamped == 0.25

    seg_plan = compute_segment_plan(short_scenes, xfade_sec=clamped, fps=30)
    assert len(seg_plan) == 8
    # Sum of segment durations minus (N - 1) * xfade == total audio duration (8.0s)
    total_seg = sum(item["seg_dur_sec"] for item in seg_plan)
    assert abs((total_seg - (len(seg_plan) - 1) * clamped) - 8.0) < 1e-6
    assert seg_plan[0]["motion_mode"] == "zoom_in"
    assert seg_plan[1]["motion_mode"] == "zoom_out"
    assert seg_plan[2]["motion_mode"] == "pan_lr"
    assert seg_plan[3]["motion_mode"] == "pan_tb"
    assert seg_plan[0]["beat_sec"] == 5.0
    assert "wide" in seg_plan[0]["focus_regions"]

    vf = build_ken_burns_vf("zoom_in", frame_count=300, fps=30, beat_sec=5.0)
    assert "sin(2*PI*on/300" in vf
    assert "1.04+0.03*sin" in vf
    assert "fps=30,settb=AVTB,format=yuv420p" in vf


def test_build_xfade_filter_complex_with_and_without_captions(tmp_path: Path) -> None:
    scenes = _make_scenes([5.0] * 8)
    seg_plan = compute_segment_plan(scenes, xfade_sec=0.45, fps=30)

    fc_no_cap, label_no_cap = build_xfade_filter_complex(
        seg_plan, xfade_sec=0.45, burn_captions=False
    )
    assert "fps=30,settb=AVTB,setpts=PTS-STARTPTS[v0]" in fc_no_cap
    assert "xfade=transition=fade:duration=0.450:offset=5.000" in fc_no_cap
    assert "subtitles=" not in fc_no_cap
    assert label_no_cap == "[vx6]"

    srt = tmp_path / "demo.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n[HOST] नमस्ते दुनिया\n", encoding="utf-8")
    ass_file = write_safe_bottom_ass(srt, tmp_path / "demo.ass")
    ass_text = ass_file.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in ass_text
    assert "PlayResY: 1920" in ass_text
    assert "TopSafe,Nirmala UI,70," in ass_text
    assert ",3,10,0,8,32,32,85,1" in ass_text
    assert r"\fs" not in ass_text
    assert r"\N" not in ass_text
    assert "[HOST]" not in ass_text

    fc_cap, label_cap = build_xfade_filter_complex(
        seg_plan, xfade_sec=0.45, srt_path=ass_file, burn_captions=True
    )
    assert "ass=" in fc_cap
    assert label_cap == "[vfinal]"


def test_compose_topic_video_mocked_ffmpeg_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)

    scenes = _make_scenes([10.0] * 8)
    plan = ScenePlan(
        stem="mockdemo",
        audio_duration_sec=80.0,
        generator="offline_fallback",
        scenes=scenes,
    )
    plan_path = plan.save(ws / "mockdemo_scene_plan.json")

    cards_dir = ws / "mockdemo_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    cards_list = []
    for sc in scenes:
        png = cards_dir / f"scene_{sc.scene_index:02d}.png"
        Image.new("RGB", (1080, 1920), (10, 15, 25)).save(png)
        cards_list.append({"scene_index": sc.scene_index, "png_path": png.as_posix()})
    cards_manifest_path = cards_dir / "render_manifest.json"
    cards_manifest_path.write_text(json.dumps({"cards": cards_list}), encoding="utf-8")

    audio_path = ws / "mockdemo_master" / "mockdemo_podcast.mp3"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"ID3mockmp3")

    monkeypatch.setattr(
        "openaudiodrama.video.topic_video_composer.get_ffmpeg_bin",
        lambda: "ffmpeg",
    )
    monkeypatch.setattr(
        "openaudiodrama.video.topic_video_composer.probe_audio_duration",
        lambda _p: 80.0,
    )

    recorded_cmds: List[List[str]] = []

    def _fake_run(cmd: List[str], capture_output: bool = True, text: bool = True):
        recorded_cmds.append(cmd)
        out_arg = Path(cmd[-1])
        if "-i" in cmd and len(cmd) == 3:
            # probe_video_stream call
            stderr = (
                "  Duration: 00:01:20.00, start: 0.000000, bitrate: 1500 kb/s\n"
                "  Stream #0:0: Video: h264, yuv420p, 1080x1920, 30 fps\n"
                "  Stream #0:1: Audio: aac, 48000 Hz, stereo\n"
            )
            return subprocess.CompletedProcess(cmd, 0, "", stderr)
        out_arg.parent.mkdir(parents=True, exist_ok=True)
        out_arg.write_bytes(b"MOCKMP4" * 200)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(
        "openaudiodrama.video.topic_video_composer.subprocess.run",
        _fake_run,
    )

    meta = compose_topic_video(
        plan_path=plan_path,
        cards_manifest_path=cards_manifest_path,
        audio_path=audio_path,
        keep_temp=False,
    )

    # 8 segment renders + 1 final mux + 1 probe = 10 calls
    assert len(recorded_cmds) == 10
    mux_cmd = recorded_cmds[8]
    assert "-c:a" in mux_cmd and "aac" in mux_cmd
    assert "-ar" in mux_cmd and "44100" in mux_cmd
    assert "loudnorm" not in " ".join(mux_cmd)

    assert meta["width"] == 1080
    assert meta["height"] == 1920
    assert meta["fps"] == 30.0
    assert meta["duration_delta_sec"] == 0.0
    assert not (ws / "mockdemo_video_tmp").exists()
    meta_file = ws / "mockdemo_master" / "mockdemo_topic_meta.json"
    assert meta_file.exists()
