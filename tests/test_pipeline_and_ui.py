from pathlib import Path

import gradio as gr

from app.studio_ui import build_ui
from openaudiodrama.pipeline import run_full_pipeline
from openaudiodrama.schema import StoryManifest


def test_run_full_pipeline_e2e_and_resume_safety(tmp_path: Path):
    work_dir = tmp_path / "studio_run"
    script_text = (
        "# Chapter 1: Harbor\n"
        "NARRATOR: Cold rain fell at midnight.\n"
        "---\n"
        "ELENA: [tense] Someone is by the locked door!\n"
    )

    first = run_full_pipeline(
        script_text=script_text,
        work_dir=work_dir,
        project_name="test_drama",
        tts_engine="dummy",
        bgm_engine="procedural",
        run_qc=True,
        transcriber_name="dummy",
    )

    assert Path(first["manifest_path"]).exists()
    assert Path(first["voice_wav"]).exists()
    assert Path(first["master_mp3"]).exists()
    assert Path(first["master_m4b"]).exists()
    assert Path(first["srt_path"]).exists()
    assert first["chapter_count"] == 2
    assert first["duration_sec"] > 0.5

    manifest_after_first = StoryManifest.load(first["manifest_path"])
    for scene in manifest_after_first.scenes:
        for line in scene.lines:
            assert line.status == "verified"
            assert line.attempts == 1

    # Second run on same work_dir must reuse verified lines without incrementing attempts
    second = run_full_pipeline(
        script_text=script_text,
        work_dir=work_dir,
        project_name="test_drama",
        tts_engine="dummy",
        bgm_engine="procedural",
        run_qc=True,
        transcriber_name="dummy",
    )
    manifest_after_second = StoryManifest.load(second["manifest_path"])
    for scene in manifest_after_second.scenes:
        for line in scene.lines:
            assert line.status == "verified"
            assert line.attempts == 1


def test_gradio_build_ui_returns_blocks():
    demo = build_ui()
    assert isinstance(demo, gr.Blocks)
