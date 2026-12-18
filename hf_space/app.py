from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import gradio as gr

from openaudiodrama.director import parse_script_to_manifest
from openaudiodrama.pipeline import run_full_pipeline

_DEMO_PATH = Path("samples/demo_story.txt")
_MAX_CHARS = 1200
_MAX_LINES = 8


def _load_default_excerpt() -> str:
    if not _DEMO_PATH.exists():
        return (
            "# Chapter 1: The Midnight Ledger\n\n"
            "NARRATOR: Cold rain tapped against the archive window at 11:45 PM.\n"
            "ELENA: [softly] He promised the ledger was safe... yet someone tore out the last pages.\n"
        )
    raw_lines = _DEMO_PATH.read_text(encoding="utf-8").splitlines()
    non_empty = [ln for ln in raw_lines if ln.strip()][:7]
    excerpt = "\n".join(non_empty)
    return excerpt[:_MAX_CHARS]


def _render_space_demo(
    script_text: str,
    enable_qc: bool,
    progress=gr.Progress(),
):
    if not script_text or not script_text.strip():
        raise gr.Error("Please enter a short story script.")

    trimmed = script_text.strip()[:_MAX_CHARS]
    manifest_preview = parse_script_to_manifest(trimmed, project_name="hf_demo")
    all_lines = [line for scene in manifest_preview.scenes for line in scene.lines]
    if len(all_lines) > _MAX_LINES:
        # Cap to first _MAX_LINES to keep HF Free CPU tier fast
        kept = []
        remaining = _MAX_LINES
        for scene in manifest_preview.scenes:
            if remaining <= 0:
                break
            chunk = scene.lines[:remaining]
            if chunk:
                scene.lines = chunk
                kept.append(scene)
                remaining -= len(chunk)
        manifest_preview.scenes = kept

    work_dir = Path("workspace/hf_space_run")
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "story_manifest.json"
    manifest_preview.save(manifest_path)

    def _on_progress(frac: float, msg: str) -> None:
        progress(frac, desc=msg)

    result = run_full_pipeline(
        manifest_path=manifest_path,
        work_dir=work_dir,
        project_name="hf_demo",
        tts_engine="kokoro_cpu",
        bgm_engine="procedural",
        run_qc=enable_qc,
        transcriber_name="faster_whisper",
        progress_cb=_on_progress,
    )
    status = (
        f"Rendered {len(all_lines[:_MAX_LINES])} line(s), "
        f"duration={result['duration_sec']}s."
    )
    return (
        result["voice_wav"],
        result["master_mp3"],
        result["master_mp3"],
        result["srt_path"],
        result["qc_rows"],
        status,
    )


def build_space_ui() -> gr.Blocks:
    """Build the abuse-safe Hugging Face Spaces Gradio UI."""
    with gr.Blocks(title="OpenAudioDrama Studio") as demo:
        gr.Markdown(
            "# 🎙️ OpenAudioDrama Studio\n"
            "*Scene-Aware Emotion TTS + Whisper Auto-QC + Sidechain-Ducked BGM "
            "(CPU Demo capped at 8 lines / 1,200 chars)*"
        )
        script_in = gr.Textbox(
            label="Story Script (max 1,200 chars / 8 lines)",
            value=_load_default_excerpt(),
            lines=9,
        )
        qc_toggle = gr.Checkbox(
            label="Enable Whisper Auto-QC (faster-whisper base.en)",
            value=True,
        )
        run_btn = gr.Button("Render AudioDrama Demo", variant="primary")
        status_out = gr.Textbox(label="Status", interactive=False)

        with gr.Row():
            before_audio = gr.Audio(label="Before (Voice Only)", type="filepath")
            after_audio = gr.Audio(label="After (Mastered AudioDrama + Ducked BGM)", type="filepath")

        with gr.Row():
            dl_mp3 = gr.File(label="Download MP3")
            dl_srt = gr.File(label="Download SRT")

        qc_table = gr.Dataframe(
            headers=["Scene", "Line", "Speaker", "Emotion", "Status", "WER", "Attempts", "Text"],
            label="QC Verification Report",
            wrap=True,
        )

        run_btn.click(
            fn=_render_space_demo,
            inputs=[script_in, qc_toggle],
            outputs=[before_audio, after_audio, dl_mp3, dl_srt, qc_table, status_out],
        )

    return demo


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAudioDrama Hugging Face Space")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Build the Space UI and exit 0 without launching",
    )
    args = parser.parse_args(argv)

    demo = build_space_ui()
    if args.check_only:
        print("[OK] HF Space UI built successfully")
        return 0

    demo.launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
