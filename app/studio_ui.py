from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr

from kaggle_worker.bridge import prepare_kaggle_bundle
from openaudiodrama.director import parse_script_to_manifest
from openaudiodrama.pipeline import run_full_pipeline

DEMO_STORY_PATH = Path("samples/demo_story.txt")
UI_PROJECTS_ROOT = Path("workspace/ui_projects")


def _safe_project_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return slug or "audiodrama"


def _load_demo_story() -> str:
    if DEMO_STORY_PATH.exists():
        return DEMO_STORY_PATH.read_text(encoding="utf-8")
    return ""


def _read_uploaded_script(file_obj) -> str:
    if file_obj is None:
        return ""
    file_path = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
    return file_path.read_text(encoding="utf-8")


def _analyze_script(project_name: str, script_text: str) -> Tuple[List[List[object]], str, str, str]:
    if not script_text or not script_text.strip():
        raise gr.Error("Please enter or upload a story script first.")

    slug = _safe_project_slug(project_name)
    project_dir = UI_PROJECTS_ROOT / slug
    project_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = project_dir / "story_manifest.json"

    manifest = parse_script_to_manifest(script_text, project_name=project_name.strip() or slug)
    manifest.save(manifest_path)

    rows: List[List[object]] = []
    for scene in manifest.scenes:
        for line in scene.lines:
            rows.append(
                [
                    scene.scene_id,
                    line.id,
                    line.speaker,
                    line.emotion,
                    line.pause_after_ms,
                    scene.bgm_mood,
                    line.text,
                ]
            )

    status = (
        f"Parsed {len(manifest.scenes)} scene(s) and {len(rows)} line(s) "
        f"-> {manifest_path.as_posix()}"
    )
    return rows, str(manifest_path), status, str(manifest_path)


def _build_kaggle_bundle_ui(
    kaggle_username: str,
    uploaded_manifest,
    latest_manifest_path: str,
    project_name: str,
) -> Tuple[str, str]:
    manifest_src: Optional[Path] = None
    if uploaded_manifest is not None:
        manifest_src = Path(
            uploaded_manifest.name if hasattr(uploaded_manifest, "name") else str(uploaded_manifest)
        )
    elif latest_manifest_path and Path(latest_manifest_path).exists():
        manifest_src = Path(latest_manifest_path)

    if manifest_src is None or not manifest_src.exists():
        raise gr.Error(
            "No manifest found. Build one in Tab 1 or upload a story_manifest.json file."
        )

    slug = _safe_project_slug(project_name)
    bundle_dir = UI_PROJECTS_ROOT / slug / "kaggle_bundle"
    info = prepare_kaggle_bundle(
        manifest_path=manifest_src,
        out_dir=bundle_dir,
        kaggle_username=kaggle_username or "YOUR_KAGGLE_USERNAME",
    )

    instructions = (
        "# Option A — Official Kaggle CLI (ToS-Compliant Batch Handoff)\n"
        f"{info['push_cmd']}\n"
        f"{info['output_cmd']}\n\n"
        "# Option B — Manual Kaggle Notebook Upload\n"
        "# 1. Download kaggle_bundle.zip above and unzip it.\n"
        "# 2. Upload openaudiodrama_t4_worker.ipynb to Kaggle (Accelerator: GPU T4).\n"
        "# 3. Upload story_manifest.json as input and Run All."
    )
    return str(info["bundle_zip"]), instructions


def _render_audiodrama(
    project_name: str,
    script_text: str,
    tts_engine: str,
    bgm_engine: str,
    enable_qc: bool,
    wer_threshold: float,
    max_retries: int,
    progress=gr.Progress(),
):
    if not script_text or not script_text.strip():
        raise gr.Error("Please enter or upload a story script in Tab 1 first.")

    slug = _safe_project_slug(project_name)
    work_dir = UI_PROJECTS_ROOT / slug

    def _on_progress(frac: float, msg: str) -> None:
        progress(frac, desc=msg)

    result = run_full_pipeline(
        script_text=script_text,
        work_dir=work_dir,
        project_name=project_name.strip() or slug,
        tts_engine=tts_engine,
        bgm_engine=bgm_engine,
        run_qc=enable_qc,
        transcriber_name="dummy" if tts_engine == "dummy" else "faster_whisper",
        wer_threshold=float(wer_threshold),
        max_retries=int(max_retries),
        progress_cb=_on_progress,
    )

    status = (
        f"Mastered {result['duration_sec']}s across {result['chapter_count']} chapter(s)."
    )
    return (
        result["voice_wav"],
        result["master_mp3"],
        result["master_mp3"],
        result["master_m4b"],
        result["srt_path"],
        result["manifest_path"],
        result["qc_rows"],
        result["srt_preview"],
        status,
    )


def build_ui() -> gr.Blocks:
    """Build the lightweight OpenAudioDrama Studio Gradio 5 interface."""
    with gr.Blocks(title="OpenAudioDrama Studio") as demo:
        latest_manifest_state = gr.State("")
        gr.Markdown(
            "# OpenAudioDrama Studio\n"
            "*Scene-Aware Emotion TTS + Whisper Auto-QC + Auto-Ducked BGM "
            "(8 GB RAM CPU Draft + Kaggle T4 Ready)*"
        )

        with gr.Tabs():
            with gr.Tab("1. Script & Director"):
                with gr.Row():
                    project_name_in = gr.Textbox(
                        label="Project Name",
                        value="demo_story",
                        scale=2,
                    )
                    script_upload = gr.File(
                        label="Upload Script (.txt / .md)",
                        file_types=[".txt", ".md"],
                        scale=2,
                    )
                    load_demo_btn = gr.Button("Load Demo Story", scale=1)

                script_editor = gr.Textbox(
                    label="Story Script Editor",
                    lines=14,
                    placeholder="Paste your story script here or click 'Load Demo Story'...",
                )
                analyze_btn = gr.Button(
                    "Analyze Script -> Build Story Manifest",
                    variant="primary",
                )
                director_status = gr.Textbox(label="Director Status", interactive=False)
                parsed_df = gr.Dataframe(
                    headers=["Scene", "Line ID", "Speaker", "Emotion", "Pause (ms)", "BGM Mood", "Text"],
                    label="Parsed Story Manifest Lines",
                    wrap=True,
                )
                manifest_download = gr.File(label="Download story_manifest.json (Kaggle T4 Ready)")

            with gr.Tab("2. Local Render & A/B Listening"):
                with gr.Row():
                    tts_dropdown = gr.Dropdown(
                        label="TTS Engine",
                        choices=["kokoro_cpu", "dummy"],
                        value="kokoro_cpu",
                    )
                    bgm_dropdown = gr.Dropdown(
                        label="BGM Engine",
                        choices=["procedural"],
                        value="procedural",
                    )
                    qc_checkbox = gr.Checkbox(
                        label="Enable Whisper Auto-QC",
                        value=True,
                    )

                with gr.Row():
                    wer_slider = gr.Slider(
                        label="WER Threshold",
                        minimum=0.05,
                        maximum=0.35,
                        step=0.01,
                        value=0.18,
                    )
                    retries_slider = gr.Slider(
                        label="Max Retries",
                        minimum=0,
                        maximum=3,
                        step=1,
                        value=3,
                    )

                render_btn = gr.Button("Render AudioDrama (Resume-Safe)", variant="primary")
                render_status = gr.Textbox(label="Render Status", interactive=False)

                with gr.Row():
                    voice_before_player = gr.Audio(
                        label="Before (Voice Only)",
                        type="filepath",
                    )
                    master_after_player = gr.Audio(
                        label="After (Mastered AudioDrama + Auto-Ducked BGM)",
                        type="filepath",
                    )

                with gr.Row():
                    dl_mp3 = gr.File(label="Download MP3")
                    dl_m4b = gr.File(label="Download M4B (Chapters)")
                    dl_srt = gr.File(label="Download SRT Subtitles")
                    dl_manifest = gr.File(label="Download Updated story_manifest.json")

                qc_df = gr.Dataframe(
                    headers=["Scene", "Line", "Speaker", "Emotion", "Status", "WER", "Attempts", "Text"],
                    label="QC Verification Report",
                    wrap=True,
                )
                srt_preview_box = gr.Textbox(
                    label="Subtitles Preview (.srt)",
                    lines=10,
                    interactive=False,
                )

            with gr.Tab("3. Kaggle T4 Studio Bridge"):
                gr.Markdown(
                    "Build a Kaggle ToS-compliant batch handoff bundle (`story_manifest.json` + "
                    "`openaudiodrama_t4_worker.ipynb` + `kernel-metadata.json`) for **VoxCPM2 + ACE-Step 1.5** "
                    "rendering on Kaggle T4 GPUs."
                )
                with gr.Row():
                    kaggle_user_in = gr.Textbox(
                        label="Kaggle Username",
                        value="YOUR_KAGGLE_USERNAME",
                    )
                    kaggle_manifest_in = gr.File(
                        label="Manifest JSON (optional if built in Tab 1)",
                        file_types=[".json"],
                    )
                build_bundle_btn = gr.Button(
                    "Build Official Kaggle T4 Bundle",
                    variant="primary",
                )
                kaggle_bundle_dl = gr.File(label="Download kaggle_bundle.zip")
                kaggle_cmds_box = gr.Code(
                    label="Official Kaggle CLI & Manual Upload Instructions",
                    language="shell",
                )

        load_demo_btn.click(fn=_load_demo_story, outputs=script_editor)
        script_upload.change(fn=_read_uploaded_script, inputs=script_upload, outputs=script_editor)
        analyze_btn.click(
            fn=_analyze_script,
            inputs=[project_name_in, script_editor],
            outputs=[parsed_df, manifest_download, director_status, latest_manifest_state],
        )
        build_bundle_btn.click(
            fn=_build_kaggle_bundle_ui,
            inputs=[kaggle_user_in, kaggle_manifest_in, latest_manifest_state, project_name_in],
            outputs=[kaggle_bundle_dl, kaggle_cmds_box],
        )
        render_btn.click(
            fn=_render_audiodrama,
            inputs=[
                project_name_in,
                script_editor,
                tts_dropdown,
                bgm_dropdown,
                qc_checkbox,
                wer_slider,
                retries_slider,
            ],
            outputs=[
                voice_before_player,
                master_after_player,
                dl_mp3,
                dl_m4b,
                dl_srt,
                dl_manifest,
                qc_df,
                srt_preview_box,
                render_status,
            ],
        )

    return demo


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAudioDrama Studio Gradio WebUI")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Build the Gradio UI and exit 0 without launching the server",
    )
    args = parser.parse_args(argv)

    demo = build_ui()
    if args.check_only:
        print("[OK] Gradio UI built successfully")
        return 0

    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
