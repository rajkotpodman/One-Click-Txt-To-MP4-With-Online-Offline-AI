from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr

from kaggle_worker.bridge import prepare_kaggle_bundle
from openaudiodrama.agent.auth import (
    GOOGLE_AI_STUDIO_URL,
    GROQ_KEYS_URL,
    get_provider_key,
    open_google_login,
    open_groq_login,
    save_credentials,
    validate_gemini_key,
    validate_groq_key,
)
from openaudiodrama.agent.autopilot import run_autopilot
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


def _ui_open_google_login() -> str:
    url = open_google_login()
    return f"Opened Google AI Studio in browser: {url}"


def _ui_save_google_key(api_key: str) -> str:
    if not api_key or not api_key.strip():
        return "Please paste a Google AI Studio key (AQ... or AIza...)."
    ok, msg = validate_gemini_key(api_key)
    if ok:
        save_credentials({"GEMINI_API_KEY": api_key.strip()})
        return f"[OK] {msg} Saved locally."
    return f"[ERROR] {msg}"


def _ui_open_groq_login() -> str:
    url = open_groq_login()
    return f"Opened Groq Console in browser: {url}"


def _ui_save_groq_key(api_key: str) -> str:
    if not api_key or not api_key.strip():
        return "Please paste a Groq API key (gsk_...)."
    ok, msg = validate_groq_key(api_key)
    if ok:
        save_credentials({"GROQ_API_KEY": api_key.strip()})
        return f"[OK] {msg} Saved locally."
    return f"[ERROR] {msg}"


def _list_local_txt_files() -> List[str]:
    candidates = sorted(
        str(p.as_posix())
        for p in Path(".").glob("*.txt")
        if p.name != "requirements-local.txt"
    )
    return candidates or ["jig2.txt"]


def _ui_run_one_click_hindi_mp4(
    uploaded_txt,
    selected_txt_path: str,
    groq_key_input: str,
    gemini_key_input: str,
    provider: str,
    voice: str,
    preview_60s: bool,
    gcloud_key: str,
    gcloud_voice: str,
    azure_key: str,
    azure_region: str,
):
    src_path: Optional[Path] = None
    if uploaded_txt is not None:
        src_path = Path(
            uploaded_txt.name if hasattr(uploaded_txt, "name") else str(uploaded_txt)
        )
    elif selected_txt_path and Path(selected_txt_path).exists():
        src_path = Path(selected_txt_path)

    if src_path is None or not src_path.exists():
        raise gr.Error("Please upload or select a valid Hindi .txt file.")

    # Require at least one LLM key (UI input, env var, or ~/.openaudiodrama/credentials.json)
    eff_groq = (groq_key_input or "").strip() or get_provider_key("GROQ_API_KEY")
    eff_gemini = (gemini_key_input or "").strip() or get_provider_key("GEMINI_API_KEY")
    if not eff_groq and not (eff_gemini and eff_gemini.startswith("AIza")):
        raise gr.Error(
            "At least one LLM API key is required: enter a Groq key (gsk_...) or a Gemini key (AIza...) "
            "(or save one in the LLM Auth tab)."
        )

    if eff_groq:
        os.environ["GROQ_API_KEY"] = eff_groq
    if eff_gemini and eff_gemini.startswith("AIza"):
        os.environ["GEMINI_API_KEY"] = eff_gemini

    # Optional TTS API keys (in-memory only; never written to run_meta.json)
    chosen_tts_engine = "edge_tts"
    if (gcloud_key or "").strip():
        os.environ["GOOGLE_TTS_API_KEY"] = gcloud_key.strip()
        if (gcloud_voice or "").strip():
            os.environ["GOOGLE_TTS_VOICE"] = gcloud_voice.strip()
        chosen_tts_engine = "auto"
    if (azure_key or "").strip() and (azure_region or "").strip():
        os.environ["AZURE_SPEECH_KEY"] = azure_key.strip()
        os.environ["AZURE_SPEECH_REGION"] = azure_region.strip()
        chosen_tts_engine = "auto"

    res = run_autopilot(
        input_txt=src_path,
        provider=provider,
        voice=voice,
        engine=chosen_tts_engine,
        preview_60s=bool(preview_60s),
    )
    status = (
        f"[OK] {res['line_count']} lines | {res['duration_sec']}s | "
        f"MP4: {res['mp4_path']}"
    )
    return (
        res["mp4_path"],
        res["mp3_path"],
        res["mp4_path"],
        res["mp3_path"],
        res["srt_path"],
        res["run_meta_path"],
        status,
    )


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


_STUDIO_THEME_HTML = """
<style>
  .gradio-container {
    background: #0b0f17 !important;
    color: #e6ecf5 !important;
  }
  .studio-header {
    background: linear-gradient(135deg, #111827 0%, #172033 100%);
    border: 1px solid #263147;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
  }
  .studio-title {
    margin: 0 0 6px 0;
    font-size: 1.65rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.02em;
  }
  .studio-sub {
    margin: 0 0 12px 0;
    color: #9aa7bd;
    font-size: 0.95rem;
  }
  .studio-badges {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }
  .studio-badge {
    background: #1e293b;
    border: 1px solid #334155;
    color: #cbd5e1;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .studio-badge.ok {
    border-color: #10b981;
    color: #34d399;
    background: rgba(16, 185, 129, 0.12);
  }
  .pro-actions {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }
  .pro-btn {
    border: none;
    border-radius: 8px;
    padding: 9px 16px;
    font-weight: 700;
    font-size: 0.88rem;
    cursor: pointer;
    transition: transform 0.15s ease, opacity 0.15s ease;
  }
  .pro-btn:hover { transform: translateY(-1px); opacity: 0.94; }
  .btn-buy-pro {
    background: linear-gradient(90deg, #f59e0b, #ef4444);
    color: #ffffff;
  }
  .btn-store {
    background: #1e293b;
    border: 1px solid #475569;
    color: #f8fafc;
  }
  .studio-footer {
    margin-top: 18px;
    padding: 14px 18px;
    border-top: 1px solid #263147;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    color: #9aa7bd;
    font-size: 0.85rem;
  }
</style>
<div class="studio-header">
  <div class="studio-title">🎙️ Open Txt-to-Video Studio</div>
  <div class="studio-sub">
    YouTube &amp; Reels Creator Dark Studio — Groq / Gemini Expansion + EdgeTTS / Cloud TTS + Whisper Auto-QC + -16 LUFS BGM + 1080x1920 Karaoke MP4
  </div>
  <div class="studio-badges">
    <span class="studio-badge ok">🔒 Local-Only Storage (~/.openaudiodrama)</span>
    <span class="studio-badge ok">⚙️ Locked Defaults: Groq · hi-IN-SwaraNeural · -16 LUFS · 1080x1920</span>
    <span class="studio-badge">MIT Open Source</span>
  </div>
  <div class="pro-actions">
    <button class="pro-btn btn-buy-pro" onclick="window.open('https://wa.me/919898048483', '_blank')">⚡ BUY NOW PRO (APPOINTMENT)</button>
    <button class="pro-btn btn-store" onclick="window.open('https://wa.me/c/919898048483', '_blank')">🛒 DIGITAL STORE</button>
  </div>
</div>
"""

_STUDIO_FOOTER_HTML = """
<div class="studio-footer">
  <span>OpenAudioDrama / Open Txt-to-Video Studio · MIT License · Copyright (c) 2026 Jignesh Kariya (rajkotpodman)</span>
  <div class="pro-actions">
    <button class="pro-btn btn-buy-pro" onclick="window.open('https://wa.me/919898048483', '_blank')">⚡ BUY NOW PRO (APPOINTMENT)</button>
    <button class="pro-btn btn-store" onclick="window.open('https://wa.me/c/919898048483', '_blank')">🛒 DIGITAL STORE</button>
  </div>
</div>
"""


def build_ui() -> gr.Blocks:
    """Build the YouTube/Creator Dark Studio Gradio interface."""
    with gr.Blocks(title="Open Txt-to-Video Studio") as demo:
        latest_manifest_state = gr.State("")
        gr.HTML(_STUDIO_THEME_HTML)

        with gr.Tabs():
            with gr.Tab("1. One-Click Hindi .txt -> MP4"):
                gr.Markdown(
                    "Locked end-to-end Hindi pipeline: **Groq (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`)** "
                    "-> **`hi-IN-SwaraNeural` TTS** -> **Hum-Free Mood BGM (`-16 LUFS`)** "
                    "-> **1080x1920 White-to-Yellow Auto-Scroll Karaoke MP4**."
                )
                with gr.Row():
                    oneclick_upload = gr.File(
                        label="Upload Hindi .txt Script (read-only)",
                        file_types=[".txt"],
                    )
                    oneclick_select = gr.Dropdown(
                        label="Or Select Local .txt File",
                        choices=_list_local_txt_files(),
                        value="jig2.txt" if Path("jig2.txt").exists() else _list_local_txt_files()[0],
                        allow_custom_value=True,
                    )
                with gr.Row():
                    oneclick_groq_key = gr.Textbox(
                        label="Groq API Key (gsk_...) — Required if no Gemini AIza key",
                        type="password",
                        placeholder="gsk_... (free at console.groq.com/keys)",
                    )
                    oneclick_gemini_key = gr.Textbox(
                        label="OR Gemini API Key (AIza...) — Optional Alternative",
                        type="password",
                        placeholder="AIza... (from aistudio.google.com/apikey)",
                    )
                with gr.Row():
                    oneclick_provider = gr.Dropdown(
                        label="LLM Provider",
                        choices=["groq", "gemini", "auto", "none"],
                        value="groq",
                    )
                    oneclick_voice = gr.Textbox(
                        label="Hindi EdgeTTS Voice",
                        value="hi-IN-SwaraNeural",
                    )
                    oneclick_spec = gr.Textbox(
                        label="Locked Mastering Spec",
                        value="1080x1920 | 30fps | -16 LUFS | Auto-Scroll Karaoke",
                        interactive=False,
                    )
                with gr.Accordion("Optional TTS API Keys (Google Cloud / Azure Speech — Not Required)", open=False):
                    with gr.Row():
                        opt_gcloud_key = gr.Textbox(
                            label="Google Cloud TTS API Key (GOOGLE_TTS_API_KEY)",
                            type="password",
                            placeholder="Optional",
                        )
                        opt_gcloud_voice = gr.Textbox(
                            label="Google Cloud TTS Voice (GOOGLE_TTS_VOICE)",
                            placeholder="e.g. hi-IN-Chirp3-HD-Aoede",
                        )
                    with gr.Row():
                        opt_azure_key = gr.Textbox(
                            label="Azure Speech Key (AZURE_SPEECH_KEY)",
                            type="password",
                            placeholder="Optional",
                        )
                        opt_azure_region = gr.Textbox(
                            label="Azure Speech Region (AZURE_SPEECH_REGION)",
                            placeholder="e.g. centralindia",
                        )
                oneclick_preview_chk = gr.Checkbox(
                    label="Also Render 60s Preview MP4",
                    value=False,
                )
                oneclick_run_btn = gr.Button(
                    "Run One-Click Hindi .txt -> MP4",
                    variant="primary",
                )
                oneclick_status = gr.Textbox(label="Pipeline Status", interactive=False)
                with gr.Row():
                    oneclick_video = gr.Video(label="Final Karaoke MP4 (1080x1920)")
                    oneclick_audio = gr.Audio(label="Mastered Podcast MP3 (-16 LUFS)", type="filepath")
                with gr.Row():
                    oneclick_dl_mp4 = gr.File(label="Download MP4")
                    oneclick_dl_mp3 = gr.File(label="Download MP3")
                    oneclick_dl_srt = gr.File(label="Download SRT")
                    oneclick_dl_meta = gr.File(label="Download run_meta.json")

            with gr.Tab("2. Script & Director"):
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

            with gr.Tab("3. Local Render & A/B Listening"):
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

            with gr.Tab("4. Kaggle T4 Studio Bridge"):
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

            with gr.Tab("5. LLM Auth (Gemini & Groq)"):
                gr.Markdown(
                    "Sign in with your browser (**no credit card required**) for **Google Gemini** "
                    "and **Groq (`llama-3.3-70b-versatile`)**. Credentials are saved locally in "
                    "`~/.openaudiodrama/credentials.json` (never inside the git repo)."
                )
                with gr.Row():
                    with gr.Column():
                        gr.Markdown(f"### Google Gemini\n[Open Google AI Studio]({GOOGLE_AI_STUDIO_URL})")
                        google_login_btn = gr.Button("Login with Google (Open AI Studio)", variant="primary")
                        google_key_in = gr.Textbox(
                            label="Gemini API Key (AQ... or AIza...)",
                            type="password",
                            placeholder="Paste AQ... or AIza... key after Google sign-in",
                        )
                        google_save_btn = gr.Button("Verify & Save Gemini Key")
                        google_status = gr.Textbox(label="Gemini Auth Status", interactive=False)
                    with gr.Column():
                        gr.Markdown(f"### Groq (Free Llama 3.3 70B)\n[Open Groq Console]({GROQ_KEYS_URL})")
                        groq_login_btn = gr.Button("Browser Login (Open Groq Console)", variant="primary")
                        groq_key_in = gr.Textbox(
                            label="Groq API Key (gsk_...)",
                            type="password",
                            placeholder="Paste gsk_... key after Groq sign-in",
                        )
                        groq_save_btn = gr.Button("Verify & Save Groq Key")
                        groq_status = gr.Textbox(label="Groq Auth Status", interactive=False)

        gr.HTML(_STUDIO_FOOTER_HTML)

        google_login_btn.click(fn=_ui_open_google_login, outputs=google_status)
        google_save_btn.click(fn=_ui_save_google_key, inputs=google_key_in, outputs=google_status)
        groq_login_btn.click(fn=_ui_open_groq_login, outputs=groq_status)
        groq_save_btn.click(fn=_ui_save_groq_key, inputs=groq_key_in, outputs=groq_status)

        oneclick_run_btn.click(
            fn=_ui_run_one_click_hindi_mp4,
            inputs=[
                oneclick_upload,
                oneclick_select,
                oneclick_groq_key,
                oneclick_gemini_key,
                oneclick_provider,
                oneclick_voice,
                oneclick_preview_chk,
                opt_gcloud_key,
                opt_gcloud_voice,
                opt_azure_key,
                opt_azure_region,
            ],
            outputs=[
                oneclick_video,
                oneclick_audio,
                oneclick_dl_mp4,
                oneclick_dl_mp3,
                oneclick_dl_srt,
                oneclick_dl_meta,
                oneclick_status,
            ],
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
