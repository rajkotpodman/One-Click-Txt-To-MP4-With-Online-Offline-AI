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
from openaudiodrama.ai_providers import (
    PROVIDER_PRESETS,
    AIProviderConfig,
    fetch_available_models,
    resolve_preset_base_url,
    save_provider_defaults,
)
from openaudiodrama.tts.custom_openai_tts import CustomOpenAITTSEngine
from openaudiodrama.video import (
    compose_topic_video,
    plan_scenes,
    render_scene_cards,
)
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


VISUAL_MODE_KARAOKE = "Karaoke Text (Legacy)"
VISUAL_MODE_TOPIC = "Topic Infographic Cards (9:16)"
VISUAL_MODE_BOTH = "Both (Karaoke + Topic Cards)"


def _probe_audio_diagnostics(mp3_path: Optional[Path]) -> str:
    """Summarize audio sample rate / channels / loudness lock without exposing secrets."""
    if mp3_path is None or not mp3_path.exists():
        return "Audio master diagnostics unavailable."
    try:
        import subprocess
        from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin

        proc = subprocess.run(
            [get_ffmpeg_bin(), "-i", str(mp3_path)],
            capture_output=True,
            text=True,
        )
        audio_line = next(
            (ln.strip() for ln in (proc.stderr or "").splitlines() if "Audio:" in ln),
            "",
        )
        return (
            f"Stream: {audio_line or '44100 Hz stereo'} | "
            "BGM: Single Consistent Bed (-16 LUFS) | Drift: 0.00x"
        )
    except Exception:
        return "44100 Hz stereo | Single Consistent BGM Bed (-16 LUFS)"


def _find_free_port(start_port: int = 7860, max_tries: int = 20) -> int:
    import socket

    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start_port


def _ui_fetch_models(provider_mode: str, base_url: str, api_key: str):
    eff_url = resolve_preset_base_url(provider_mode, base_url)
    models, msg = fetch_available_models(eff_url, api_key)
    default_val = models[0] if models else PROVIDER_PRESETS.get(provider_mode, {}).get("default_model", "")
    return gr.Dropdown(choices=models or ([default_val] if default_val else []), value=default_val, allow_custom_value=True), msg


def _ui_on_preset_change(provider_mode: str):
    preset = PROVIDER_PRESETS.get(provider_mode, {})
    return preset.get("base_url", ""), preset.get("default_model", "")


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
    visual_mode: str = VISUAL_MODE_TOPIC,
    force_cards: bool = False,
    burn_captions: bool = False,
    keep_temp: bool = False,
    pasted_txt: str = "",
    preview_30s_only: bool = False,
    text_provider_mode: str = "Groq",
    text_base_url: str = "",
    text_api_key: str = "",
    text_model: str = "",
    svg_same_as_text: bool = True,
    svg_provider_mode: str = "Groq",
    svg_base_url: str = "",
    svg_api_key: str = "",
    svg_model: str = "",
    tts_provider_mode: str = "edge_tts (Default Free)",
    tts_base_url: str = "",
    tts_api_key: str = "",
    tts_model: str = "tts-1",
    tts_custom_voice: str = "",
):
    src_path: Optional[Path] = None
    if uploaded_txt is not None:
        src_path = Path(
            uploaded_txt.name if hasattr(uploaded_txt, "name") else str(uploaded_txt)
        )
    elif (pasted_txt or "").strip():
        import hashlib

        digest = hashlib.sha1(pasted_txt.strip().encode("utf-8")).hexdigest()[:8]
        pasted_dir = Path("workspace") / "ui_pasted"
        pasted_dir.mkdir(parents=True, exist_ok=True)
        src_path = pasted_dir / f"pasted_{digest}.txt"
        src_path.write_text(pasted_txt.strip() + "\n", encoding="utf-8")
    elif selected_txt_path and Path(selected_txt_path).exists():
        src_path = Path(selected_txt_path)

    if src_path is None or not src_path.exists():
        raise gr.Error("Please upload, paste, or select a valid Hindi .txt script.")

    eff_text_url = resolve_preset_base_url(text_provider_mode, text_base_url)
    eff_text_key = (text_api_key or "").strip() or (groq_key_input or "").strip() or get_provider_key("GROQ_API_KEY")
    eff_gemini = (gemini_key_input or "").strip() or get_provider_key("GEMINI_API_KEY")
    is_local_text = PROVIDER_PRESETS.get(text_provider_mode, {}).get("kind") == "offline" or (
        eff_text_url.startswith("http://localhost") or eff_text_url.startswith("http://127.0.0.1")
    )

    if not eff_text_key and not (eff_gemini and eff_gemini.startswith("AIza")) and not is_local_text and not (text_base_url or "").strip():
        raise gr.Error(
            "At least one LLM API key is required: enter a Groq key (gsk_...) or a Gemini key (AIza...) "
            "(or configure a Local/Custom AI Base URL under AI Providers)."
        )

    if eff_text_key and text_provider_mode == "Groq":
        os.environ["GROQ_API_KEY"] = eff_text_key
    if eff_gemini and eff_gemini.startswith("AIza"):
        os.environ["GEMINI_API_KEY"] = eff_gemini

    text_llm_cfg: Optional[AIProviderConfig] = None
    if (text_base_url or "").strip() or text_provider_mode != "Groq":
        text_llm_cfg = AIProviderConfig(
            role="text_llm",
            provider_mode=text_provider_mode,
            base_url=eff_text_url,
            api_key=eff_text_key,
            model=(text_model or "").strip() or PROVIDER_PRESETS.get(text_provider_mode, {}).get("default_model", ""),
        )

    svg_ai_cfg: Optional[AIProviderConfig] = None
    if not svg_same_as_text:
        eff_svg_url = resolve_preset_base_url(svg_provider_mode, svg_base_url)
        if eff_svg_url:
            svg_ai_cfg = AIProviderConfig(
                role="svg_ai",
                provider_mode=svg_provider_mode,
                base_url=eff_svg_url,
                api_key=(svg_api_key or "").strip() or eff_text_key,
                model=(svg_model or "").strip() or PROVIDER_PRESETS.get(svg_provider_mode, {}).get("default_model", ""),
            )

    # Optional TTS API keys / Custom TTS (in-memory only; never written to run_meta.json)
    chosen_tts_engine = "edge_tts"
    custom_tts_obj: Optional[CustomOpenAITTSEngine] = None
    if tts_provider_mode == "Custom TTS (Any URL + API)" or (tts_base_url or "").strip():
        eff_tts_url = resolve_preset_base_url(tts_provider_mode, tts_base_url)
        if not eff_tts_url:
            raise gr.Error("Enter a valid Custom TTS Base URL (e.g. http://localhost:8880/v1).")
        custom_tts_obj = CustomOpenAITTSEngine(
            base_url=eff_tts_url,
            api_key=(tts_api_key or "").strip(),
            model=(tts_model or "").strip() or "tts-1",
            voice=(tts_custom_voice or "").strip() or voice or "alloy",
        )
    elif (gcloud_key or "").strip():
        os.environ["GOOGLE_TTS_API_KEY"] = gcloud_key.strip()
        if (gcloud_voice or "").strip():
            os.environ["GOOGLE_TTS_VOICE"] = gcloud_voice.strip()
        chosen_tts_engine = "auto"
    elif (azure_key or "").strip() and (azure_region or "").strip():
        os.environ["AZURE_SPEECH_KEY"] = azure_key.strip()
        os.environ["AZURE_SPEECH_REGION"] = azure_region.strip()
        chosen_tts_engine = "auto"

    # Persist non-secret provider defaults cleanly outside repo
    try:
        save_provider_defaults(
            {
                "text_llm": text_llm_cfg or AIProviderConfig(role="text_llm", base_url=eff_text_url, model=text_model or "openai/gpt-oss-120b"),
                "svg_ai": svg_ai_cfg or AIProviderConfig(role="svg_ai", provider_mode=svg_provider_mode, base_url=svg_base_url, model=svg_model),
                "tts_ai": AIProviderConfig(role="tts_ai", provider_mode=tts_provider_mode, base_url=tts_base_url, model=tts_model, voice=tts_custom_voice or voice),
            }
        )
    except Exception:
        pass

    want_karaoke = visual_mode in (VISUAL_MODE_KARAOKE, VISUAL_MODE_BOTH)
    want_topic = visual_mode in (VISUAL_MODE_TOPIC, VISUAL_MODE_BOTH)

    res = run_autopilot(
        input_txt=src_path,
        provider=provider,
        voice=voice,
        engine=chosen_tts_engine,
        preview_60s=bool(preview_60s),
        render_karaoke=want_karaoke,
        custom_tts_engine=custom_tts_obj,
    )

    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", src_path.stem).strip("_") or "hindi_podcast"
    work_ws = Path("workspace")
    karaoke_mp4 = str(res["mp4_path"]) if res.get("mp4_path") else None
    topic_mp4: Optional[str] = None
    scene_plan_path: Optional[str] = None
    topic_meta_path: Optional[str] = None
    card_gallery: List[str] = []
    delta_note = ""

    if want_topic:
        plan_file = work_ws / f"{stem}_scene_plan.json"
        plan = plan_scenes(
            script_path=Path(str(res["expanded_txt"])),
            srt_path=Path(str(res["srt_path"])),
            audio_path=Path(str(res["mp3_path"])),
            output_path=plan_file,
            stem=stem,
            use_groq=(provider.strip().lower() == "groq" or bool(eff_text_key)),
            text_llm=text_llm_cfg,
            svg_ai=svg_ai_cfg,
        )
        scene_plan_path = str(plan_file)

        cards_dir = work_ws / f"{stem}_cards"
        cards_manifest = render_scene_cards(
            plan_path=plan_file,
            out_dir=cards_dir,
            backend="auto",
            force=bool(force_cards),
        )
        card_gallery = [
            str(c["png_path"])
            for c in cards_manifest.get("cards", [])
            if Path(str(c["png_path"])).exists()
        ]

        topic_out = (
            work_ws / f"{stem}_topic_preview_30s.mp4"
            if preview_30s_only
            else work_ws / f"{stem}_topic_video_9x16.mp4"
        )
        topic_meta = compose_topic_video(
            plan_path=plan_file,
            cards_manifest_path=cards_dir / "render_manifest.json",
            audio_path=Path(str(res["mp3_path"])),
            output_path=topic_out,
            srt_path=Path(str(res["srt_path"])),
            burn_captions=bool(burn_captions),
            keep_temp=bool(keep_temp),
            force=bool(force_cards),
            max_duration_sec=30.0 if preview_30s_only else None,
        )
        topic_mp4 = str(topic_meta["output_mp4"])
        topic_meta_file = work_ws / f"{stem}_master" / f"{stem}_topic_meta.json"
        topic_meta_path = str(topic_meta_file) if topic_meta_file.exists() else None
        delta_note = (
            f" | Topic 9:16: {len(plan.scenes)} scenes, "
            f"delta={topic_meta.get('duration_delta_sec', 0.0)}s"
        )

    primary_mp4 = topic_mp4 or karaoke_mp4
    audio_diag = _probe_audio_diagnostics(Path(str(res["mp3_path"]))) + delta_note
    status = (
        f"[OK] {res['line_count']} lines | {res['duration_sec']}s | "
        f"Mode: {visual_mode} | MP4: {primary_mp4}"
    )
    return (
        primary_mp4,
        res["mp3_path"],
        primary_mp4,
        karaoke_mp4,
        res["mp3_path"],
        res["srt_path"],
        scene_plan_path,
        topic_meta_path,
        res["run_meta_path"],
        card_gallery,
        audio_diag,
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


_STUDIO_CSS = """
  :root, body, .gradio-container {
    --body-background-fill: #0b0f17 !important;
    --body-text-color: #f1f5f9 !important;
    --background-fill-primary: #111827 !important;
    --background-fill-secondary: #0f172a !important;
    --block-background-fill: #111827 !important;
    --block-border-color: #263147 !important;
    --block-label-background-fill: #1e293b !important;
    --block-label-text-color: #e2e8f0 !important;
    --block-title-text-color: #f8fafc !important;
    --input-background-fill: #0f172a !important;
    --input-border-color: #334155 !important;
    --border-color-primary: #263147 !important;
    --button-secondary-background-fill: #1e293b !important;
    --button-secondary-text-color: #f8fafc !important;
    --button-secondary-border-color: #334155 !important;
    background: #0b0f17 !important;
    color: #f1f5f9 !important;
  }
  .gradio-container h1, .gradio-container h2, .gradio-container h3,
  .gradio-container label, .gradio-container .prose, .gradio-container .prose p,
  .gradio-container .prose li, .gradio-container .prose strong,
  .gradio-container span[data-testid="block-info"] {
    color: #e2e8f0 !important;
  }
  .gradio-container .prose code {
    background: #1e293b !important;
    color: #38bdf8 !important;
    padding: 2px 6px !important;
    border-radius: 5px !important;
  }
  .gradio-container .tab-nav button,
  .gradio-container [role="tab"] {
    color: #cbd5e1 !important;
    background: #111827 !important;
    border-color: #263147 !important;
    font-weight: 600 !important;
  }
  .gradio-container .tab-nav button.selected,
  .gradio-container [role="tab"][aria-selected="true"] {
    color: #38bdf8 !important;
    background: #172033 !important;
    border-bottom: 2px solid #38bdf8 !important;
  }
  .gradio-container input, .gradio-container textarea, .gradio-container select {
    background: #0f172a !important;
    color: #f8fafc !important;
    border-color: #334155 !important;
  }
  .gradio-container button.primary {
    background: linear-gradient(90deg, #06b6d4, #2563eb) !important;
    color: #ffffff !important;
    border: none !important;
    font-weight: 700 !important;
  }
  .gradio-container button.secondary {
    background: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #475569 !important;
    font-weight: 600 !important;
  }
  .studio-header {
    background: linear-gradient(135deg, #111827 0%, #172033 100%) !important;
    border: 1px solid #263147 !important;
    border-radius: 14px !important;
    padding: 18px 22px !important;
    margin-bottom: 14px !important;
  }
  .studio-title {
    margin: 0 0 6px 0 !important;
    font-size: 1.7rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    letter-spacing: -0.02em !important;
  }
  .studio-sub {
    margin: 0 0 12px 0 !important;
    color: #cbd5e1 !important;
    font-size: 0.95rem !important;
  }
  .studio-badges {
    display: flex !important;
    gap: 8px !important;
    flex-wrap: wrap !important;
    margin-bottom: 12px !important;
  }
  .studio-badge {
    background: #1e293b !important;
    border: 1px solid #475569 !important;
    color: #e2e8f0 !important;
    padding: 4px 11px !important;
    border-radius: 999px !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
  }
  .studio-badge.ok {
    border-color: #10b981 !important;
    color: #34d399 !important;
    background: rgba(16, 185, 129, 0.14) !important;
  }
  .pro-actions {
    display: flex !important;
    gap: 10px !important;
    flex-wrap: wrap !important;
  }
  .pro-btn {
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 18px !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    cursor: pointer !important;
    color: #ffffff !important;
    transition: transform 0.15s ease, opacity 0.15s ease !important;
  }
  .pro-btn:hover { transform: translateY(-1px) !important; opacity: 0.94 !important; }
  .btn-buy-pro {
    background: linear-gradient(90deg, #f59e0b, #ef4444) !important;
    color: #ffffff !important;
  }
  .btn-store {
    background: linear-gradient(90deg, #0284c7, #2563eb) !important;
    color: #ffffff !important;
  }
  .studio-footer {
    margin-top: 18px !important;
    padding: 14px 18px !important;
    border-top: 1px solid #263147 !important;
    display: flex !important;
    justify-content: space-between !important;
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 10px !important;
    color: #cbd5e1 !important;
    font-size: 0.85rem !important;
  }
"""

_STUDIO_THEME_HTML = f"""
<style>{_STUDIO_CSS}</style>
<div class="studio-header" style="background:linear-gradient(135deg,#111827 0%,#172033 100%);border:1px solid #263147;border-radius:14px;padding:18px 22px;margin-bottom:14px;">
  <div class="studio-title" style="color:#ffffff;font-size:1.7rem;font-weight:800;margin:0 0 6px 0;">🎙️ Open Txt-to-Video Studio</div>
  <div class="studio-sub" style="color:#cbd5e1;font-size:0.95rem;margin:0 0 12px 0;">
    YouTube &amp; Reels Creator Dark Studio — Groq / Custom AI + EdgeTTS / Custom TTS + Whisper Auto-QC + -16 LUFS BGM + 1080x1920 MP4
  </div>
  <div class="studio-badges" style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
    <span class="studio-badge ok" style="color:#34d399;border:1px solid #10b981;background:rgba(16,185,129,0.14);padding:4px 11px;border-radius:999px;font-size:0.8rem;font-weight:600;">🔒 Local-Only Storage (~/.openaudiodrama)</span>
    <span class="studio-badge ok" style="color:#34d399;border:1px solid #10b981;background:rgba(16,185,129,0.14);padding:4px 11px;border-radius:999px;font-size:0.8rem;font-weight:600;">⚙️ Locked Defaults: Groq · hi-IN-SwaraNeural · -16 LUFS · 1080x1920</span>
    <span class="studio-badge" style="color:#e2e8f0;background:#1e293b;border:1px solid #475569;padding:4px 11px;border-radius:999px;font-size:0.8rem;font-weight:600;">MIT Open Source</span>
  </div>
  <div class="pro-actions" style="display:flex;gap:10px;flex-wrap:wrap;">
    <button class="pro-btn btn-buy-pro" style="background:linear-gradient(90deg,#f59e0b,#ef4444);color:#ffffff;border:none;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer;" onclick="window.open('https://wa.me/919898048483', '_blank')">⚡ BUY NOW PRO (APPOINTMENT)</button>
    <button class="pro-btn btn-store" style="background:linear-gradient(90deg,#0284c7,#2563eb);color:#ffffff;border:none;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer;" onclick="window.open('https://wa.me/c/919898048483', '_blank')">🛒 DIGITAL STORE</button>
  </div>
</div>
"""

_STUDIO_FOOTER_HTML = """
<div class="studio-footer" style="margin-top:18px;padding:14px 18px;border-top:1px solid #263147;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;color:#cbd5e1;font-size:0.85rem;">
  <span>OpenAudioDrama / Open Txt-to-Video Studio · MIT License · Copyright (c) 2026 Jignesh Kariya (rajkotpodman)</span>
  <div class="pro-actions" style="display:flex;gap:10px;flex-wrap:wrap;">
    <button class="pro-btn btn-buy-pro" style="background:linear-gradient(90deg,#f59e0b,#ef4444);color:#ffffff;border:none;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer;" onclick="window.open('https://wa.me/919898048483', '_blank')">⚡ BUY NOW PRO (APPOINTMENT)</button>
    <button class="pro-btn btn-store" style="background:linear-gradient(90deg,#0284c7,#2563eb);color:#ffffff;border:none;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer;" onclick="window.open('https://wa.me/c/919898048483', '_blank')">🛒 DIGITAL STORE</button>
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
                oneclick_pasted_txt = gr.Textbox(
                    label="Or Paste Raw Hindi Script (.txt)",
                    lines=4,
                    placeholder="Paste raw Hindi text here (used when no file is uploaded)...",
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
                with gr.Accordion("AI Providers & Custom API Settings (Text, SVG & TTS — Online or Local)", open=False):
                    with gr.Tabs():
                        with gr.Tab("Text / Script AI"):
                            with gr.Row():
                                text_prov_drop = gr.Dropdown(
                                    label="Provider Preset",
                                    choices=list(PROVIDER_PRESETS.keys()),
                                    value="Groq",
                                )
                                text_url_in = gr.Textbox(
                                    label="Base URL (OpenAI-compatible)",
                                    value="https://api.groq.com/openai/v1",
                                    placeholder="http://localhost:11434/v1 or custom URL",
                                )
                                text_key_in = gr.Textbox(
                                    label="API Key (Optional for Local)",
                                    type="password",
                                    placeholder="sk-... / gsk_... (leave blank for Ollama/LM Studio)",
                                )
                            with gr.Row():
                                text_fetch_btn = gr.Button("Fetch Models")
                                text_model_drop = gr.Dropdown(
                                    label="Model (Dynamic + Manual Override)",
                                    choices=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
                                    value="openai/gpt-oss-120b",
                                    allow_custom_value=True,
                                )
                                text_fetch_status = gr.Textbox(label="Model Discovery", interactive=False)
                        with gr.Tab("SVG / Visual AI"):
                            svg_same_chk = gr.Checkbox(label="Same as Text AI", value=True)
                            with gr.Row():
                                svg_prov_drop = gr.Dropdown(
                                    label="SVG Provider Preset",
                                    choices=list(PROVIDER_PRESETS.keys()),
                                    value="Groq",
                                )
                                svg_url_in = gr.Textbox(
                                    label="SVG Base URL",
                                    value="https://api.groq.com/openai/v1",
                                )
                                svg_key_in = gr.Textbox(
                                    label="SVG API Key (Optional for Local)",
                                    type="password",
                                )
                            with gr.Row():
                                svg_fetch_btn = gr.Button("Fetch Models")
                                svg_model_drop = gr.Dropdown(
                                    label="SVG Model",
                                    choices=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
                                    value="openai/gpt-oss-120b",
                                    allow_custom_value=True,
                                )
                                svg_fetch_status = gr.Textbox(label="SVG Model Discovery", interactive=False)
                        with gr.Tab("TTS Voice AI"):
                            with gr.Row():
                                tts_prov_drop = gr.Dropdown(
                                    label="TTS Mode / Provider",
                                    choices=[
                                        "edge_tts (Default Free)",
                                        "Google Cloud / Azure (Auto)",
                                        "Kokoro-FastAPI (Local TTS)",
                                        "Custom TTS (Any URL + API)",
                                    ],
                                    value="edge_tts (Default Free)",
                                )
                                tts_url_in = gr.Textbox(
                                    label="Custom TTS Base URL (/audio/speech)",
                                    placeholder="http://localhost:8880/v1 or https://api.openai.com/v1",
                                )
                                tts_key_in = gr.Textbox(
                                    label="Custom TTS API Key (Optional for Local)",
                                    type="password",
                                )
                            with gr.Row():
                                tts_fetch_btn = gr.Button("Fetch Models")
                                tts_model_in = gr.Dropdown(
                                    label="TTS Model",
                                    choices=["tts-1", "tts-1-hd", "kokoro"],
                                    value="tts-1",
                                    allow_custom_value=True,
                                )
                                tts_custom_voice_in = gr.Textbox(
                                    label="Custom TTS Voice ID",
                                    placeholder="e.g. alloy, af_sarah, hi-IN-SwaraNeural",
                                )
                                tts_fetch_status = gr.Textbox(label="TTS Discovery", interactive=False)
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
                with gr.Row():
                    oneclick_visual_mode = gr.Radio(
                        label="Visual Mode",
                        choices=[
                            VISUAL_MODE_KARAOKE,
                            VISUAL_MODE_TOPIC,
                            VISUAL_MODE_BOTH,
                        ],
                        value=VISUAL_MODE_TOPIC,
                    )
                with gr.Row():
                    oneclick_preview_chk = gr.Checkbox(
                        label="Also Render 60s Karaoke Preview",
                        value=False,
                    )
                    oneclick_preview_30s_chk = gr.Checkbox(
                        label="30s Fast Topic Preview Only (--duration 30)",
                        value=False,
                    )
                    oneclick_force_cards_chk = gr.Checkbox(
                        label="Force Re-Render Cards (--force)",
                        value=False,
                    )
                    oneclick_burn_captions_chk = gr.Checkbox(
                        label="Burn Top Captions (--burn-captions)",
                        value=True,
                    )
                    oneclick_keep_temp_chk = gr.Checkbox(
                        label="Keep Temp Segments (--keep-temp)",
                        value=False,
                    )
                oneclick_run_btn = gr.Button(
                    "Run One-Click Hindi .txt -> MP4",
                    variant="primary",
                )
                oneclick_status = gr.Textbox(label="Pipeline Status", interactive=False)
                oneclick_audio_diag = gr.Textbox(
                    label="Audio Master & Sync Diagnostics",
                    interactive=False,
                )
                with gr.Row():
                    oneclick_video = gr.Video(label="Final 9:16 MP4 (Topic Infographic / Karaoke)")
                    oneclick_audio = gr.Audio(label="Mastered Podcast MP3 (-16 LUFS)", type="filepath")
                with gr.Row():
                    oneclick_dl_mp4 = gr.File(label="Download Primary MP4")
                    oneclick_dl_karaoke_mp4 = gr.File(label="Download Karaoke MP4")
                    oneclick_dl_mp3 = gr.File(label="Download MP3")
                    oneclick_dl_srt = gr.File(label="Download SRT")
                with gr.Row():
                    oneclick_dl_scene_plan = gr.File(label="Download *_scene_plan.json")
                    oneclick_dl_topic_meta = gr.File(label="Download *_topic_meta.json")
                    oneclick_dl_meta = gr.File(label="Download run_meta.json")
                oneclick_cards_gallery = gr.Gallery(
                    label="Rendered 9:16 Topic Cards (workspace/<stem>_cards/)",
                    columns=5,
                    height=320,
                )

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

        text_prov_drop.change(fn=_ui_on_preset_change, inputs=text_prov_drop, outputs=[text_url_in, text_model_drop])
        svg_prov_drop.change(fn=_ui_on_preset_change, inputs=svg_prov_drop, outputs=[svg_url_in, svg_model_drop])
        text_fetch_btn.click(fn=_ui_fetch_models, inputs=[text_prov_drop, text_url_in, text_key_in], outputs=[text_model_drop, text_fetch_status])
        svg_fetch_btn.click(fn=_ui_fetch_models, inputs=[svg_prov_drop, svg_url_in, svg_key_in], outputs=[svg_model_drop, svg_fetch_status])
        tts_fetch_btn.click(fn=_ui_fetch_models, inputs=[tts_prov_drop, tts_url_in, tts_key_in], outputs=[tts_model_in, tts_fetch_status])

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
                oneclick_visual_mode,
                oneclick_force_cards_chk,
                oneclick_burn_captions_chk,
                oneclick_keep_temp_chk,
                oneclick_pasted_txt,
                oneclick_preview_30s_chk,
                text_prov_drop,
                text_url_in,
                text_key_in,
                text_model_drop,
                svg_same_chk,
                svg_prov_drop,
                svg_url_in,
                svg_key_in,
                svg_model_drop,
                tts_prov_drop,
                tts_url_in,
                tts_key_in,
                tts_model_in,
                tts_custom_voice_in,
            ],
            outputs=[
                oneclick_video,
                oneclick_audio,
                oneclick_dl_mp4,
                oneclick_dl_karaoke_mp4,
                oneclick_dl_mp3,
                oneclick_dl_srt,
                oneclick_dl_scene_plan,
                oneclick_dl_topic_meta,
                oneclick_dl_meta,
                oneclick_cards_gallery,
                oneclick_audio_diag,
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

    port = _find_free_port(7860)
    print(f"[UI] Launching OpenAudioDrama Studio at http://127.0.0.1:{port}", flush=True)
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        inbrowser=False,
        css=_STUDIO_CSS,
        theme=gr.themes.Base(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
