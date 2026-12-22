from __future__ import annotations

import argparse
import json
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openaudiodrama.agent.script_expander import expand_hindi_script
from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin
from openaudiodrama.audio.mixer_master import mix_and_master
from openaudiodrama.plugins.language_plugin import build_story_manifest
from openaudiodrama.schema import StoryManifest
from openaudiodrama.tts.edge_tts_engine import EdgeTTSEngine, scene_prosody_for_mood
from openaudiodrama.tts.runner import run_tts_pipeline

_DEFAULT_MOODS = (
    ("tense dark suspense", "tense"),
    ("melancholic calm sad", "softly"),
    ("tense suspense pulse", "tense"),
    ("warm hopeful ambient", "neutral"),
)


def _parse_srt_entries(srt_path: Path, max_duration: Optional[float] = None) -> List[Tuple[float, float, str]]:
    def _to_sec(ts: str) -> float:
        hms, ms = ts.strip().split(",")
        h, m, s = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    raw = srt_path.read_text(encoding="utf-8")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    entries: List[Tuple[float, float, str]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        s_str, e_str = lines[1].split("-->")
        start_s, end_s = _to_sec(s_str), _to_sec(e_str)
        if max_duration is not None and start_s >= max_duration:
            break
        if max_duration is not None:
            end_s = min(end_s, max_duration)
        clean_txt = re.sub(r"^\s*\[[A-Za-z0-9_.\s-]+\]\s*", "", " ".join(lines[2:])).strip()
        if clean_txt and end_s > start_s:
            entries.append((start_s, end_s, clean_txt))
    return entries


def _fmt_ass(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100.0)))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _render_karaoke_mp4(
    audio_path: Path,
    srt_path: Path,
    out_mp4: Path,
    duration: Optional[float] = None,
) -> Path:
    entries = _parse_srt_entries(srt_path, max_duration=duration)
    if not entries:
        raise ValueError(f"No subtitle entries found in {srt_path}")

    font_name = "Nirmala UI"
    ass_path = out_mp4.with_suffix(".ass")
    header = f"""[Script Info]
Title: OpenAudioDrama Autopilot Shorts
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Active,{font_name},56,&H0000FFFF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,2,0,5,70,70,0,1
Style: Dimmed,{font_name},42,&H00CCCCCC,&H00CCCCCC,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,1,0,5,90,90,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []
    for idx, (start_s, end_s, txt) in enumerate(entries):
        s_str, e_str = _fmt_ass(start_s), _fmt_ass(end_s)
        if idx > 0:
            prev_wrapped = r"\N".join(textwrap.wrap(entries[idx - 1][2], width=28))
            events.append(
                f"Dialogue: 0,{s_str},{e_str},Dimmed,,0,0,0,,"
                f"{{\\an5\\move(540,760,540,560,0,320)\\alpha&H88&\\fad(0,180)}}{prev_wrapped}"
            )

        words = txt.split()
        total_dur = max(0.1, end_s - start_s)
        weights = [max(2, len(w)) for w in words]
        w_sum = sum(weights) or 1
        lines_buf: List[List[str]] = [[]]
        cur_len = 0
        for w, wt in zip(words, weights):
            cs = max(8, int(round((total_dur * (wt / w_sum)) * 100.0)))
            if cur_len > 0 and cur_len + 1 + len(w) > 24:
                lines_buf.append([])
                cur_len = 0
            lines_buf[-1].append(f"{{\\kf{cs}}}{w}")
            cur_len += len(w) + (1 if cur_len > 0 else 0)
        karaoke_txt = r"\N".join(" ".join(ln) for ln in lines_buf)
        events.append(
            f"Dialogue: 1,{s_str},{e_str},Active,,0,0,0,,"
            f"{{\\an5\\move(540,1040,540,960,0,200)}}{karaoke_txt}"
        )
        if idx + 1 < len(entries):
            next_wrapped = r"\N".join(textwrap.wrap(entries[idx + 1][2], width=28))
            events.append(
                f"Dialogue: 0,{s_str},{e_str},Dimmed,,0,0,0,,"
                f"{{\\an5\\pos(540,1360)\\alpha&H78&\\fad(220,120)}}{next_wrapped}"
            )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")

    try:
        ass_arg = ass_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        ass_arg = ass_path.as_posix().replace(":", r"\:")

    fonts_dir = Path("C:/Windows/Fonts")
    vf = (
        f"ass='{ass_arg}':fontsdir='{fonts_dir.as_posix().replace(':', chr(92) + ':')}'"
        if fonts_dir.exists()
        else f"ass='{ass_arg}'"
    )

    ffmpeg_bin = get_ffmpeg_bin()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=1080x1920:r=30",
        "-i",
        str(audio_path),
    ]
    if duration is not None:
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend(
        [
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_mp4


def run_autopilot(
    input_txt: Path,
    out_mp4: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    provider: str = "groq",
    voice: str = "hi-IN-SwaraNeural",
    engine: str = "edge_tts",
    target_lines: Optional[int] = None,
    passes: int = 1,
    duration: Optional[float] = None,
    preview_60s: bool = False,
    render_karaoke: bool = True,
    custom_tts_engine=None,
) -> Dict[str, object]:
    """End-to-end Hindi Text -> Expanded Script -> Manifest -> TTS -> BGM Mix -> Shorts MP4."""
    input_txt = Path(input_txt)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", input_txt.stem).strip("_") or "hindi_podcast"
    base_ws = Path(work_dir) if work_dir is not None else Path("workspace")
    base_ws.mkdir(parents=True, exist_ok=True)
    out_mp4 = Path(out_mp4) if out_mp4 is not None else (base_ws / f"{slug}_shorts_karaoke.mp4")

    # 1. Expand / humanize script (read-only on input_txt)
    expanded_txt = base_ws / f"{slug}_expanded_human_speech_hi.txt"
    try:
        expand_hindi_script(
            input_path=input_txt,
            output_path=expanded_txt,
            provider=provider,
            target_lines=target_lines,
            passes=passes,
        )
    except Exception as exc:
        if provider.strip().lower() == "groq":
            print(f"[AUTOPILOT] Groq unavailable ({exc}); falling back to cleaned local lines.")
            expand_hindi_script(
                input_path=input_txt,
                output_path=expanded_txt,
                provider="none",
                target_lines=target_lines,
                passes=1,
            )
        else:
            raise

    # 2. Build multi-scene StoryManifest
    lines = [ln.strip() for ln in expanded_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunk_size = 14
    scenes_payload = []
    for idx in range(0, len(lines), chunk_size):
        scene_num = (idx // chunk_size) + 1
        mood, emo = _DEFAULT_MOODS[(scene_num - 1) % len(_DEFAULT_MOODS)]
        scenes_payload.append(
            {
                "chapter": scene_num,
                "title": f"Part {scene_num}",
                "bgm_mood": "warm subtle cinematic ambient",
                "lines": [
                    {
                        "speaker": "host",
                        "emotion": "neutral",
                        "text": txt,
                        "pause_after_ms": 380,
                    }
                    for txt in lines[idx : idx + chunk_size]
                ],
            }
        )

    raw_manifest = build_story_manifest(f"{slug}_podcast", "hi", scenes_payload)
    manifest = StoryManifest.model_validate(raw_manifest)
    for sc in manifest.scenes:
        sc.prosody_rate = 1.0
        sc.prosody_pitch_hz = 0

    manifest_path = base_ws / f"{slug}_manifest.json"
    manifest.save(manifest_path)

    # 3. Synthesize lines (with custom TTS engine or edge_tts or 3-engine router)
    audio_dir = base_ws / f"{slug}_audio"
    if custom_tts_engine is not None:
        for sc in manifest.scenes:
            for ln in sc.lines:
                wav_path = audio_dir / sc.scene_id / f"{ln.id}.wav"
                if ln.status in ("generated", "verified") and wav_path.exists() and wav_path.stat().st_size > 1000:
                    continue
                custom_tts_engine.synthesize(
                    ln.text,
                    ln.speaker,
                    ln.emotion,
                    wav_path,
                    speed_multiplier=sc.prosody_rate or 1.0,
                )
                ln.audio_path = wav_path.as_posix()
                ln.status = "generated"
                ln.attempts += 1
                manifest.save(manifest_path)
    elif engine.strip().lower() == "edge_tts":
        tts = EdgeTTSEngine(language="hi", voice=voice)
        for sc in manifest.scenes:
            for ln in sc.lines:
                wav_path = audio_dir / sc.scene_id / f"{ln.id}.wav"
                if ln.status in ("generated", "verified") and wav_path.exists() and wav_path.stat().st_size > 1000:
                    continue
                tts.synthesize(
                    ln.text,
                    ln.speaker,
                    ln.emotion,
                    wav_path,
                    speed_multiplier=sc.prosody_rate or 1.0,
                    pitch_hz=sc.prosody_pitch_hz or 0,
                )
                ln.audio_path = wav_path.as_posix()
                ln.status = "generated"
                ln.attempts += 1
                manifest.save(manifest_path)
    else:
        run_tts_pipeline(manifest_path, audio_dir, engine_name=engine)

    # 4. Mix hum-free procedural mood BGM (-16 LUFS)
    master_dir = base_ws / f"{slug}_master"
    mix_summary = mix_and_master(
        manifest_path=manifest_path,
        out_dir=master_dir,
        bgm_engine_name="procedural",
        allow_unverified=True,
    )

    # 5. Render optional 60s preview + full 1080x1920 karaoke MP4
    preview_mp4: Optional[Path] = None
    if preview_60s:
        preview_mp4 = base_ws / f"{slug}_preview_60s.mp4"
        _render_karaoke_mp4(
            audio_path=Path(str(mix_summary["mp3_path"])),
            srt_path=Path(str(mix_summary["srt_path"])),
            out_mp4=preview_mp4,
            duration=60.0,
        )

    if render_karaoke:
        _render_karaoke_mp4(
            audio_path=Path(str(mix_summary["mp3_path"])),
            srt_path=Path(str(mix_summary["srt_path"])),
            out_mp4=out_mp4,
            duration=duration,
        )

    meta = {
        "input_txt": str(input_txt),
        "expanded_txt": str(expanded_txt),
        "manifest_path": str(manifest_path),
        "mp3_path": str(mix_summary["mp3_path"]),
        "srt_path": str(mix_summary["srt_path"]),
        "preview_mp4": str(preview_mp4) if preview_mp4 else None,
        "mp4_path": str(out_mp4) if (render_karaoke and out_mp4.exists()) else None,
        "mp4_bytes": out_mp4.stat().st_size if (render_karaoke and out_mp4.exists()) else 0,
        "provider": provider,
        "voice": voice,
        "engine": engine,
        "line_count": len(lines),
        "duration_sec": float(mix_summary["duration_sec"]),
    }
    meta_path = master_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta["run_meta_path"] = str(meta_path)
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automated Hindi Text-to-MP4 Podcast & Shorts Agent."
    )
    parser.add_argument("input_txt", type=Path, help="Input Hindi .txt script")
    parser.add_argument(
        "--provider",
        choices=["groq", "auto", "gemini", "deepseek", "none"],
        default="groq",
        help="LLM expansion provider (default: groq)",
    )
    parser.add_argument(
        "--voice",
        default="hi-IN-SwaraNeural",
        help="EdgeTTS voice (default: hi-IN-SwaraNeural)",
    )
    parser.add_argument(
        "--engine",
        default="edge_tts",
        help="TTS engine override (default: edge_tts)",
    )
    parser.add_argument("--out-mp4", type=Path, default=None, help="Output MP4 path")
    parser.add_argument("--work-dir", type=Path, default=None, help="Working directory")
    parser.add_argument("--target-lines", type=int, default=None)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument(
        "--preview-60s",
        action="store_true",
        help="Also render a 60s preview MP4 alongside the full MP4",
    )
    args = parser.parse_args(argv)

    result = run_autopilot(
        input_txt=args.input_txt,
        out_mp4=args.out_mp4,
        work_dir=args.work_dir,
        provider=args.provider,
        voice=args.voice,
        engine=args.engine,
        target_lines=args.target_lines,
        passes=args.passes,
        duration=args.duration,
        preview_60s=args.preview_60s,
    )
    print(f"[AUTOPILOT] Done -> {result['mp4_path']} (meta: {result['run_meta_path']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
