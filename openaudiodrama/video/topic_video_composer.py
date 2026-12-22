from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin
from openaudiodrama.video.card_templates import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    FOCUS_ZONES,
)
from openaudiodrama.video.scene_planner import ScenePlan, VisualScene, probe_audio_duration

MOTION_MODES: Tuple[str, ...] = ("zoom_in", "zoom_out", "pan_lr", "pan_tb")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(r"Video:.*?(\d{3,4})x(\d{3,4}).*?(\d+(?:\.\d+)?)\s*fps")
_AUDIO_STREAM_RE = re.compile(r"Audio:")


def clamp_xfade_duration(
    scenes: Sequence[VisualScene], requested_xfade_sec: float = 0.45
) -> float:
    """Clamp crossfade duration safely to scene lengths so timeline never drifts."""
    if len(scenes) < 2 or requested_xfade_sec <= 0.0:
        return 0.0
    min_dur = min(sc.end_sec - sc.start_sec for sc in scenes)
    max_allowed = min(0.6, max(0.0, 0.25 * min_dur))
    return round(min(requested_xfade_sec, max_allowed), 3)


def compute_segment_plan(
    scenes: Sequence[VisualScene],
    xfade_sec: float,
    fps: int = 30,
) -> List[Dict[str, Any]]:
    """Compute per-scene segment durations, frame counts, motion modes, and xfade offsets."""
    total = len(scenes)
    plan_items: List[Dict[str, Any]] = []
    cumulative_nominal = 0.0

    for idx, sc in enumerate(scenes):
        nominal_dur = sc.end_sec - sc.start_sec
        seg_dur = nominal_dur + xfade_sec if idx < total - 1 else nominal_dur
        frame_count = max(1, int(round(seg_dur * fps)))
        cumulative_nominal += nominal_dur
        plan_items.append(
            {
                "scene_index": sc.scene_index,
                "nominal_dur_sec": round(nominal_dur, 3),
                "seg_dur_sec": round(seg_dur, 3),
                "frame_count": frame_count,
                "motion_mode": MOTION_MODES[idx % len(MOTION_MODES)],
                "focus_regions": list(
                    FOCUS_ZONES.get(sc.template, ("wide", "left", "right", "top-visual", "full"))
                ),
                "beat_sec": 5.0,
                "xfade_offset_sec": round(cumulative_nominal, 3) if idx < total - 1 else None,
            }
        )
    return plan_items


def build_ken_burns_vf(
    motion_mode: str,
    frame_count: int,
    fps: int = 30,
    beat_sec: float = 5.0,
    focus_regions: Optional[Sequence[str]] = None,
) -> str:
    """Build subtle 5-second beat-paced Ken Burns FFmpeg filter for a 1080x1920 card."""
    del focus_regions
    d = max(1, int(frame_count))
    beat_frames = max(30, int(round(beat_sec * fps)))
    two_beat = beat_frames * 2
    four_beat = beat_frames * 4
    three_beat = beat_frames * 3

    phase_map = {
        "zoom_in": "0.0",
        "zoom_out": "1.57",
        "pan_lr": "0.78",
        "pan_tb": "2.35",
    }
    phase = phase_map.get(motion_mode, "0.0")

    # Subtle 5-second beat choreography (1.01x..1.07x) keeping top/bottom safe zones intact
    z_expr = f"1.04+0.03*sin(2*PI*on/{two_beat}+{phase})"
    x_expr = f"(iw-iw/zoom)*(0.5+0.25*sin(2*PI*on/{four_beat}+{phase}))"
    y_expr = f"(ih-ih/zoom)*(0.5+0.15*cos(2*PI*on/{three_beat}+{phase}))"

    return (
        f"scale=1296:2304,"
        f"zoompan=z={z_expr}:x={x_expr}:y={y_expr}:d={d}:s={CANVAS_WIDTH}x{CANVAS_HEIGHT}:fps={fps},"
        f"fps={fps},settb=AVTB,format=yuv420p"
    )


def _format_ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


_HANGING_SPLIT_WORDS = frozenset(
    {"में", "पर", "से", "को", "का", "की", "के", "ने", "और", "या", "एक", "यह", "वह", "कि"}
)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"[।,;|—]+|\s+(?=(?:और|बल्कि|लेकिन|क्योंकि|जिससे|जहाँ|जब|ताकि)\s+)"
)


def _split_long_clause(words: List[str], max_words: int = 5, max_chars: int = 26) -> List[str]:
    joined = " ".join(words)
    if len(words) <= max_words and len(joined) <= max_chars:
        return [joined]
    mid = len(words) // 2
    if words[mid - 1].rstrip(".,;:-—") in _HANGING_SPLIT_WORDS and mid + 1 < len(words):
        mid += 1
    elif words[mid - 1].rstrip(".,;:-—") in _HANGING_SPLIT_WORDS and mid - 1 >= 2:
        mid -= 1
    left = words[:mid]
    right = words[mid:]
    out: List[str] = []
    out.extend(
        _split_long_clause(left, max_words=max_words, max_chars=max_chars)
        if (len(left) > max_words or len(" ".join(left)) > max_chars) and len(left) > 1
        else [" ".join(left)]
    )
    out.extend(
        _split_long_clause(right, max_words=max_words, max_chars=max_chars)
        if (len(right) > max_words or len(" ".join(right)) > max_chars) and len(right) > 1
        else [" ".join(right)]
    )
    return out


def _split_cue_single_line_chunks(
    text: str,
    start_sec: float,
    end_sec: float,
    max_words: int = 5,
    max_chars: int = 26,
) -> List[Tuple[float, float, str]]:
    """Split an SRT cue into concise single-line chunks capped to fit one locked Fontsize."""
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", text.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return []

    raw_clauses = [
        c.strip(" ,;—-")
        for c in _CLAUSE_BOUNDARY_RE.split(cleaned)
        if c.strip(" ,;—-")
    ]
    if not raw_clauses:
        raw_clauses = [cleaned]

    merged_clauses: List[str] = []
    for cl in raw_clauses:
        cl_words = cl.split()
        starts_with_postpos = bool(cl_words and cl_words[0] in _HANGING_SPLIT_WORDS)
        if merged_clauses:
            candidate = f"{merged_clauses[-1]}, {cl}".strip(", ")
            if (len(cl_words) <= 2 or starts_with_postpos) and (
                len(candidate.split()) <= max_words and len(candidate) <= max_chars
            ):
                merged_clauses[-1] = candidate
                continue
        merged_clauses.append(cl)

    chunks: List[str] = []
    for cl in merged_clauses:
        words = cl.split()
        if len(words) <= max_words and len(cl) <= max_chars:
            chunks.append(cl)
        else:
            chunks.extend(_split_long_clause(words, max_words=max_words, max_chars=max_chars))

    total_chars = max(1, sum(len(c) for c in chunks))
    total_dur = max(0.2, end_sec - start_sec)
    cursor = start_sec
    timed: List[Tuple[float, float, str]] = []
    for i, chunk in enumerate(chunks):
        c_end = (
            end_sec
            if i == len(chunks) - 1
            else min(end_sec, cursor + max(0.25, total_dur * (len(chunk) / total_chars)))
        )
        if c_end > cursor:
            timed.append((cursor, c_end, chunk))
        cursor = c_end
    return timed


def _default_fonts_dir() -> Optional[Path]:
    for candidate in (Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts"), Path("/System/Library/Fonts")):
        if candidate.exists():
            return candidate
    return None


def write_safe_bottom_ass(
    srt_path: Path,
    ass_path: Path,
    max_duration_sec: Optional[float] = None,
) -> Path:
    """Convert SRT into a 1080x1920 PlayRes ASS file with compact bottom safe-zone captions."""
    from openaudiodrama.video.scene_planner import parse_srt_cues

    cues = parse_srt_cues(srt_path)
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {CANVAS_WIDTH}\n"
        f"PlayResY: {CANVAS_HEIGHT}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: TopSafe,Nirmala UI,70,&H00FFFFFF,&H0022D3EE,&H00080C14,&H88080C14,"
        "1,0,0,0,100,100,0,0,3,10,0,8,32,32,85,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: List[str] = []
    for cue in cues:
        if max_duration_sec is not None and cue.start_sec >= max_duration_sec:
            break
        end_t = min(cue.end_sec, max_duration_sec) if max_duration_sec is not None else cue.end_sec
        if end_t <= cue.start_sec:
            continue
        for c_start, c_end, chunk in _split_cue_single_line_chunks(
            cue.text, cue.start_sec, end_t, max_words=5, max_chars=26
        ):
            events.append(
                f"Dialogue: 0,{_format_ass_time(c_start)},{_format_ass_time(c_end)},"
                f"TopSafe,,0,0,0,,{chunk}"
            )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    resolved = path.resolve().as_posix()
    return resolved.replace(":", r"\:").replace("'", r"\'")


def build_xfade_filter_complex(
    segment_plan: Sequence[Dict[str, Any]],
    xfade_sec: float,
    srt_path: Optional[Path] = None,
    burn_captions: bool = False,
    fps: int = 30,
) -> Tuple[str, str]:
    """Construct FFmpeg filter_complex chaining xfade transitions and optional SRT burn-in."""
    n = len(segment_plan)
    if n == 0:
        raise ValueError("segment_plan cannot be empty.")

    parts: List[str] = []
    for i in range(n):
        parts.append(f"[{i}:v]fps={fps},settb=AVTB,setpts=PTS-STARTPTS[v{i}]")

    if n == 1:
        current_label = "v0"
    elif xfade_sec <= 0.0:
        concat_inputs = "".join(f"[v{i}]" for i in range(n))
        parts.append(f"{concat_inputs}concat=n={n}:v=1:a=0[vmerged]")
        current_label = "vmerged"
    else:
        current_label = "v0"
        for i in range(n - 1):
            offset = float(segment_plan[i]["xfade_offset_sec"])
            out_label = f"vx{i}"
            parts.append(
                f"[{current_label}][v{i + 1}]xfade=transition=fade:duration={xfade_sec:.3f}:offset={offset:.3f}[{out_label}]"
            )
            current_label = out_label

    if burn_captions and srt_path is not None:
        escaped_sub = _escape_ffmpeg_filter_path(srt_path)
        fonts_dir = _default_fonts_dir()
        fonts_arg = f":fontsdir='{_escape_ffmpeg_filter_path(fonts_dir)}'" if fonts_dir else ""
        if srt_path.suffix.lower() == ".ass":
            parts.append(f"[{current_label}]ass='{escaped_sub}'{fonts_arg}[vfinal]")
        else:
            style = (
                "FontName=Nirmala UI,FontSize=70,PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00080C14,BackColour=&H88080C14,"
                "BorderStyle=3,Outline=10,Shadow=0,Alignment=8,MarginV=85,MarginL=32,MarginR=32"
            )
            parts.append(
                f"[{current_label}]subtitles='{escaped_sub}'{fonts_arg}:force_style='{style}'[vfinal]"
            )
        current_label = "vfinal"

    return ";".join(parts), f"[{current_label}]"


def probe_video_stream(video_path: Path) -> Dict[str, Any]:
    """Probe MP4 duration, resolution, fps, and audio/video stream presence."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffmpeg_bin = get_ffmpeg_bin()
    proc = subprocess.run(
        [ffmpeg_bin, "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    stderr = proc.stderr or ""

    duration_sec = 0.0
    dm = _DURATION_RE.search(stderr)
    if dm:
        duration_sec = round(
            int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3)),
            3,
        )

    width = 0
    height = 0
    fps = 0.0
    vm = _VIDEO_STREAM_RE.search(stderr)
    if vm:
        width = int(vm.group(1))
        height = int(vm.group(2))
        fps = float(vm.group(3))

    return {
        "duration_sec": duration_sec,
        "width": width,
        "height": height,
        "fps": fps,
        "has_video": vm is not None,
        "has_audio": _AUDIO_STREAM_RE.search(stderr) is not None,
    }


def _render_scene_segment(
    ffmpeg_bin: str,
    png_path: Path,
    seg_path: Path,
    motion_mode: str,
    frame_count: int,
    fps: int,
) -> None:
    seg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_seg = seg_path.with_suffix(".tmp.mp4")
    vf = build_ken_burns_vf(motion_mode=motion_mode, frame_count=frame_count, fps=fps)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(png_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-r",
        str(fps),
        "-an",
        str(tmp_seg),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not tmp_seg.exists() or tmp_seg.stat().st_size == 0:
        raise RuntimeError(
            f"Segment render failed for {png_path.name}: {(proc.stderr or '')[-500:]}"
        )
    os.replace(tmp_seg, seg_path)


def compose_topic_video(
    plan_path: Path,
    cards_manifest_path: Path,
    audio_path: Path,
    output_path: Optional[Path] = None,
    srt_path: Optional[Path] = None,
    burn_captions: bool = False,
    xfade_sec: float = 0.45,
    fps: int = 30,
    keep_temp: bool = False,
    force: bool = False,
    max_duration_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Compose 1080x1920 Ken Burns + xfade + mastered audio into a sync-locked 9:16 MP4."""
    t_start = time.perf_counter()
    plan = ScenePlan.load(plan_path)
    cards_manifest = json.loads(Path(cards_manifest_path).read_text(encoding="utf-8"))
    cards_by_idx: Dict[int, Path] = {
        int(c["scene_index"]): Path(c["png_path"])
        for c in cards_manifest.get("cards", [])
    }

    for sc in plan.scenes:
        png = cards_by_idx.get(sc.scene_index)
        if png is None or not png.exists():
            raise FileNotFoundError(
                f"Missing rendered card PNG for scene {sc.scene_index}: {png}"
            )

    audio_path = Path(audio_path)
    audio_duration_sec = probe_audio_duration(audio_path)
    active_scenes = list(plan.scenes)
    if max_duration_sec is not None and max_duration_sec > 0.0:
        clipped: List[VisualScene] = []
        for sc in active_scenes:
            if sc.start_sec >= max_duration_sec:
                break
            if sc.end_sec > max_duration_sec:
                clipped.append(sc.model_copy(update={"end_sec": round(max_duration_sec, 3)}))
            else:
                clipped.append(sc)
        if clipped:
            active_scenes = clipped
            audio_duration_sec = min(audio_duration_sec, round(max_duration_sec, 3))

    resolved_output = (
        Path(output_path)
        if output_path is not None
        else Path("workspace") / f"{plan.stem}_topic_video_9x16.mp4"
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path("workspace") / f"{plan.stem}_video_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    clamped_xfade = clamp_xfade_duration(active_scenes, requested_xfade_sec=xfade_sec)
    segment_plan = compute_segment_plan(active_scenes, xfade_sec=clamped_xfade, fps=fps)
    ffmpeg_bin = get_ffmpeg_bin()

    # Step 1: Chunked per-scene segment rendering (resume-safe)
    segment_paths: List[Path] = []
    for item in segment_plan:
        idx = int(item["scene_index"])
        seg_path = tmp_dir / f"scene_{idx:02d}_seg.mp4"
        if force or not seg_path.exists() or seg_path.stat().st_size < 1024:
            _render_scene_segment(
                ffmpeg_bin=ffmpeg_bin,
                png_path=cards_by_idx[idx],
                seg_path=seg_path,
                motion_mode=str(item["motion_mode"]),
                frame_count=int(item["frame_count"]),
                fps=fps,
            )
        segment_paths.append(seg_path)

    # Step 2: xfade + optional caption burn-in + mastered audio mux
    caption_sub_path: Optional[Path] = srt_path
    if burn_captions and srt_path is not None and srt_path.suffix.lower() == ".srt":
        caption_sub_path = write_safe_bottom_ass(
            srt_path=srt_path,
            ass_path=tmp_dir / f"{plan.stem}_captions.ass",
            max_duration_sec=max_duration_sec,
        )

    filter_complex, video_map = build_xfade_filter_complex(
        segment_plan=segment_plan,
        xfade_sec=clamped_xfade,
        srt_path=caption_sub_path,
        burn_captions=burn_captions,
        fps=fps,
    )

    tmp_final = resolved_output.with_suffix(".tmp.mp4")
    cmd: List[str] = [ffmpeg_bin, "-y"]
    for seg in segment_paths:
        cmd.extend(["-i", str(seg)])
    audio_input_idx = len(segment_paths)
    cmd.extend(["-i", str(audio_path)])
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            video_map,
            "-map",
            f"{audio_input_idx}:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            "-shortest",
        ]
        + (["-t", f"{audio_duration_sec:.3f}"] if max_duration_sec is not None else [])
        + [str(tmp_final)]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not tmp_final.exists() or tmp_final.stat().st_size == 0:
        raise RuntimeError(
            f"Final topic video mux failed: {(proc.stderr or '')[-800:]}"
        )
    os.replace(tmp_final, resolved_output)

    if not keep_temp and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    probe = probe_video_stream(resolved_output)
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    delta_sec = round(abs(probe["duration_sec"] - audio_duration_sec), 3)

    meta: Dict[str, Any] = {
        "stem": plan.stem,
        "output_mp4": resolved_output.as_posix(),
        "file_size_bytes": resolved_output.stat().st_size,
        "audio_duration_sec": audio_duration_sec,
        "video_duration_sec": probe["duration_sec"],
        "duration_delta_sec": delta_sec,
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "has_video": probe["has_video"],
        "has_audio": probe["has_audio"],
        "scene_count": len(plan.scenes),
        "xfade_sec": clamped_xfade,
        "caption_mode": "srt_burn_in" if (burn_captions and srt_path) else "off",
        "elapsed_sec": elapsed_sec,
    }

    meta_path = Path("workspace") / f"{plan.stem}_master" / f"{plan.stem}_topic_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_path.with_suffix(".tmp")
    tmp_meta.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_meta, meta_path)
    return meta


def _resolve_stem_defaults(stem: str) -> Tuple[Path, Path, Path, Path, Path]:
    plan_path = Path("workspace") / f"{stem}_scene_plan.json"
    cards_manifest = Path("workspace") / f"{stem}_cards" / "render_manifest.json"
    master_dir = Path("workspace") / f"{stem}_master"
    audio_candidates = [master_dir / f"{stem}_podcast.mp3", master_dir / f"{stem}.mp3"]
    audio_path = next((p for p in audio_candidates if p.exists()), audio_candidates[0])
    srt_candidates = [master_dir / f"{stem}_podcast.srt", master_dir / f"{stem}.srt"]
    srt_path = next((p for p in srt_candidates if p.exists()), srt_candidates[0])
    out_mp4 = Path("workspace") / f"{stem}_topic_video_9x16.mp4"
    return plan_path, cards_manifest, audio_path, srt_path, out_mp4


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compose 1080x1920 Ken Burns + xfade topic video MP4 from rendered cards and mastered audio."
    )
    parser.add_argument("--stem", default=None, help="Project stem under workspace/ (e.g. jig2)")
    parser.add_argument("--plan", type=Path, default=None, help="ScenePlan JSON path")
    parser.add_argument("--cards-manifest", type=Path, default=None, help="cards render_manifest.json path")
    parser.add_argument("--audio", type=Path, default=None, help="Mastered podcast MP3 path")
    parser.add_argument("--srt", type=Path, default=None, help="Optional SRT path for caption burn-in")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output MP4 path")
    parser.add_argument("--burn-captions", action="store_true", help="Burn SRT captions in bottom safe zone")
    parser.add_argument("--xfade-sec", type=float, default=0.45, help="Crossfade duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Output video FPS")
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate scene segment MP4s")
    parser.add_argument("--force", action="store_true", help="Re-render intermediate scene segments")
    parser.add_argument("--duration", type=float, default=None, help="Optional max duration in seconds for quick preview")
    args = parser.parse_args(argv)

    if args.stem:
        d_plan, d_cards, d_audio, d_srt, d_out = _resolve_stem_defaults(args.stem)
        plan_path = args.plan or d_plan
        cards_manifest = args.cards_manifest or d_cards
        audio_path = args.audio or d_audio
        srt_path = args.srt or (d_srt if d_srt.exists() else None)
        out_path = args.output or d_out
    else:
        if not (args.plan and args.cards_manifest and args.audio):
            parser.error("Provide --stem OR --plan, --cards-manifest, and --audio.")
        plan_path = args.plan
        cards_manifest = args.cards_manifest
        audio_path = args.audio
        srt_path = args.srt
        out_path = args.output

    meta = compose_topic_video(
        plan_path=plan_path,
        cards_manifest_path=cards_manifest,
        audio_path=audio_path,
        output_path=out_path,
        srt_path=srt_path,
        burn_captions=args.burn_captions,
        xfade_sec=args.xfade_sec,
        fps=args.fps,
        keep_temp=args.keep_temp,
        force=args.force,
        max_duration_sec=args.duration,
    )
    print(
        f"[TOPIC VIDEO] mp4={meta['output_mp4']} size_bytes={meta['file_size_bytes']} "
        f"res={meta['width']}x{meta['height']} fps={meta['fps']} "
        f"audio_dur={meta['audio_duration_sec']}s video_dur={meta['video_duration_sec']}s "
        f"delta={meta['duration_delta_sec']}s elapsed={meta['elapsed_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
