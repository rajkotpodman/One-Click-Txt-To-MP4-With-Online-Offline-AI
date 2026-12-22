from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from openaudiodrama.audio.bgm_engine import build_bgm_engine
from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin
from openaudiodrama.audio.pause_sculptor import assemble_voice_track
from openaudiodrama.schema import StoryManifest


def _build_bgm_engine(engine_name: str):
    return build_bgm_engine(engine_name)


def _to_stored_path(path: Path) -> str:
    resolved = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_existing_path(raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path)
    return p if p.is_absolute() else (Path.cwd() / p)


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return slug or "openaudiodrama"


def _escape_ffmetadata(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", " ")
    )


def _write_ffmetadata(
    meta_path: Path, project_name: str, scene_timings: List[Dict[str, object]]
) -> None:
    lines = [
        ";FFMETADATA1",
        f"title={_escape_ffmetadata(project_name)}",
        "artist=OpenAudioDrama",
        "",
    ]
    for idx, scene in enumerate(scene_timings, start=1):
        start_ms = int(round(float(scene["start_sec"]) * 1000.0))
        end_ms = max(start_ms + 1, int(round(float(scene["end_sec"]) * 1000.0)))
        chapter_num = scene.get("chapter", idx)
        title = str(scene.get("title") or f"Scene {idx}")
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
                f"title={_escape_ffmetadata(f'Chapter {chapter_num}: {title}')}",
                "",
            ]
        )
    meta_path.write_text("\n".join(lines), encoding="utf-8")


def mix_and_master(
    manifest_path: Path,
    out_dir: Path,
    bgm_engine_name: str = "procedural",
    allow_unverified: bool = False,
    single_bgm_bed: bool = True,
    target_sample_rate: int = 44100,
) -> Dict[str, object]:
    """Assemble voice, generate/duck BGM, master, and export MP3 + chaptered M4B."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = StoryManifest.load(manifest_path)
    slug = _safe_slug(manifest.project_name)

    voice_wav = out_dir / "voice_track.wav"
    srt_path = out_dir / f"{slug}.srt"
    master_wav = out_dir / f"{slug}_master.wav"
    mp3_path = out_dir / f"{slug}.mp3"
    m4b_path = out_dir / f"{slug}.m4b"
    ffmeta_path = out_dir / "ffmetadata.txt"

    voice_summary = assemble_voice_track(
        manifest_path=manifest_path,
        out_wav=voice_wav,
        out_srt=srt_path,
        allow_unverified=allow_unverified,
    )
    total_dur = float(voice_summary["duration_sec"])
    scene_timings: List[Dict[str, object]] = list(voice_summary["scene_timings"])  # type: ignore[arg-type]
    if total_dur <= 0.0 or not scene_timings:
        raise ValueError("No verified/playable audio lines found to mix and master.")

    # Reload manifest and ensure BGM WAV exists per active scene
    manifest = StoryManifest.load(manifest_path)
    bgm_engine = _build_bgm_engine(bgm_engine_name)
    bgm_dir = out_dir / "bgm"
    bgm_dir.mkdir(parents=True, exist_ok=True)

    scene_by_id = {s.scene_id: s for s in manifest.scenes}
    bgm_paths: List[Path] = []
    if single_bgm_bed:
        primary_mood = str(scene_timings[0].get("bgm_mood") or "warm subtle cinematic ambient")
        bed_path = bgm_dir / "consistent_bed.wav"
        bed_lora = scene_by_id[str(scene_timings[0]["scene_id"])].bgm_lora
        bed_dur = min(60.0, max(2.0, total_dur) + 3.0)
        bgm_engine.generate_bgm(
            mood=primary_mood,
            duration_sec=bed_dur,
            output_path=bed_path,
            lora=bed_lora,
            seed=42,
        )
        stored_bed = _to_stored_path(bed_path)
        for timing in scene_timings:
            scene_by_id[str(timing["scene_id"])].bgm_path = stored_bed
        bgm_paths.append(bed_path)
    else:
        for idx, timing in enumerate(scene_timings):
            scene_id = str(timing["scene_id"])
            scene = scene_by_id[scene_id]
            existing_bgm = _resolve_existing_path(scene.bgm_path)
            if existing_bgm is not None and existing_bgm.exists() and existing_bgm.stat().st_size > 1000:
                bgm_paths.append(existing_bgm)
                continue

            scene_dur = max(2.0, float(timing["end_sec"]) - float(timing["start_sec"])) + 3.0
            target_bgm = bgm_dir / f"{scene_id}.wav"
            bgm_engine.generate_bgm(
                mood=scene.bgm_mood,
                duration_sec=scene_dur,
                output_path=target_bgm,
                lora=scene.bgm_lora,
                seed=42 + idx,
            )
            scene.bgm_path = _to_stored_path(target_bgm)
            bgm_paths.append(target_bgm)

    manifest.save(manifest_path)

    ffmpeg_bin = get_ffmpeg_bin()

    # Build FFmpeg filter_complex for BGM crossfade + sidechain ducking + loudnorm mastering
    cmd = [ffmpeg_bin, "-y", "-i", str(voice_wav)]
    for bgm_file in bgm_paths:
        cmd.extend(["-i", str(bgm_file)])

    filter_parts: List[str] = []
    if len(bgm_paths) == 1:
        filter_parts.append(
            f"[1:a]aresample={target_sample_rate},aformat=channel_layouts=stereo,"
            f"aloop=loop=-1:size=2000000000,"
            f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,volume=0.35[bgm_bed]"
        )
    else:
        prev_label = "1:a"
        for i in range(2, len(bgm_paths) + 1):
            out_label = f"xf{i - 1}"
            filter_parts.append(
                f"[{prev_label}][{i}:a]acrossfade=d=2.0:c1=tri:c2=tri[{out_label}]"
            )
            prev_label = out_label
        filter_parts.append(
            f"[{prev_label}]aresample={target_sample_rate},aformat=channel_layouts=stereo,"
            f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,volume=0.35[bgm_bed]"
        )

    filter_parts.append(
        f"[0:a]aresample={target_sample_rate},aformat=channel_layouts=stereo,asplit=2[voice_sc][voice_mix]"
    )
    filter_parts.append(
        "[bgm_bed][voice_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=450[bgm_ducked]"
    )
    filter_parts.append(
        "[voice_mix][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
        "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11[master]"
    )

    filter_complex = ";".join(filter_parts)
    subprocess.run(
        [
            *cmd,
            "-filter_complex",
            filter_complex,
            "-map",
            "[master]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(target_sample_rate),
            str(master_wav),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # Export MP3
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(master_wav),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            "-metadata",
            f"title={manifest.project_name}",
            "-metadata",
            "artist=OpenAudioDrama",
            str(mp3_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # Write FFMETADATA1 chapters and export M4B
    _write_ffmetadata(ffmeta_path, manifest.project_name, scene_timings)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(master_wav),
            "-i",
            str(ffmeta_path),
            "-map",
            "0:a",
            "-map_metadata",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-f",
            "mp4",
            str(m4b_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    return {
        "project_name": manifest.project_name,
        "duration_sec": total_dur,
        "chapters": len(scene_timings),
        "voice_wav": str(voice_wav),
        "master_wav": str(master_wav),
        "mp3_path": str(mp3_path),
        "mp3_bytes": mp3_path.stat().st_size,
        "m4b_path": str(m4b_path),
        "m4b_bytes": m4b_path.stat().st_size,
        "srt_path": str(srt_path),
        "srt_bytes": srt_path.stat().st_size,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mix voice + BGM with sidechain ducking and master MP3 + chaptered M4B."
    )
    parser.add_argument("manifest_path", type=Path, help="Path to StoryManifest JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--bgm-engine",
        choices=["procedural", "acestep_gpu"],
        default="procedural",
        help="BGM engine (default: procedural)",
    )
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Include 'generated' lines in addition to 'verified' lines",
    )
    args = parser.parse_args(argv)

    summary = mix_and_master(
        manifest_path=args.manifest_path,
        out_dir=args.out_dir,
        bgm_engine_name=args.bgm_engine,
        allow_unverified=args.allow_unverified,
    )
    print(
        f"[MASTER] duration={summary['duration_sec']}s chapters={summary['chapters']} "
        f"mp3={summary['mp3_bytes']}B m4b={summary['m4b_bytes']}B srt={summary['srt_bytes']}B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
