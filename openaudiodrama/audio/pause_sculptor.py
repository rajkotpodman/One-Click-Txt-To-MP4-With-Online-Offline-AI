from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from openaudiodrama.schema import StoryManifest

TARGET_SAMPLE_RATE = 24000


def _apply_fade(audio: np.ndarray, sr: int, fade_ms: int) -> np.ndarray:
    if audio.size == 0 or fade_ms <= 0:
        return audio
    fade_samples = min(int(round(fade_ms * sr / 1000.0)), audio.size // 2)
    if fade_samples <= 0:
        return audio

    out = audio.copy()
    ramp_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    ramp_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp_in
    out[-fade_samples:] *= ramp_out
    return out


def sculpt_clip(
    audio: np.ndarray,
    sr: int,
    silence_db: float = -42.0,
    max_internal_silence_ms: int = 850,
    target_internal_silence_ms: int = 320,
    fade_ms: int = 20,
) -> np.ndarray:
    """Trim outer silence (keeping 40ms breath), compress long internal gaps, and fade."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim > 1:
        samples = np.mean(samples, axis=-1).astype(np.float32)
    if samples.size == 0:
        return samples

    threshold = 10.0 ** (silence_db / 20.0)
    active = np.abs(samples) > threshold
    active_indices = np.flatnonzero(active)
    if active_indices.size == 0:
        return _apply_fade(samples, sr, fade_ms)

    margin_samples = int(round(0.040 * sr))
    start_idx = max(0, int(active_indices[0]) - margin_samples)
    end_idx = min(samples.size, int(active_indices[-1]) + 1 + margin_samples)
    trimmed = samples[start_idx:end_idx]

    # Compress abnormally long internal silent runs
    max_gap = int(round(max_internal_silence_ms * sr / 1000.0))
    target_gap = int(round(target_internal_silence_ms * sr / 1000.0))

    silent_mask = np.abs(trimmed) <= threshold
    pieces: List[np.ndarray] = []
    n = trimmed.size
    i = 0
    while i < n:
        if not silent_mask[i]:
            j = i + 1
            while j < n and not silent_mask[j]:
                j += 1
            pieces.append(trimmed[i:j])
            i = j
        else:
            j = i + 1
            while j < n and silent_mask[j]:
                j += 1
            gap_len = j - i
            if gap_len > max_gap and target_gap < gap_len:
                head = target_gap // 2
                tail = target_gap - head
                pieces.append(trimmed[i : i + head])
                pieces.append(trimmed[j - tail : j])
            else:
                pieces.append(trimmed[i:j])
            i = j

    sculpted = np.concatenate(pieces) if pieces else trimmed
    return _apply_fade(sculpted, sr, fade_ms)


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.size == 0:
        return audio
    new_len = int(round(audio.size * dst_sr / src_sr))
    old_x = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _resolve_audio_path(audio_path: Optional[str]) -> Optional[Path]:
    if not audio_path:
        return None
    p = Path(audio_path)
    return p if p.is_absolute() else (Path.cwd() / p)


def assemble_voice_track(
    manifest_path: Path,
    out_wav: Path,
    out_srt: Path,
    room_tone_db: float = -60.0,
    allow_unverified: bool = False,
) -> Dict[str, object]:
    """Stitch sculpted dialogue clips with room-tone pauses and write WAV + SRT."""
    manifest_path = Path(manifest_path)
    out_wav = Path(out_wav)
    out_srt = Path(out_srt)

    manifest = StoryManifest.load(manifest_path)
    allowed_statuses = {"verified", "generated"} if allow_unverified else {"verified"}

    rng = np.random.default_rng(42)
    room_amp = 10.0 ** (room_tone_db / 20.0)

    segments: List[np.ndarray] = []
    srt_entries: List[Tuple[float, float, str]] = []
    scene_timings: List[Dict[str, object]] = []
    cursor_sec = 0.0
    lines_included = 0

    for scene in manifest.scenes:
        scene_start_sec: Optional[float] = None
        scene_end_sec: Optional[float] = None

        for line in scene.lines:
            if line.status not in allowed_statuses:
                continue
            audio_file = _resolve_audio_path(line.audio_path)
            if audio_file is None or not audio_file.exists():
                continue

            if scene_start_sec is None:
                scene_start_sec = cursor_sec

            raw_audio, sr = sf.read(str(audio_file), dtype="float32")
            if raw_audio.ndim > 1:
                raw_audio = np.mean(raw_audio, axis=-1).astype(np.float32)
            if sr != TARGET_SAMPLE_RATE:
                raw_audio = _resample_linear(raw_audio, sr, TARGET_SAMPLE_RATE)

            sculpted = sculpt_clip(raw_audio, TARGET_SAMPLE_RATE)
            clip_dur = sculpted.size / TARGET_SAMPLE_RATE
            start_sec = cursor_sec
            end_sec = start_sec + clip_dur

            segments.append(sculpted)
            srt_entries.append((start_sec, end_sec, f"[{line.speaker.upper()}] {line.text}"))
            cursor_sec = end_sec
            lines_included += 1

            pause_samples = int(round(max(0, line.pause_after_ms) * TARGET_SAMPLE_RATE / 1000.0))
            if pause_samples > 0:
                room_tone = (rng.standard_normal(pause_samples) * room_amp).astype(np.float32)
                segments.append(room_tone)
                cursor_sec += pause_samples / TARGET_SAMPLE_RATE

            scene_end_sec = cursor_sec

        if scene_start_sec is not None and scene_end_sec is not None:
            scene_timings.append(
                {
                    "scene_id": scene.scene_id,
                    "chapter": scene.chapter,
                    "title": scene.title,
                    "start_sec": round(scene_start_sec, 3),
                    "end_sec": round(scene_end_sec, 3),
                    "bgm_mood": scene.bgm_mood,
                    "bgm_lora": scene.bgm_lora,
                }
            )

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_srt.parent.mkdir(parents=True, exist_ok=True)

    full_track = (
        np.concatenate(segments)
        if segments
        else np.zeros(0, dtype=np.float32)
    )
    peak = float(np.max(np.abs(full_track))) if full_track.size > 0 else 0.0
    if peak > 0.99:
        full_track = full_track * (0.99 / peak)

    sf.write(str(out_wav), full_track, TARGET_SAMPLE_RATE, subtype="PCM_16")

    srt_blocks: List[str] = []
    for idx, (start_s, end_s, caption) in enumerate(srt_entries, start=1):
        srt_blocks.append(
            f"{idx}\n"
            f"{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n"
            f"{caption}\n"
        )
    out_srt.write_text("\n".join(srt_blocks), encoding="utf-8")

    return {
        "lines_included": lines_included,
        "duration_sec": round(full_track.size / TARGET_SAMPLE_RATE, 3),
        "out_wav": str(out_wav),
        "out_srt": str(out_srt),
        "scene_timings": scene_timings,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sculpt pauses and assemble a voice track WAV + SRT from a StoryManifest."
    )
    parser.add_argument("manifest_path", type=Path, help="Path to StoryManifest JSON")
    parser.add_argument("--out-wav", type=Path, required=True, help="Output WAV path")
    parser.add_argument("--out-srt", type=Path, required=True, help="Output SRT path")
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Include 'generated' lines in addition to 'verified' lines",
    )
    args = parser.parse_args(argv)

    summary = assemble_voice_track(
        manifest_path=args.manifest_path,
        out_wav=args.out_wav,
        out_srt=args.out_srt,
        allow_unverified=args.allow_unverified,
    )
    print(
        f"[SCULPTOR] lines={summary['lines_included']} "
        f"duration={summary['duration_sec']}s -> {summary['out_wav']}, {summary['out_srt']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
