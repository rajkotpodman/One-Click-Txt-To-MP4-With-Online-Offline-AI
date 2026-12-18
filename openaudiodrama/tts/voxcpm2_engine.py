from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

from openaudiodrama.tts.base import BaseTTSEngine


def build_from_pretrained_kwargs(
    from_pretrained_fn: Callable[..., Any],
    compute_major: Optional[int],
    load_denoiser: bool = False,
) -> Dict[str, Any]:
    """Build safe VoxCPM.from_pretrained kwargs using inspect.signature."""
    params = inspect.signature(from_pretrained_fn).parameters
    kwargs: Dict[str, Any] = {}
    if "load_denoiser" in params:
        kwargs["load_denoiser"] = load_denoiser
    if "optimize" in params:
        kwargs["optimize"] = bool(compute_major is not None and compute_major >= 8)
    return kwargs


def build_generate_kwargs(
    generate_fn: Callable[..., Any],
    text: str,
    anchor_wav: Optional[Path] = None,
    anchor_text: Optional[str] = None,
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
) -> Dict[str, Any]:
    """Build VoxCPM2 generate kwargs ensuring prompt_wav_path and prompt_text are paired."""
    params = inspect.signature(generate_fn).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: Dict[str, Any] = {}

    if "text" in params:
        kwargs["text"] = text

    if anchor_wav is not None and Path(anchor_wav).exists() and anchor_text:
        wav_val: Optional[str] = str(anchor_wav)
        txt_val: Optional[str] = str(anchor_text)
    else:
        wav_val = None
        txt_val = None

    if "prompt_wav_path" in params or has_varkw:
        kwargs["prompt_wav_path"] = wav_val
    if "prompt_text" in params or has_varkw:
        kwargs["prompt_text"] = txt_val
    if "cfg_value" in params or has_varkw:
        kwargs["cfg_value"] = cfg_value
    if "inference_timesteps" in params or has_varkw:
        kwargs["inference_timesteps"] = inference_timesteps
    return kwargs


def _invoke_generate(
    gen_fn: Callable[..., Any], text: str, gen_kwargs: Dict[str, Any]
) -> Any:
    """Invoke VoxCPM2 generate/wrapper, passing text positionally unless keyword-only."""
    params = inspect.signature(gen_fn).parameters
    call_kwargs = dict(gen_kwargs)
    call_kwargs.pop("text", None)

    text_param = params.get("text")
    if text_param is not None and text_param.kind == inspect.Parameter.KEYWORD_ONLY:
        return gen_fn(text=text, **call_kwargs)
    return gen_fn(text, **call_kwargs)


def _speaker_slug(speaker: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", speaker.strip().lower()).strip("_") or "narrator"


class VoxCPM2GPUEngine(BaseTTSEngine):
    """Studio GPU TTS engine powered by VoxCPM2 Voice Design (Kaggle T4 / CUDA)."""

    DEFAULT_MODEL_ID = "openbmb/VoxCPM2"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        load_denoiser: bool = False,
        anchor_dir: Optional[Path] = None,
    ) -> None:
        self.model_id = model_id
        self.load_denoiser = load_denoiser
        self.anchor_dir = Path(anchor_dir) if anchor_dir is not None else None
        self._model = None
        self._speaker_anchors: Dict[str, Tuple[Path, str]] = {}

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            import torch
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "VoxCPM2GPUEngine requires 'torch' and 'voxcpm' on a CUDA GPU environment "
                "(such as Kaggle T4). Install them in the GPU worker or use 'kokoro_cpu' locally."
            ) from exc

        compute_major: Optional[int] = None
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            compute_major = int(major)

        init_kwargs = build_from_pretrained_kwargs(
            VoxCPM.from_pretrained,
            compute_major=compute_major,
            load_denoiser=self.load_denoiser,
        )
        self._model = VoxCPM.from_pretrained(self.model_id, **init_kwargs)
        return self._model

    def _resolve_anchor(
        self,
        speaker: str,
        anchor_wav: Optional[Path],
        anchor_text: Optional[str],
        fallback_text: str,
        language: str = "en",
    ) -> Tuple[Optional[Path], Optional[str]]:
        lang_prefix = _speaker_slug(language or "en")
        key = f"{lang_prefix}_{_speaker_slug(speaker)}"
        if anchor_wav is not None and Path(anchor_wav).exists():
            wav_p = Path(anchor_wav)
            txt = (anchor_text or fallback_text).strip()
            self._speaker_anchors[key] = (wav_p, txt)
            return wav_p, txt

        if key in self._speaker_anchors:
            cached_wav, cached_txt = self._speaker_anchors[key]
            if cached_wav.exists():
                return cached_wav, cached_txt

        if self.anchor_dir is not None:
            disk_wav = self.anchor_dir / f"{key}.wav"
            disk_txt = self.anchor_dir / f"{key}.txt"
            if disk_wav.exists() and disk_txt.exists():
                txt = disk_txt.read_text(encoding="utf-8").strip()
                if txt:
                    self._speaker_anchors[key] = (disk_wav, txt)
                    return disk_wav, txt

        return None, None

    def synthesize(
        self,
        text: str,
        speaker: str,
        emotion: str,
        output_path: Path,
        voice_design: str = "",
        seed: int = 42,
        speed_multiplier: float = 1.0,
        anchor_wav: Optional[Path] = None,
        anchor_text: Optional[str] = None,
        language: str = "en",
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        model = self._load_model()
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        design_prompt = (
            voice_design.strip()
            if voice_design and voice_design.strip()
            else f"{emotion} expressive storytelling voice for {speaker}"
        )

        resolved_wav, resolved_txt = self._resolve_anchor(
            speaker=speaker,
            anchor_wav=anchor_wav,
            anchor_text=anchor_text,
            fallback_text=design_prompt,
            language=language,
        )

        gen_fn = getattr(model, "generate", None) or getattr(model, "_generate")
        gen_kwargs = build_generate_kwargs(
            gen_fn,
            text=text,
            anchor_wav=resolved_wav,
            anchor_text=resolved_txt,
        )
        wav = _invoke_generate(gen_fn, text, gen_kwargs)

        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1).astype(np.float32)

        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak > 0.99:
            audio = audio * (0.99 / peak)

        sample_rate: Optional[int] = getattr(
            getattr(model, "tts_model", None), "sample_rate", 44100
        )
        sf.write(str(output_path), audio, int(sample_rate or 44100), subtype="PCM_16")

        if resolved_wav is None and self.anchor_dir is not None:
            key = f"{_speaker_slug(language or 'en')}_{_speaker_slug(speaker)}"
            self.anchor_dir.mkdir(parents=True, exist_ok=True)
            cached_wav = self.anchor_dir / f"{key}.wav"
            cached_txt = self.anchor_dir / f"{key}.txt"
            sf.write(str(cached_wav), audio, int(sample_rate or 44100), subtype="PCM_16")
            cached_txt.write_text(text, encoding="utf-8")
            self._speaker_anchors[key] = (cached_wav, text)

        return output_path
