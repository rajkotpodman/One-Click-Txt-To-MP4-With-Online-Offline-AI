from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from openaudiodrama.audio.bgm_engine import BaseBGMEngine, ProceduralAmbientBGMEngine


class AceStepBGMEngine(BaseBGMEngine):
    """Studio GPU BGM engine powered by ACE-Step 1.5 with optional LoRA and safe CPU fallback."""

    SAMPLE_RATE = 48000

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        fallback_procedural: bool = True,
    ) -> None:
        self.model_dir = model_dir
        self.fallback_procedural = fallback_procedural
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        try:
            import torch
            from acestep.pipeline_ace_step import ACEStepPipeline
        except ImportError as exc:
            raise RuntimeError(
                "AceStepBGMEngine requires 'torch' and 'acestep' (ACE-Step 1.5) installed "
                "on a CUDA GPU environment (such as Kaggle T4). Use 'procedural' for CPU."
            ) from exc

        self._pipeline = ACEStepPipeline(
            checkpoint_dir=str(self.model_dir) if self.model_dir else None,
            dtype="bfloat16" if torch.cuda.is_available() else "float32",
        )
        return self._pipeline

    def generate_bgm(
        self,
        mood: str,
        duration_sec: float,
        output_path: Path,
        lora: Optional[str] = None,
        seed: int = 42,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            pipe = self._load_pipeline()
            import torch

            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

            caption = f"{mood}, instrumental only, no vocals, smooth cinematic underscore"
            lyrics = "[Instrumental]"
            target_dur = max(15.0, min(60.0, float(duration_sec)))

            if lora:
                if hasattr(pipe, "load_lora"):
                    pipe.load_lora(lora)
            else:
                print("[AceStepBGMEngine] Using base ACE-Step 1.5 (no LoRA).")

            audio_out = pipe(
                prompt=caption,
                lyrics=lyrics,
                audio_duration=target_dur,
                infer_step=27,
                guidance_scale=15.0,
                manual_seeds=[int(seed)],
            )

            audio = np.asarray(audio_out, dtype=np.float32)
            if audio.ndim == 1:
                audio = np.stack([audio, audio], axis=-1)
            elif audio.ndim == 2 and audio.shape[0] == 2 and audio.shape[1] > 2:
                audio = audio.T

            peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
            if peak > 0.95:
                audio = audio * (0.95 / peak)

            sf.write(str(output_path), audio, self.SAMPLE_RATE, subtype="PCM_16")
            return output_path
        except Exception as exc:
            if not self.fallback_procedural:
                raise
            print(
                f"[AceStepBGMEngine] Falling back to ProceduralAmbientBGMEngine ({exc})"
            )
            return ProceduralAmbientBGMEngine().generate_bgm(
                mood=mood,
                duration_sec=duration_sec,
                output_path=output_path,
                lora=lora,
                seed=seed,
            )
