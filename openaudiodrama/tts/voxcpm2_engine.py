from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from openaudiodrama.tts.base import BaseTTSEngine


class VoxCPM2GPUEngine(BaseTTSEngine):
    """Studio GPU TTS engine powered by VoxCPM2 Voice Design (Kaggle T4 / CUDA)."""

    DEFAULT_MODEL_ID = "openbmb/VoxCPM2"

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            import torch  # noqa: F401
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "VoxCPM2GPUEngine requires 'torch' and 'voxcpm' on a CUDA GPU environment "
                "(such as Kaggle T4). Install them in the GPU worker or use 'kokoro_cpu' locally."
            ) from exc

        self._model = VoxCPM.from_pretrained(self.model_id)
        return self._model

    def synthesize(
        self,
        text: str,
        speaker: str,
        emotion: str,
        output_path: Path,
        voice_design: str = "",
        seed: int = 42,
        speed_multiplier: float = 1.0,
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

        # Invoke VoxCPM2 Voice Design synthesis
        wav = model.generate(
            text=text,
            prompt_text=design_prompt,
            cfg_value=2.0,
            inference_timesteps=10,
        )

        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1).astype(np.float32)

        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak > 0.99:
            audio = audio * (0.99 / peak)

        sample_rate: Optional[int] = getattr(getattr(model, "tts_model", None), "sample_rate", 44100)
        sf.write(str(output_path), audio, int(sample_rate or 44100), subtype="PCM_16")
        return output_path
