import sys
import types
from pathlib import Path

import numpy as np

from openaudiodrama.tts.voxcpm2_engine import VoxCPM2GPUEngine


def _install_fake_torch(monkeypatch):
    fake_torch = types.SimpleNamespace(
        manual_seed=lambda s: None,
        cuda=types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_voxcpm2_synthesize_with_varargs_wrapper_signature(tmp_path: Path, monkeypatch):
    _install_fake_torch(monkeypatch)
    recorded = {}

    class _WrapperModel:
        class _TTS:
            sample_rate = 24000

        tts_model = _TTS()

        def _generate(self, text: str, prompt_wav_path=None, prompt_text=None, cfg_value=2.0, inference_timesteps=10):
            recorded["text"] = text
            recorded["prompt_wav_path"] = prompt_wav_path
            recorded["prompt_text"] = prompt_text
            return np.zeros(2400, dtype=np.float32)

        def generate(self, *args, **kwargs):
            return self._generate(*args, **kwargs)

    engine = VoxCPM2GPUEngine()
    engine._model = _WrapperModel()
    out_wav = tmp_path / "wrapper.wav"
    engine.synthesize("Namaste world", "elena", "neutral", out_wav, language="hi")

    assert out_wav.exists()
    assert recorded["text"] == "Namaste world"
    assert recorded["prompt_wav_path"] is None
    assert recorded["prompt_text"] is None


def test_voxcpm2_synthesize_with_explicit_and_kwonly_text_signatures(tmp_path: Path, monkeypatch):
    _install_fake_torch(monkeypatch)
    recorded = []

    class _ExplicitModel:
        def generate(self, text: str, prompt_wav_path=None, prompt_text=None):
            recorded.append(("explicit", text))
            return np.zeros(2400, dtype=np.float32)

    class _KwOnlyModel:
        def generate(self, *, text: str, prompt_wav_path=None, prompt_text=None):
            recorded.append(("kwonly", text))
            return np.zeros(2400, dtype=np.float32)

    engine = VoxCPM2GPUEngine()
    engine._model = _ExplicitModel()
    engine.synthesize("Explicit line", "narrator", "neutral", tmp_path / "explicit.wav")

    engine._model = _KwOnlyModel()
    engine.synthesize("KwOnly line", "narrator", "neutral", tmp_path / "kwonly.wav")

    assert recorded == [("explicit", "Explicit line"), ("kwonly", "KwOnly line")]
