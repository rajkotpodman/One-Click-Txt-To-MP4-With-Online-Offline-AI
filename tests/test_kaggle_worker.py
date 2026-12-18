import json
import zipfile
from pathlib import Path

import gradio as gr
import pytest

from app.studio_ui import build_ui
from kaggle_worker.bridge import prepare_kaggle_bundle
from openaudiodrama.audio.acestep_bgm import AceStepBGMEngine
from openaudiodrama.audio.bgm_engine import BGM_ENGINE_REGISTRY, get_bgm_engine
from openaudiodrama.schema import DialogueLine, Scene, StoryManifest
from openaudiodrama.tts.voxcpm2_engine import (
    VoxCPM2GPUEngine,
    build_from_pretrained_kwargs,
    build_generate_kwargs,
)


def test_gpu_engines_import_and_raise_actionable_error_without_gpu_deps(tmp_path: Path):
    tts = VoxCPM2GPUEngine()
    bgm_strict = AceStepBGMEngine(fallback_procedural=False)

    with pytest.raises(RuntimeError, match="VoxCPM2GPUEngine requires"):
        tts.synthesize("Hello", "narrator", "neutral", tmp_path / "out.wav")

    with pytest.raises(RuntimeError, match="AceStepBGMEngine requires"):
        bgm_strict.generate_bgm("melancholic", 15.0, tmp_path / "bgm.wav")


def test_kaggle_notebook_is_valid_nbformat_v4():
    nb_path = Path("kaggle_worker/openaudiodrama_t4_worker.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_prepare_kaggle_bundle_and_sanitization(tmp_path: Path):
    manifest = StoryManifest(
        project_name="My Drama!",
        scenes=[
            Scene(
                scene_id="scene_001",
                chapter=1,
                title="Intro",
                bgm_mood="warm subtle cinematic ambient",
                lines=[DialogueLine(id="line_001", text="Hello world.")],
            )
        ],
    )
    manifest_path = tmp_path / "story_manifest.json"
    manifest.save(manifest_path)

    out_dir = tmp_path / "bundle_out"
    result = prepare_kaggle_bundle(
        manifest_path=manifest_path,
        out_dir=out_dir,
        kaggle_username="Rajkot Podman!@#",
        kernel_slug="My Kernel__Slug 01",
    )

    assert result["kernel_id"] == "rajkot-podman/my-kernel-slug-01"
    meta_path = Path(result["metadata_path"])
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["code_file"] == "openaudiodrama_t4_worker.ipynb"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "notebook"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True

    bundle_zip = Path(result["bundle_zip"])
    assert bundle_zip.exists()
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
        assert {
            "story_manifest.json",
            "openaudiodrama_t4_worker.ipynb",
            "render_on_kaggle.py",
            "kernel-metadata.json",
        }.issubset(names)


def test_gradio_ui_with_tab3_builds_cleanly():
    demo = build_ui()
    assert isinstance(demo, gr.Blocks)


def test_voxcpm2_signature_and_anchor_pairing(tmp_path: Path):
    def fake_from_pretrained(model_id, load_denoiser=True, optimize=True):
        return None

    def fake_generate(text, prompt_wav_path=None, prompt_text=None, cfg_value=2.0):
        return None

    # Compute capability < 8 (e.g. T4 sm_75) disables optimize, load_denoiser defaults False
    t4_kwargs = build_from_pretrained_kwargs(fake_from_pretrained, compute_major=7)
    assert t4_kwargs == {"load_denoiser": False, "optimize": False}

    ampere_kwargs = build_from_pretrained_kwargs(fake_from_pretrained, compute_major=8)
    assert ampere_kwargs == {"load_denoiser": False, "optimize": True}

    # Without anchor WAV, both prompt_wav_path and prompt_text must be None
    no_anchor = build_generate_kwargs(fake_generate, text="Hello", anchor_wav=None, anchor_text="ignored")
    assert no_anchor["prompt_wav_path"] is None
    assert no_anchor["prompt_text"] is None

    # With existing anchor WAV + text, both are set consistently
    anchor_wav = tmp_path / "elena.wav"
    anchor_wav.write_bytes(b"RIFF0000WAVEfmt ")
    with_anchor = build_generate_kwargs(
        fake_generate,
        text="Hello",
        anchor_wav=anchor_wav,
        anchor_text="Reference utterance.",
    )
    assert with_anchor["prompt_wav_path"] == str(anchor_wav)
    assert with_anchor["prompt_text"] == "Reference utterance."

    # Anchor caching on VoxCPM2GPUEngine
    engine = VoxCPM2GPUEngine(anchor_dir=tmp_path)
    resolved_wav, resolved_txt = engine._resolve_anchor("Elena", anchor_wav, "Ref text", "fallback")
    assert resolved_wav == anchor_wav
    assert resolved_txt == "Ref text"

    assert "procedural" in BGM_ENGINE_REGISTRY
    assert "acestep_gpu" in BGM_ENGINE_REGISTRY
    assert get_bgm_engine("procedural") is not None
