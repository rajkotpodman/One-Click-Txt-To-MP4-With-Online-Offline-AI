import json
import zipfile
from pathlib import Path

import gradio as gr
import pytest

from app.studio_ui import build_ui
from kaggle_worker.bridge import prepare_kaggle_bundle
from openaudiodrama.audio.acestep_bgm import AceStepBGMEngine
from openaudiodrama.schema import DialogueLine, Scene, StoryManifest
from openaudiodrama.tts.voxcpm2_engine import VoxCPM2GPUEngine


def test_gpu_engines_import_and_raise_actionable_error_without_gpu_deps(tmp_path: Path):
    tts = VoxCPM2GPUEngine()
    bgm = AceStepBGMEngine()

    with pytest.raises(RuntimeError, match="VoxCPM2GPUEngine requires"):
        tts.synthesize("Hello", "narrator", "neutral", tmp_path / "out.wav")

    with pytest.raises(RuntimeError, match="AceStepBGMEngine requires"):
        bgm.generate_bgm("melancholic", 15.0, tmp_path / "bgm.wav")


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
