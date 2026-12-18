import tomllib
from pathlib import Path

import gradio as gr

from hf_space.app import build_space_ui
from hf_space.prepare_space import build_deploy_folder


def test_pyproject_toml_valid_and_version_1_0_0():
    pyproject = Path("pyproject.toml")
    assert pyproject.exists()
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "openaudiodrama"
    assert data["project"]["version"] == "1.0.0"
    assert "openaudiodrama" in data["project"]["scripts"]
    assert "openaudiodrama-ui" in data["project"]["scripts"]


def test_github_ci_workflow_exists():
    ci_path = Path(".github/workflows/ci.yml")
    assert ci_path.exists()
    content = ci_path.read_text(encoding="utf-8")
    assert "pytest" in content


def test_hf_space_frontmatter_ui_and_prepare_deploy(tmp_path: Path):
    readme = Path("hf_space/README.md")
    assert readme.exists()
    text = readme.read_text(encoding="utf-8")
    assert "sdk: gradio" in text
    assert "app_file: app.py" in text

    demo = build_space_ui()
    assert isinstance(demo, gr.Blocks)

    deploy_dir = build_deploy_folder(tmp_path / "hf_deploy", mode="gradio")
    assert (deploy_dir / "app.py").exists()
    assert (deploy_dir / "README.md").exists()
    assert (deploy_dir / "requirements.txt").exists()
    assert (deploy_dir / "openaudiodrama" / "pipeline.py").exists()
    assert (deploy_dir / "samples" / "demo_story.txt").exists()


def test_hf_static_space_prepare_deploy(tmp_path: Path):
    static_dir = build_deploy_folder(tmp_path / "hf_static_deploy", mode="static")
    readme = static_dir / "README.md"
    index = static_dir / "index.html"
    assert readme.exists()
    assert "sdk: static" in readme.read_text(encoding="utf-8")
    assert index.exists()
    index_text = index.read_text(encoding="utf-8")
    assert "releases/tag/v1.0.2" in index_text
    assert "demo_story_hi.mp3" in index_text
    assert "demo_story_gu.mp3" in index_text
    assert (static_dir / "audio" / "demo_before_voice.mp3").exists()
    assert (static_dir / "audio" / "demo_after_audiodrama.mp3").exists()
    assert (static_dir / "audio" / "demo_story_hi.mp3").exists()
    assert (static_dir / "audio" / "demo_story_gu.mp3").exists()
    assert (static_dir / "audio" / "demo_story.srt").exists()


def test_readme_and_showcase_audio_samples_exist():
    assert Path("README.md").exists() and Path("README.md").stat().st_size > 500
    before = Path("samples/audio/demo_before_voice.mp3")
    after = Path("samples/audio/demo_after_audiodrama.mp3")
    srt = Path("samples/audio/demo_story.srt")

    assert before.exists() and 10_000 < before.stat().st_size < 350_000
    assert after.exists() and 10_000 < after.stat().st_size < 350_000
    assert srt.exists() and srt.stat().st_size > 100
