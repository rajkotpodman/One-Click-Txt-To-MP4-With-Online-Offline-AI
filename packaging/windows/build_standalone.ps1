$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RootDir

Write-Host "=== Building Standalone Windows PyInstaller Bundle ===" -ForegroundColor Cyan

python -m pip install --upgrade pip
pip install "pydantic>=2.7.0" "numpy>=1.26.0" "soundfile>=0.12.1" "edge-tts>=7.0.0" "gradio>=5.0.0" "httpx>=0.27.0" "imageio-ffmpeg>=0.5.1" "faster-whisper>=1.1.0" "jiwer>=3.0.4" "kokoro-onnx>=0.4.0" "pyinstaller>=6.0.0"
pip install --no-deps -e .

New-Item -ItemType Directory -Force -Path "build\bin" | Out-Null
$FfmpegExe = python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
Copy-Item -Force $FfmpegExe "build\bin\ffmpeg.exe"

pyinstaller --noconfirm --clean --onedir `
  --name OpenTxtToVideoStudio `
  --add-data "openaudiodrama;openaudiodrama" `
  --add-data "app;app" `
  --add-data "kaggle_worker;kaggle_worker" `
  --add-data "samples;samples" `
  --add-binary "build\bin\ffmpeg.exe;." `
  --collect-all gradio `
  --collect-all gradio_client `
  --collect-all safehttpx `
  --collect-all groovy `
  --collect-all edge_tts `
  --collect-all imageio_ffmpeg `
  --collect-all faster_whisper `
  --collect-all kokoro_onnx `
  packaging\launcher.py

Write-Host "[OK] PyInstaller bundle ready at dist\OpenTxtToVideoStudio" -ForegroundColor Green
