$ErrorActionPreference = "Stop"

$AppHome = Join-Path $env:USERPROFILE ".openaudiodrama"
$VenvDir = Join-Path $AppHome "venv"
$WorkspaceDir = Join-Path $AppHome "workspace"
$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

Write-Host "=== Open Txt-to-Video Studio (Windows Bootstrap Installer) ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[INFO] Python not found. Attempting winget install Python 3.11..."
    winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
}

New-Item -ItemType Directory -Force -Path $AppHome, $WorkspaceDir | Out-Null

if (-not (Test-Path $VenvDir)) {
    Write-Host "[INFO] Creating virtual environment at $VenvDir..."
    python -m venv $VenvDir
}

$PyExe = Join-Path $VenvDir "Scripts\python.exe"
$PipExe = Join-Path $VenvDir "Scripts\pip.exe"

Write-Host "[INFO] Installing runtime dependencies (edge-tts, gradio, httpx, imageio-ffmpeg)..."
& $PyExe -m pip install --upgrade pip
& $PipExe install "pydantic>=2.7.0" "numpy>=1.26.0" "soundfile>=0.12.1" "edge-tts>=7.0.0" "gradio>=5.0.0" "httpx>=0.27.0" "imageio-ffmpeg>=0.5.1" "faster-whisper>=1.1.0" "jiwer>=3.0.4" "kokoro-onnx>=0.4.0"
& $PipExe install -e $RepoDir

# Verify bundled FFmpeg
& $PyExe -c "import imageio_ffmpeg; print('[OK] FFmpeg:', imageio_ffmpeg.get_ffmpeg_exe())"

# Check Devanagari font
$Nirmala = Join-Path $env:WINDIR "Fonts\Nirmala.ttf"
if (Test-Path $Nirmala) {
    Write-Host "[OK] Devanagari font found: $Nirmala" -ForegroundColor Green
} else {
    Write-Warning "Nirmala.ttf not found in Windows Fonts; install Noto Sans Devanagari for best Hindi rendering."
}

# Create Desktop launcher
$LauncherBat = Join-Path $AppHome "launch_studio.bat"
@"
@echo off
cd /d "$RepoDir"
"$PyExe" -m app.studio_ui
pause
"@ | Set-Content -Path $LauncherBat -Encoding ASCII

$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "Open Txt-to-Video Studio.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $LauncherBat
$Shortcut.WorkingDirectory = $RepoDir
$Shortcut.Description = "Launch Open Txt-to-Video Studio"
$Shortcut.Save()

Write-Host "[SUCCESS] Installed! Double-click 'Open Txt-to-Video Studio' on your Desktop to launch." -ForegroundColor Green
