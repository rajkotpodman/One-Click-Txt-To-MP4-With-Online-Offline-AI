; Inno Setup Script for Open Txt-to-Video Studio (Windows x64)
#define MyAppName "Open Txt-to-Video Studio"
#define MyAppVersion "1.0.2"
#define MyAppPublisher "Jignesh Kariya (rajkotpodman)"
#define MyAppURL "https://github.com/rajkotpodman/open-txt-to-video-studio"

[Setup]
AppId={{8F6E1A2D-9C4B-4D7A-91E2-0A7B3F22D101}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
DefaultDirName={localappdata}\OpenTxtToVideoStudio
DefaultGroupName={#MyAppName}
OutputDir=..\..\dist
OutputBaseFilename=Open-Txt-To-Video-Studio-Setup-win64
Compression=lzma
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Files]
Source: "..\..\openaudiodrama\*"; DestDir: "{app}\openaudiodrama"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\kaggle_worker\*"; DestDir: "{app}\kaggle_worker"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\samples\*"; DestDir: "{app}\samples"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "install_open_txt_to_video_studio.ps1"; DestDir: "{app}\packaging\windows"; Flags: ignoreversion

[Run]
Filename: "powershell.exe"; Parameters: "-ExecutionPolicy Bypass -File ""{app}\packaging\windows\install_open_txt_to_video_studio.ps1"""; Description: "Bootstrap Python environment, FFmpeg, and Studio dependencies"; Flags: postinstall runasoriginaluser
