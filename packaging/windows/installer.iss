; Inno Setup Script for Standalone Open Txt-to-Video Studio (Windows x64)
#define MyAppName "Open Txt-to-Video Studio"
#define MyAppVersion "1.0.3"
#define MyAppPublisher "Jignesh Kariya (rajkotpodman)"
#define MyAppURL "https://github.com/rajkotpodman/open-txt-to-video-studio"
#define MyAppExeName "OpenTxtToVideoStudio.exe"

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

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\dist\OpenTxtToVideoStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
