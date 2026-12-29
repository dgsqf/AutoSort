; Inno Setup Installer Script for RAW Culler (Windows x86_64)
; Bundles raw-culler.exe with dynamically linked libraw_r.dll (LGPLv2.1) and DirectML onnxruntime.dll

[Setup]
AppId={{8F9B3A42-6D14-4F99-A8C1-2E5B7D4C9012}
AppName=RAW Culler
AppVersion=0.2.0
AppPublisher=RAW Culler Studio
DefaultDirName={autopf}\RAW Culler
DefaultGroupName=RAW Culler
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\dist
OutputBaseFilename=RawCuller-0.2.0-Windows-x86_64-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "..\..\staging\raw-culler.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\staging\models_manifest.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\staging\*.dll"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\RAW Culler"; Filename: "{app}\raw-culler.exe"
Name: "{autodesktop}\RAW Culler"; Filename: "{app}\raw-culler.exe"

[Run]
Filename: "{app}\raw-culler.exe"; Description: "Launch RAW Culler"; Flags: nowait postinstall skipifsilent
