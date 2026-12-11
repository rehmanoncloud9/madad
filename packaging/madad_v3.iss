; Madad 3: one click, no administrator rights, works offline.
[Setup]
AppId={{7C1F2B64-3A0D-4E7B-9B52-6D0E51A9C3F7}
AppName=Madad
AppVersion=3.0.0
AppPublisher=Madad
DefaultDirName={localappdata}\Programs\Madad
DisableProgramGroupPage=yes
DisableDirPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Madad_Setup_v3
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
SetupIconFile=madad.ico
UninstallDisplayIcon={app}\Madad.exe
CloseApplications=yes

[Files]
Source: "..\dist\Madad\*"; DestDir: "{app}"; Excludes: "*.gguf"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\dist\Madad\*.gguf"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs nocompression

[Icons]
Name: "{userprograms}\Madad"; Filename: "{app}\Madad.exe"
Name: "{userdesktop}\Madad"; Filename: "{app}\Madad.exe"

[Run]
Filename: "{app}\Madad.exe"; Description: "Open Madad"; Flags: postinstall nowait skipifsilent
