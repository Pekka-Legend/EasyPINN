
#define MyAppName "EasyPINN"
#define MyAppVersion "1.0.3"
#define MyAppPublisher "PekkaLegend"

[Setup]
AppId={{A7F2C913-6D4B-4E81-9C35-82B6D10A4F73}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\PINN
DefaultGroupName={#MyAppName}
SetupIconFile=pinn.ico
UninstallDisplayIcon={app}\PINN.exe


PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

OutputDir=installer
OutputBaseFilename=EasyPINN-Setup

Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "dist\PINN\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "pinn.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\EasyPINN"; Filename: "{app}\PINN.exe"; IconFilename: "{app}\pinn.ico"
Name: "{autodesktop}\EasyPINN"; Filename: "{app}\PINN.exe"; IconFilename: "{app}\pinn.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\PINN.exe"; Description: "Launch PINN Experiment Manager"; Flags: postinstall skipifsilent
