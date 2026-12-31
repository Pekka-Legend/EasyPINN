
#define MyAppName "EasyPINN"
#define MyAppVersion "1.0.0"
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
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64

OutputDir=installer
OutputBaseFilename=EasyPINN-Setup

Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "dist\PINN\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\EasyPINN"; Filename: "{app}\PINN.exe"
Name: "{autodesktop}\EasyPINN"; Filename: "{app}\PINN.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\PINN.exe"; Description: "Launch PINN Experiment Manager"; Flags: postinstall skipifsilent
