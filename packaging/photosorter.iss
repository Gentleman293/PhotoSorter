; Установщик PhotoSorter (Inno Setup 6). Сначала соберите программу (build.ps1).
#define AppVersion "1.2.0"

[Setup]
AppId={{A576D8B2-634B-488C-89F7-8CFB71A735DE}
AppName=Сортировщик фото (PhotoSorter)
AppVersion={#AppVersion}
AppPublisher=Поспелов А.М.
DefaultDirName={autopf}\PhotoSorter
DefaultGroupName=PhotoSorter
OutputDir=..\installer_output
OutputBaseFilename=PhotoSorter-{#AppVersion}-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\PhotoSorter.exe
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать значок на рабочем столе"; Flags: unchecked

[Files]
Source: "..\dist\PhotoSorter\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Сортировщик фото"; Filename: "{app}\PhotoSorter.exe"
Name: "{autodesktop}\Сортировщик фото"; Filename: "{app}\PhotoSorter.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\PhotoSorter.exe"; Description: "Запустить программу"; Flags: nowait postinstall skipifsilent
