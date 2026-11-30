; CrowdGPT Windows setup (Inno Setup 6).
;
; A thin, auditable bootstrapper: the .exe only carries install.bat and runs it,
; so installing with CrowdGPT-Setup.exe does exactly what the documented
;   curl ... install.bat && install.bat
; one-liner does (git + uv + Python 3.11, clone/sync the repo, installer.py,
; Start Menu/Desktop shortcuts, Add/Remove Programs entry, auto-update).
; No Python, no torch and no client code is frozen into the .exe: those come
; from the repository at install time, and client.py keeps auto-updating.
; Uninstall stays installer.py's own entry, so Setup registers none.
;
; Build:   python installer/make_icon.py
;          iscc /DAppVersion=4.5 installer\CrowdGPT.iss      -> installer\build\CrowdGPT-Setup.exe
; Silent:  CrowdGPT-Setup.exe /VERYSILENT /ARGS="--no-launch --headless"

#ifndef AppVersion
  #define AppVersion "0.0"
#endif

[Setup]
AppId={{6F1C9C3E-4B7A-4E0B-9D7E-2C1A5B8F3E42}
AppName=CrowdGPT
AppVersion={#AppVersion}
AppVerName=CrowdGPT {#AppVersion}
AppPublisher=CrowdGPT Project
AppPublisherURL=https://github.com/Vxtzq/CrowdGPT
AppSupportURL=https://github.com/Vxtzq/CrowdGPT/issues
VersionInfoVersion={#AppVersion}
VersionInfoDescription=CrowdGPT Setup
VersionInfoProductName=CrowdGPT
; Per-user install into %LOCALAPPDATA%\CrowdGPT (done by installer.py): no UAC prompt.
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CreateAppDir=no
DisableProgramGroupPage=yes
; Inno's default hides the Welcome page; show it, it explains what Setup downloads.
DisableWelcomePage=no
DisableReadyPage=yes
Uninstallable=no
CreateUninstallRegKey=no
LicenseFile=..\LICENSE
SetupIconFile=build\crowdgpt.ico
WizardStyle=modern
OutputDir=build
OutputBaseFilename=CrowdGPT-Setup
Compression=lzma2
SolidCompression=yes
SetupLogging=yes
#if Ver >= EncodeVer(6, 7, 0)
; Inno Setup 6.7+ enables Windows' RedirectionGuard on Setup by default, and
; child processes inherit it: it blocks junctions made by non-elevated users,
; which is exactly how uv links its managed Pythons ("uv python install 3.11"
; then fails). Setup runs unelevated and only launches install.bat, so the
; mitigation (aimed at elevated installers) protects nothing here.
RedirectionGuard=no
#endif

[Messages]
WelcomeLabel2=This will install CrowdGPT, the decentralized AI training client.%n%nSetup downloads git (if missing), uv, Python 3.11 and the CrowdGPT repository, then opens the CrowdGPT installer to detect your GPU and set everything up. A console window shows the progress.%n%nAn internet connection is required.

[Files]
Source: "..\install.bat"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Code]
var
  BootstrapRC: Integer;

function InstallArgs(): String;
begin
  { Extra arguments for install.bat, e.g. /ARGS="--no-launch --headless". }
  Result := ExpandConstant('{param:ARGS|}');
end;

procedure RunBootstrap();
var
  Cmd: String;
  Show: Integer;
begin
  Cmd := '/c ""' + ExpandConstant('{tmp}\install.bat') + '" ' + InstallArgs();
  if WizardSilent() then begin
    { No keyboard in silent/CI runs: feed NUL so install.bat's final "pause" returns,
      and keep its console output in %TEMP%\CrowdGPT-install.log. }
    Cmd := Cmd + ' < nul > "' + ExpandConstant('{%TEMP}\CrowdGPT-install.log') + '" 2>&1';
    Show := SW_HIDE;
  end else
    Show := SW_SHOWNORMAL;
  Cmd := Cmd + '"';
  Log('Running: cmd.exe ' + Cmd);
  if not Exec(ExpandConstant('{cmd}'), Cmd, ExpandConstant('{tmp}'), Show,
              ewWaitUntilTerminated, BootstrapRC) then
    BootstrapRC := -1;
  Log('install.bat exit code: ' + IntToStr(BootstrapRC));
end;

function DescribeRC(): String;
begin
  { -1073741510 = 0xC000013A STATUS_CONTROL_C_EXIT: the console window was closed. }
  if BootstrapRC = -1073741510 then
    Result := 'the console window was closed before it finished'
  else
    Result := 'the installer exited with code ' + IntToStr(BootstrapRC);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    WizardForm.StatusLabel.Caption :=
      'Installing CrowdGPT: follow the console window, and press a key there when it says so.';
    RunBootstrap();
    if (BootstrapRC <> 0) and not WizardSilent() then
      MsgBox('CrowdGPT was not installed: ' + DescribeRC() + '.' + #13#10 + #13#10 +
             'The console window showed the reason. Fix it (for example the internet connection) ' +
             'and run CrowdGPT-Setup.exe again.', mbError, MB_OK);
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  { The Finished page would otherwise claim success after a failed install.bat. }
  if (CurPageID = wpFinished) and (BootstrapRC <> 0) then begin
    WizardForm.FinishedHeadingLabel.Caption := 'CrowdGPT Setup did not finish';
    WizardForm.FinishedLabel.Caption :=
      'CrowdGPT was not installed: ' + DescribeRC() + '.' + #13#10 + #13#10 +
      'Fix the problem shown in the console window, then run CrowdGPT-Setup.exe again.';
    { Caption changes don't resize the label; without this the last line is cut off. }
    WizardForm.AdjustLabelHeight(WizardForm.FinishedLabel);
  end;
end;

function GetCustomSetupExitCode(): Integer;
begin
  { Non-zero when install.bat failed, so scripted/CI installs can tell. }
  if BootstrapRC <> 0 then
    Result := 100
  else
    Result := 0;
end;
