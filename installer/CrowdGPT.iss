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
WelcomeLabel2=This will install CrowdGPT, the decentralized AI training client.%n%nSetup downloads git (if missing), uv, Python 3.11 and the CrowdGPT repository, then opens the CrowdGPT installer to detect your GPU and set everything up. Progress is shown in this window.%n%nAn internet connection is required.

[Files]
Source: "..\install.bat"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Code]
var
  BootstrapRC: Integer;
  LogMemo: TNewMemo;
  LogFile: String;

function InstallArgs(): String;
begin
  { Extra arguments for install.bat, e.g. /ARGS="--no-launch --headless". }
  Result := ExpandConstant('{param:ARGS|}');
end;

procedure InitializeWizard();
begin
  { A log box under the progress bar replaces the console window. }
  LogMemo := TNewMemo.Create(WizardForm);
  LogMemo.Parent := WizardForm.InstallingPage;
  LogMemo.Left := WizardForm.ProgressGauge.Left;
  LogMemo.Top := WizardForm.ProgressGauge.Top + WizardForm.ProgressGauge.Height + ScaleY(12);
  LogMemo.Width := WizardForm.ProgressGauge.Width;
  LogMemo.Height := WizardForm.InstallingPage.ClientHeight - LogMemo.Top - ScaleY(4);
  LogMemo.ReadOnly := True;
  LogMemo.WordWrap := False;
  LogMemo.ScrollBars := ssBoth;
  LogMemo.Font.Name := 'Consolas';
  LogMemo.Font.Size := 8;
  LogMemo.Visible := False;
end;

procedure OnBootstrapOutput(const S: String; const Error, FirstLine: Boolean);
var
  Line: String;
begin
  if Error then
    Line := '[Setup] ' + S
  else
    Line := S;
  { UTF-8: install.bat runs "chcp 65001" and installer.py prints emoji; ANSI would turn them into "?". }
  SaveStringsToUTF8File(LogFile, [Line], True);
  if not WizardSilent() then begin
    { install.bat prints this right before the CrowdGPT installer window opens. }
    if Pos('Launching installer.py', Line) > 0 then
      WizardForm.StatusLabel.Caption :=
        'Continue in the CrowdGPT Installer window. When it says "CrowdGPT is ready", click Close.';
    LogMemo.Lines.Add(Line);
    if LogMemo.Lines.Count > 500 then
      LogMemo.Lines.Delete(0);
    LogMemo.SelStart := Length(LogMemo.Text);
    SendMessage(LogMemo.Handle, $00B7, 0, 0);   { EM_SCROLLCARET: follow the newest line }
  end;
end;

procedure RunBootstrap();
var
  Cmd: String;
begin
  { No console window: ExecAndLogOutput (Inno 6.3+) runs install.bat hidden and hands
    every output line to OnBootstrapOutput. stdin is NUL, so install.bat's final
    "pause" returns by itself. The same lines go to %TEMP%\CrowdGPT-install.log. }
  LogFile := ExpandConstant('{%TEMP}\CrowdGPT-install.log');
  DeleteFile(LogFile);
  Cmd := '/c ""' + ExpandConstant('{tmp}\install.bat') + '" ' + InstallArgs() + ' < nul"';
  Log('Running: cmd.exe ' + Cmd);
  if not ExecAndLogOutput(ExpandConstant('{cmd}'), Cmd, ExpandConstant('{tmp}'), SW_SHOWNORMAL,
                          ewWaitUntilTerminated, BootstrapRC, @OnBootstrapOutput) then
    BootstrapRC := -1;
  Log('install.bat exit code: ' + IntToStr(BootstrapRC));
end;

function DescribeRC(): String;
begin
  Result := 'the installer exited with code ' + IntToStr(BootstrapRC);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    WizardForm.StatusLabel.Caption :=
      'Installing CrowdGPT. Its installer window opens in a moment; details below.';
    WizardForm.FilenameLabel.Caption := '';
    WizardForm.ProgressGauge.Style := npbstMarquee;   { duration is unknown }
    LogMemo.Visible := True;
    RunBootstrap();
    WizardForm.ProgressGauge.Style := npbstNormal;
    if (BootstrapRC <> 0) and not WizardSilent() then
      MsgBox('CrowdGPT was not installed: ' + DescribeRC() + '.' + #13#10 + #13#10 +
             'The log in the Setup window shows the reason. Fix it (for example the internet ' +
             'connection) and run CrowdGPT-Setup.exe again.', mbError, MB_OK);
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  { The Finished page would otherwise claim success after a failed install.bat. }
  if (CurPageID = wpFinished) and (BootstrapRC <> 0) then begin
    WizardForm.FinishedHeadingLabel.Caption := 'CrowdGPT Setup did not finish';
    WizardForm.FinishedLabel.Caption :=
      'CrowdGPT was not installed: ' + DescribeRC() + '.' + #13#10 + #13#10 +
      'The full log is in ' + LogFile + '. Fix the problem, then run CrowdGPT-Setup.exe again.';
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
