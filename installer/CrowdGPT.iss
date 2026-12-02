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
; Two Setups at once would run two install.bat on the same repository.
SetupMutex=CrowdGPTSetupMutex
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
  PendingLines: TStringList;   { log lines not yet shown (see SyncLog) }
  LogFile: String;
  TextMode: Boolean;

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
  PendingLines := TStringList.Create;
end;

procedure SetStatus(const Text: String);
begin
  WizardForm.StatusLabel.Caption := Text;
  Log('Status: ' + Text);
end;

type
  TScrollInfo = record
    cbSize, fMask: DWORD;
    nMin, nMax, nPage, nPos, nTrackPos: Longint;
  end;

function GetScrollInfo(hWnd: Longint; nBar: Integer; var lpsi: TScrollInfo): BOOL;
  external 'GetScrollInfo@user32.dll stdcall';

function LogAtBottom(): Boolean;
{ True unless the user has scrolled the log up to read something. }
var
  SI: TScrollInfo;
begin
  Result := True;
  SI.cbSize := 28;     { SizeOf(SCROLLINFO) }
  SI.fMask := $17;     { SIF_ALL }
  if GetScrollInfo(LogMemo.Handle, 1 { SB_VERT }, SI) then
    if SI.nPage > 0 then
      Result := SI.nPos + SI.nPage >= SI.nMax;
end;

procedure AppendPendingToLog();
{ Move buffered lines into the log box and follow the end, like a terminal. }
begin
  if PendingLines.Count = 0 then
    Exit;
  { Keep at most 500 lines in the box; trim the cheap list, not the edit control. }
  while PendingLines.Count > 500 do
    PendingLines.Delete(0);
  if PendingLines.Count = 500 then
    LogMemo.Lines.Clear;
  LogMemo.Lines.AddStrings(PendingLines);
  PendingLines.Clear;
  while LogMemo.Lines.Count > 500 do
    LogMemo.Lines.Delete(0);
  LogMemo.SelStart := Length(LogMemo.Text);
  SendMessage(LogMemo.Handle, $00B7, 0, 0);   { EM_SCROLLCARET }
end;

procedure SyncLog();
{ Called on every poll. While the user has scrolled up to read, the log box is not
  touched at all: adding text to an edit control scrolls it to its caret, and any
  attempt to scroll back flickers or leaves the scroll bar stale. New lines wait
  in PendingLines and appear as soon as the user is back at the bottom. }
begin
  if (PendingLines.Count > 0) and LogAtBottom() then
    AppendPendingToLog();
end;

procedure ShowLine(const Line: String);
begin
  if not WizardSilent() then begin
    { No WebView2: install.bat switches installer.py to text mode, so no window opens. }
    if Pos('Falling back to headless', Line) > 0 then
      TextMode := True;
    { install.bat prints this right before installer.py starts. The status text is
      updated even while the user reads older lines. }
    if Pos('Launching installer.py', Line) > 0 then begin
      if TextMode then
        SetStatus('Installing CrowdGPT in text mode; progress is shown below.')
      else
        SetStatus('Continue in the CrowdGPT Installer window. When it says "CrowdGPT is ready", click Close.');
    end;
    PendingLines.Add(Line);
    if PendingLines.Count > 5000 then
      PendingLines.Delete(0);
  end;
end;

{ ---- running install.bat without blocking the wizard -------------------------
  Exec/ExecAndLogOutput wait inside Setup's UI thread, so the window can neither
  be moved nor clicked while install.bat runs. Instead start cmd.exe ourselves
  (CREATE_NO_WINDOW: no console at all, so installer.py has none to re-show),
  let it write the log file, and poll: new lines -> log box, then pump messages.
  Setup is a 32-bit process (Setup.e32), hence 32-bit handles and structures. }
type
  TStartupInfoW = record
    cb: DWORD;
    lpReserved, lpDesktop, lpTitle: Longint;
    dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags: DWORD;
    wShowWindow, cbReserved2: Word;
    lpReserved2, hStdInput, hStdOutput, hStdError: Longint;
  end;
  TProcessInformation = record
    hProcess, hThread: Longint;
    dwProcessId, dwThreadId: DWORD;
  end;
  TWinMsg = record
    hwnd: Longint;
    message: DWORD;
    wParam, lParam: Longint;
    time: DWORD;
    ptX, ptY: Longint;
    lPrivate: DWORD;
  end;

function CreateProcessW(lpApplicationName: Longint; lpCommandLine: String;
  lpProcessAttributes, lpThreadAttributes: Longint; bInheritHandles: BOOL; dwCreationFlags: DWORD;
  lpEnvironment: Longint; lpCurrentDirectory: String; var lpStartupInfo: TStartupInfoW;
  var lpProcessInformation: TProcessInformation): BOOL; external 'CreateProcessW@kernel32.dll stdcall';
function WaitForSingleObject(hHandle: Longint; dwMilliseconds: DWORD): DWORD;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function GetExitCodeProcess(hProcess: Longint; var lpExitCode: DWORD): BOOL;
  external 'GetExitCodeProcess@kernel32.dll stdcall';
function CloseHandle(hObject: Longint): BOOL; external 'CloseHandle@kernel32.dll stdcall';
function SetEnvironmentString(lpName, lpValue: String): BOOL;
  external 'SetEnvironmentVariableW@kernel32.dll stdcall';
function PeekMessageW(var lpMsg: TWinMsg; hWnd: Longint; wMsgFilterMin, wMsgFilterMax, wRemoveMsg: DWORD): BOOL;
  external 'PeekMessageW@user32.dll stdcall';
function TranslateMessage(var lpMsg: TWinMsg): BOOL; external 'TranslateMessage@user32.dll stdcall';
function DispatchMessageW(var lpMsg: TWinMsg): Longint; external 'DispatchMessageW@user32.dll stdcall';

var
  LinesShown: Integer;

procedure PumpMessages();
var
  M: TWinMsg;
begin
  while PeekMessageW(M, 0, 0, 0, 1 { PM_REMOVE }) do begin
    TranslateMessage(M);
    DispatchMessageW(M);
  end;
end;

procedure FlushLog(Final: Boolean);
var
  Lines: TArrayOfString;
  N, I: Integer;
begin
  { UTF-8 aware (install.bat runs "chcp 65001"), and readable while cmd still writes it. }
  if not LoadStringsFromLockedFile(LogFile, Lines) then
    Exit;
  N := GetArrayLength(Lines);
  if not Final then
    N := N - 1;            { the last line may still be incomplete }
  for I := LinesShown to N - 1 do
    ShowLine(Lines[I]);
  if N > LinesShown then
    LinesShown := N;
end;

procedure RunBootstrap();
var
  SI: TStartupInfoW;
  PI: TProcessInformation;
  Cmd: String;
  Code: DWORD;
begin
  LogFile := ExpandConstant('{%TEMP}\CrowdGPT-install.log');
  DeleteFile(LogFile);
  LinesShown := 0;
  TextMode := Pos('--headless', InstallArgs()) > 0;
  { stdout goes to a file, not a console, so Python would encode it with the ANSI
    code page (cp1252 on most systems). installer.py prints emoji, and the
    UnicodeEncodeError kills its install thread while the main thread waits
    forever (seen in CI). UTF-8 also matches how the log file is read. }
  SetEnvironmentString('PYTHONIOENCODING', 'utf-8');
  { stdin is NUL, so install.bat's final "pause" returns by itself. }
  Cmd :='"' + ExpandConstant('{cmd}') + '" /c ""' + ExpandConstant('{tmp}\install.bat') + '" ' +
         InstallArgs() + ' < nul > "' + LogFile + '" 2>&1"';
  Log('Running: ' + Cmd);
  SI.cb := 68;   { SizeOf(STARTUPINFOW) in a 32-bit process }
  if not CreateProcessW(0, Cmd, 0, 0, False, $08000000 { CREATE_NO_WINDOW }, 0,
                        ExpandConstant('{tmp}'), SI, PI) then begin
    BootstrapRC := -1;
    Log('CreateProcess failed: ' + SysErrorMessage(DLLGetLastError));
    Exit;
  end;
  while WaitForSingleObject(PI.hProcess, 200) = 258 { WAIT_TIMEOUT } do begin
    FlushLog(False);
    if not WizardSilent() then
      SyncLog();
    PumpMessages();
  end;
  FlushLog(True);
  if not WizardSilent() then
    SyncLog();
  if GetExitCodeProcess(PI.hProcess, Code) then
    BootstrapRC := Code
  else
    BootstrapRC := -1;
  CloseHandle(PI.hThread);
  CloseHandle(PI.hProcess);
  Log('install.bat exit code: ' + IntToStr(BootstrapRC));
end;

var
  PsPaths: TStringList;

procedure OnPsLine(const S: String; const Error, FirstLine: Boolean);
begin
  if not Error and (Trim(S) <> '') then
    PsPaths.Add(Trim(S));
end;

function RunningCrowdGPT(): String;
{ Path of a Python process running from a CrowdGPT install, or ''. installer.py
  deletes and recreates the venv, which fails half-way while the client holds it.
  Same folders as install.bat / installer.py: %USERPROFILE%\CrowdGPT (repo, venv
  with --no-integrate) and %LOCALAPPDATA%\CrowdGPT (installed app + venv). }
var
  Locator, Svc, Procs, P: Variant;
  I, RC: Integer;
  Exe, Repo, App: String;
begin
  Result := '';
  Repo := Lowercase(AddBackslash(ExpandConstant('{%USERPROFILE}')) + 'CrowdGPT\');
  App := Lowercase(AddBackslash(ExpandConstant('{%LOCALAPPDATA}')) + 'CrowdGPT\');
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Svc := Locator.ConnectServer('.', 'root\CIMV2');
    Procs := Svc.ExecQuery('SELECT ExecutablePath FROM Win32_Process WHERE Name LIKE ''python%''');
    for I := 0 to Procs.Count - 1 do begin
      P := Procs.ItemIndex(I);
      if not VarIsNull(P.ExecutablePath) then begin
        Exe := P.ExecutablePath;
        if (Pos(Repo, Lowercase(Exe)) = 1) or (Pos(App, Lowercase(Exe)) = 1) then begin
          Result := Exe;
          Exit;
        end;
      end;
    end;
  except
    { WMI (COM) refuses calls made while Windows dispatches an input-synchronous
      message, e.g. a Next click sent with SendMessage by accessibility or
      automation tools. Ask PowerShell instead. }
    Log('WMI process check failed (' + GetExceptionMessage + '); using PowerShell.');
    PsPaths := TStringList.Create;
    try
      if ExecAndLogOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
           '-NoProfile -NonInteractive -Command "Get-Process python*,pythonw* -ErrorAction SilentlyContinue | ForEach-Object { $_.Path }"',
           '', SW_HIDE, ewWaitUntilTerminated, RC, @OnPsLine) then
        for I := 0 to PsPaths.Count - 1 do
          if (Result = '') and ((Pos(Repo, Lowercase(PsPaths[I])) = 1) or (Pos(App, Lowercase(PsPaths[I])) = 1)) then
            Result := PsPaths[I];
    finally
      PsPaths.Free;
    end;
  end;
end;

function SetEnvironmentVariableW(lpName: String; lpValue: Longint): BOOL;
  external 'SetEnvironmentVariableW@kernel32.dll stdcall';

procedure ClearInheritedPSModulePath();
{ Started from a PowerShell 7 prompt (or a CI step running pwsh), Setup inherits
  pwsh's PSModulePath. install.bat installs uv with Windows PowerShell 5.1, which
  then tries to load pwsh 7's modules and fails ("The 'Get-ExecutionPolicy'
  command was found in the module 'Microsoft.PowerShell.Security', but the module
  could not be loaded" -> "uv install failed"). Without the variable, 5.1 uses its
  own default module path, as when started from Explorer. Children inherit this. }
begin
  if GetEnv('PSModulePath') <> '' then begin
    Log('Clearing inherited PSModulePath for child processes: ' + GetEnv('PSModulePath'));
    SetEnvironmentVariableW('PSModulePath', 0);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Exe: String;
begin
  ClearInheritedPSModulePath();
  Exe := RunningCrowdGPT();
  if Exe <> '' then
    Result := 'CrowdGPT is running (' + Exe + ').' + #13#10 + #13#10 +
              'Close CrowdGPT (also from the system tray), then click Back and Next to continue.';
end;

function DescribeRC(): String;
begin
  Result := 'the installer exited with code ' + IntToStr(BootstrapRC);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    SetStatus('Installing CrowdGPT. Its installer window opens in a moment; details below.');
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
