@echo off
where python >nul 2>&1
if errorlevel 1 goto :pylauncher
python "%~dp0scripts\check.py" %*
exit /b %ERRORLEVEL%
:pylauncher
py -3 "%~dp0scripts\check.py" %*
exit /b %ERRORLEVEL%
