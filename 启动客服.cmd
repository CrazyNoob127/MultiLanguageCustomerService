@echo off
setlocal
title MultiLanguageCustomerService
set "options="
if /i "%~1"=="-NoBrowser" set "options=-NoBrowser"
cd /d "%~dp0" || exit /b 1
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Start-Services.ps1" %options%
if defined options exit /b %errorlevel%
if errorlevel 1 (
    pause
    exit /b 1
)
timeout /t 5 /nobreak >nul
exit /b 0
