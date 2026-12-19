@echo off
setlocal
title MultiLanguageCustomerService - Stop
cd /d "%~dp0" || exit /b 1
set "options="
if /i "%~1"=="-Preview" set "options=-Preview"
if /i "%~1"=="-ProjectOnly" set "options=-ProjectOnly"
if not "%~1"=="" if not defined options exit /b 2
if not "%~2"=="" exit /b 2
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Stop-Services.ps1" %options%
set "result=%errorlevel%"
if defined options exit /b %result%
if not "%result%"=="0" (
    pause
    exit /b %result%
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -Command "Start-Sleep -Seconds 3"
exit /b 0
