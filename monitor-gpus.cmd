@echo off
chcp 65001 >nul
title GPU Server Monitor
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0monitor\start.ps1" %*
if errorlevel 1 pause
