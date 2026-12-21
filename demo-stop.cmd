@echo off
rem Double-click to stop the ChildSafe demo started by demo.cmd.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_web_demo.ps1"
pause
