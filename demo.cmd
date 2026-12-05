@echo off
rem Double-click to start the ChildSafe demo for a presentation and open it in the browser.
rem Phone alerts use the settings saved once with: scripts\web_demo.py --remember-phone
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_web_demo.ps1" -Demo
pause
