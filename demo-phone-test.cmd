@echo off
rem Double-click to try the camera demo with a simulated phone: no real phone, no Render, no internet.
rem Real phones get no alerts from this run. Stop it with demo-stop.cmd.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_web_demo.ps1" -Demo -PhoneSim
pause
