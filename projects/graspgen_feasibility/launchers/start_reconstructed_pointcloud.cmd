@echo off
setlocal
cd /d "%~dp0..\"
".venv-vision\Scripts\python.exe" view_reconstructed_points.py %*
if errorlevel 1 pause
