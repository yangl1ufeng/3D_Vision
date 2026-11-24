@echo off
setlocal
cd /d "%~dp0..\"
if not exist ".venv-vision\Scripts\python.exe" (
  echo Missing .venv-vision.
  pause
  exit /b 1
)
".venv-vision\Scripts\python.exe" reconstruction_window.py
if errorlevel 1 pause
