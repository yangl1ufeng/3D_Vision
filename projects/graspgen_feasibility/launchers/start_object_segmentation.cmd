@echo off
setlocal
cd /d "%~dp0..\"
if not exist ".venv-vision\Scripts\python.exe" (
  echo Missing .venv-vision. See docs\setup\LOCAL_RUNTIME_20261114.md.
  pause
  exit /b 1
)
".venv-vision\Scripts\python.exe" segment_objects.py %*
if errorlevel 1 (
  echo Segmentation window failed. Please copy the error above.
  pause
  exit /b 1
)
