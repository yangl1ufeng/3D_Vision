@echo off
setlocal
cd /d "%~dp0..\"
if not exist ".venv-sim\Scripts\python.exe" (
  echo Missing .venv-sim. See docs\setup\LOCAL_RUNTIME_20261114.md.
  pause
  exit /b 1
)
echo Starting Grasp Studio at http://127.0.0.1:8765
echo Keep this window open while using the workbench. Press Ctrl+C to stop.
".venv-sim\Scripts\python.exe" -m workbench.server --open %*
if errorlevel 1 pause
