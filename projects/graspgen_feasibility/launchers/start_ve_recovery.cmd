@echo off
setlocal
cd /d "%~dp0..\"
if not exist ".venv-sim\Scripts\python.exe" (
  echo Missing .venv-sim.
  pause
  exit /b 1
)
".venv-sim\Scripts\python.exe" -m simulation.sequential_recovery --config configs/ve_recovery_L1.json
pause
