@echo off
cd /d "%~dp0.."
if not exist ".venv-sim\Scripts\python.exe" (
  echo Missing simulation environment .venv-sim
  pause
  exit /b 1
)
".venv-sim\Scripts\python.exe" -m simulation.automatic_clearing --config configs/automatic_clearing_L2_multiview.json %*
pause
