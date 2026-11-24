@echo off
setlocal
cd /d "%~dp0..\"
if not exist ".venv-sim\Scripts\python.exe" (
  echo Missing .venv-sim.
  pause
  exit /b 1
)
echo Replaying the verified L2 sequence: cup, milk, then VE.
echo Uses saved GraspGen candidates. Results go to a new run folder.
".venv-sim\Scripts\python.exe" -m simulation.sequential_recovery --config configs/ve_recovery_L2_multiview_expanded.json %*
set "REPLAY_EXIT=%ERRORLEVEL%"
pause
exit /b %REPLAY_EXIT%
