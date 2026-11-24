@echo off
setlocal
cd /d "%~dp0..\"
set "CAMERA_PYTHON=.venv-camera\Scripts\python.exe"
if not exist "%CAMERA_PYTHON%" set "CAMERA_PYTHON=.venv-vision\Scripts\python.exe"
if not exist "%CAMERA_PYTHON%" (
  echo Missing camera environment. See docs\setup\LOCAL_RUNTIME_20261114.md.
  pause
  exit /b 1
)
echo Opening Gemini 2 live preview. Press Q or Esc in the image window to close.
"%CAMERA_PYTHON%" view_gemini2.py %*
if errorlevel 1 (
  echo Camera preview failed. Read the error above for missing dependencies or device errors.
  echo For device errors, check the USB connection and close other camera apps.
  pause
  exit /b 1
)
