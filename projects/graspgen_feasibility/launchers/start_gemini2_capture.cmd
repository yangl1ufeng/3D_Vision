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
"%CAMERA_PYTHON%" -u probe_gemini2.py
set "CAPTURE_EXIT=%ERRORLEVEL%"
echo.
echo Capture saved under runs\gemini2_probe. Exit code: %CAPTURE_EXIT%
pause
exit /b %CAPTURE_EXIT%
