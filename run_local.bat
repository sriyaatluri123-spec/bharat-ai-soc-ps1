@echo off
REM One-click offline laptop demo for Windows.
setlocal
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Please install Python 3.10+ from https://www.python.org/downloads/ and re-run this file.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating a local virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Failed to create .venv
    pause
    exit /b 1
  )
  set "PY=.venv\Scripts\python.exe"
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
) else (
  set "PY=.venv\Scripts\python.exe"
)

if not exist "models\crop_pest_vision_int8.onnx" (
  if not exist "models\crop_pest_vision_fp32.onnx" (
    echo No ONNX model found under models\. Train first:
    echo   %PY% vision\train.py
    echo Then re-run this file.
    pause
    exit /b 1
  )
)

set "BHARAT_HOST=127.0.0.1"
set "BHARAT_PORT=5000"
echo Starting offline Field Assistant at http://127.0.0.1:5000
echo You can turn Wi-Fi off. Close this window or press Ctrl+C to stop.
"%PY%" "app\app.py"
if errorlevel 1 pause
