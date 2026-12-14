@echo off
title Basketball YOLO demo (port 8002)
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" -c "import torch" 2>nul
if errorlevel 1 (
  echo PyTorch belum terpasang. Pasang dulu sesuai https://pytorch.org/get-started/locally/
  pause
  exit /b 1
)
"%PY%" -c "import fastapi, uvicorn, ultralytics, cv2" 2>nul
if errorlevel 1 "%PY%" -m pip install -r requirements.txt

echo Demo berjalan di http://localhost:8002  (tutup jendela ini untuk berhenti)
"%PY%" -m uvicorn demo.server:app --port 8002
pause
