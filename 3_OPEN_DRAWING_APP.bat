@echo off
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set TF_ENABLE_ONEDNN_OPTS=0
if not exist venv\Scripts\activate.bat (
  echo.
  echo  Setup is not done yet. First double-click 1_SETUP.bat
  echo.
  pause
  exit /b
)
call venv\Scripts\activate.bat
title Step 3 - Drawing app
echo Opening the drawing app... (takes about 10 seconds)
python app.py
