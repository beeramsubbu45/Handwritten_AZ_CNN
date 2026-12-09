@echo off
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set TF_ENABLE_ONEDNN_OPTS=0
title Step 1 - Setup
echo ============================================================
echo   STEP 1: SETUP  (installs everything the project needs)
echo   This takes 5-15 minutes. Keep the internet ON.
echo ============================================================
echo.
set PY=python
python --version >nul 2>nul
if errorlevel 1 (
  set PY=py
  py --version >nul 2>nul
  if errorlevel 1 (
    echo  ERROR: Python is not installed, or "Add python.exe to PATH" was not ticked.
    echo  Install Python 3.12 from python.org and tick "Add python.exe to PATH".
    echo.
    pause
    exit /b
  )
)
echo Python found:
%PY% --version
echo.
echo Creating the virtual environment (venv folder)...
%PY% -m venv venv
call venv\Scripts\activate.bat
echo.
echo Installing packages (TensorFlow is big, please wait)...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo  ERROR: Installation failed. See Problem 2 in the guide.
  pause
  exit /b
)
echo.
echo ============================================================
echo   SETUP FINISHED SUCCESSFULLY!
echo   Next: put the dataset in the "dataset" folder, then
echo   double-click 2_TRAIN_MODEL.bat
echo ============================================================
pause
