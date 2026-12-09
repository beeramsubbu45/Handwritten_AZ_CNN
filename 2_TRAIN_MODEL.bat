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
title Step 2 - Train the model
echo ============================================================
echo   STEP 2: TRAINING THE CNN  (10-30 minutes - do not close!)
echo ============================================================
python train.py
echo.
echo ============================================================
echo   If you see "Done!" above, training worked.
echo   Your graphs are in the "outputs" folder.
echo   Next: double-click 3_OPEN_DRAWING_APP.bat
echo ============================================================
pause
