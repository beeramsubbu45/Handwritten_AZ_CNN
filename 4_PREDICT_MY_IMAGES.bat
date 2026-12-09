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
title Step 4 - Predict unseen images
echo Predicting every image inside the "unseen_images" folder...
python predict.py
echo.
echo Result picture: outputs\unseen_predictions.png
pause
