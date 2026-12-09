# Handwritten A-Z Alphabet Recognition (CNN + Tkinter)

A CNN that recognises handwritten capital letters A-Z, with a Tkinter app where you
draw a letter with the mouse and see the predicted letter and confidence score.

Full step-by-step instructions: **How_to_Run_the_Project.pdf**

## Easiest way (no typing)
Double-click in order: `1_SETUP.bat` -> (put dataset in `dataset`) -> `2_TRAIN_MODEL.bat` -> `3_OPEN_DRAWING_APP.bat` -> `6_MAKE_REPORT_PDF.bat`

## Quick start with commands (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

REM put the Kaggle dataset inside the "dataset" folder, then:
python train.py             REM train + evaluate + graphs + saves model
python app.py               REM drawing app (live demo)
python predict.py           REM predict images in unseen_images\
python evaluate.py          REM re-run evaluation on the test set
python generate_report.py   REM builds Project_Report.pdf from your results
```

## Files
| File | Purpose |
|---|---|
| config.py | Paths, hyper-parameters, your name for the report |
| data_loader.py | Loads the dataset (CSV or image folders), preprocessing, train/val/test split |
| train.py | Steps 1-11: builds, trains, evaluates and saves the CNN |
| evaluate.py | Test accuracy, confusion matrix, classification report, prediction grid |
| predict.py | Predicts letters in new images (unseen_images\ or any path) |
| app.py | Steps 12-14: Tkinter drawing interface |
| utils.py | Plotting helpers |
| generate_report.py | Creates the project report PDF |

## Outputs
- `models/handwritten_az_cnn.keras` - trained model (submission item 2)
- `outputs/` - dataset_samples, training_process, accuracy_graph, loss_graph,
  confusion_matrix, prediction_results, unseen_predictions (PNG), metrics.json, logs
- `outputs/screenshots/` - GUI screenshots (Save screenshot button) and your terminal screenshots
- `Project_Report.pdf` - report (submission item 3)
