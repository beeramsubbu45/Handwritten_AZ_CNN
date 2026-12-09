"""
config.py
---------
Central configuration for the Handwritten A-Z Alphabet Recognition project.
Every other script imports its paths and hyper-parameters from here, so you
only need to change values in ONE place.
"""

import os
import string

# --------------------------------------------------------------------------
# Project / report information (edit these for your submission)
# --------------------------------------------------------------------------
AUTHOR = "Kadireddy Yashwanth Reddy"      # shown on the report cover page
INSTITUTION = ""                           # optional, e.g. college / course name

# --------------------------------------------------------------------------
# Folder layout (all paths are relative to this file, so the project works
# no matter where you unzip it)
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")          # put the Kaggle data here
MODEL_DIR = os.path.join(BASE_DIR, "models")             # trained model is saved here
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")           # graphs, logs, metrics
SCREENSHOT_DIR = os.path.join(OUTPUT_DIR, "screenshots")  # extra screenshots for the report
UNSEEN_DIR = os.path.join(BASE_DIR, "unseen_images")     # your own letter images to test

MODEL_PATH = os.path.join(MODEL_DIR, "handwritten_az_cnn.keras")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_checkpoint.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
TEST_DATA_PATH = os.path.join(OUTPUT_DIR, "test_data.npz")
REPORT_PATH = os.path.join(BASE_DIR, "Project_Report.pdf")

# --------------------------------------------------------------------------
# Data settings
# --------------------------------------------------------------------------
IMG_SIZE = 28                                   # every image becomes 28 x 28
CHANNELS = 1                                    # grayscale

# WHICH CHARACTERS TO RECOGNISE  (change this one word, then train again)
#   "all"       -> 62 classes: digits 0-9 + capitals A-Z + small letters a-z
#   "uppercase" -> 26 classes: capital letters A-Z only (as in the assignment sheet)
CLASS_MODE = "all"

if CLASS_MODE == "uppercase":
    CLASS_NAMES = list(string.ascii_uppercase)                                   # 26
    CLASSES_TEXT = "capital letters A-Z"
else:
    CLASS_NAMES = (list(string.digits) + list(string.ascii_uppercase)
                   + list(string.ascii_lowercase))                               # 62
    CLASSES_TEXT = "digits 0-9, capital letters A-Z and small letters a-z"
NUM_CLASSES = len(CLASS_NAMES)

PROJECT_TITLE = ("Handwritten A-Z Alphabet Recognition using a Convolutional Neural Network"
                 if CLASS_MODE == "uppercase" else
                 "Handwritten Character Recognition (0-9, A-Z, a-z) using a Convolutional Neural Network")

# The A-Z CSV dataset has ~370,000 images and is very unbalanced
# (e.g. 'O' has ~57k samples, 'I' has ~1k). Capping samples per class keeps
# training fast on a laptop CPU and reduces imbalance.
# 1500 x 62 classes = 93,000 images max: works on laptops with 4 GB RAM.
# If your laptop has 8 GB+ RAM you can try 4000 for higher accuracy.
# Set to 0 (or pass --max-per-class 0) to use every image (needs lots of RAM).
MAX_SAMPLES_PER_CLASS = 1500

# Split ratios: 70% train, 15% validation, 15% test
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Training hyper-parameters
# --------------------------------------------------------------------------
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 4


def use_trained_class_names():
    """After training, make every script use the classes the saved model was
    trained on (so changing CLASS_MODE later cannot confuse the app)."""
    global CLASS_NAMES, NUM_CLASSES
    import json
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            CLASS_NAMES = json.load(f)
        NUM_CLASSES = len(CLASS_NAMES)
    return CLASS_NAMES


def ensure_dirs():
    """Create the output folders if they do not exist yet."""
    for d in (DATASET_DIR, MODEL_DIR, OUTPUT_DIR, SCREENSHOT_DIR, UNSEEN_DIR):
        os.makedirs(d, exist_ok=True)
