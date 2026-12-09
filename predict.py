"""
predict.py
----------
Predict letters in NEW images that were never part of the dataset
(photos of letters written on paper, drawings saved from the app, etc.).

Usage:
    python predict.py                          # every image inside unseen_images/
    python predict.py my_letter.png            # one image
    python predict.py img1.jpg img2.png folder # several files / folders

Tip: name files like  "A_1.png", "B-test.jpg"  (true letter first, then _ or -)
and the output figure will also show whether each prediction is correct.

Result figure: outputs/unseen_predictions.png
"""

import low_memory  # noqa: F401  (must be first: limits memory use)
import os
import re
import sys

import numpy as np
from PIL import Image

import config
import data_loader
import utils

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
TRUE_LABEL_PATTERN = re.compile(r"^([A-Za-z0-9])[_\-]")


def _collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p)
                            if f.lower().endswith(data_loader.IMAGE_EXTENSIONS))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"[predict] Not found: {p}")
    return files


def predict_files(files, model=None, quiet=False):
    """Preprocess images, run the CNN and save outputs/unseen_predictions.png."""
    if not files:
        if not quiet:
            print(f"[predict] No images found. Put .png/.jpg letter images in {config.UNSEEN_DIR}")
        return []
    if model is None:
        from evaluate import load_trained_model
        model = load_trained_model()

    images, true = [], []
    for f in files:
        with Image.open(f) as im:
            images.append(data_loader.preprocess_image(im))
        m = TRUE_LABEL_PATTERN.match(os.path.basename(f))
        label = m.group(1) if m else None
        if label and label not in config.CLASS_NAMES:
            label = label.upper()                       # capitals-only model
        true.append(config.CLASS_NAMES.index(label) if label in config.CLASS_NAMES else None)

    probs = model.predict(data_loader.to_model_input(np.stack(images)), verbose=0)
    results = []
    for f, p in zip(files, probs):
        top3 = np.argsort(p)[::-1][:3]
        results.append((f, config.CLASS_NAMES[top3[0]], float(p[top3[0]])))
        print(f"{os.path.basename(f):30s} -> {config.CLASS_NAMES[top3[0]]} "
              f"({p[top3[0]] * 100:.1f}%)   top-3: " +
              ", ".join(f"{config.CLASS_NAMES[i]} {p[i] * 100:.1f}%" for i in top3))

    labels = true if all(t is not None for t in true) else None
    out_path = os.path.join(config.OUTPUT_DIR, "unseen_predictions.png")
    utils.plot_prediction_grid(images, probs, out_path, true_labels=labels,
                               title="Predictions on new, unseen images",
                               cols=min(8, len(images)))
    print(f"[predict] Saved {out_path}")
    return results


def predict_folder(folder, model=None, quiet=False):
    return predict_files(_collect([folder]), model=model, quiet=quiet)


if __name__ == "__main__":
    config.ensure_dirs()
    config.use_trained_class_names()
    targets = sys.argv[1:] or [config.UNSEEN_DIR]
    predict_files(_collect(targets))
