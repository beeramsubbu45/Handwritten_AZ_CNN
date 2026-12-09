"""
data_loader.py
--------------
Step 2 & 3 of the workflow: load the dataset into Python and preprocess it.

The loader auto-detects which version of the A-Z dataset you placed inside
the `dataset/` folder, so you can use any of these:

  1. "A_Z Handwritten Data.csv"  (pixel CSV: 1 label column + 784 pixel columns)
       https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format
  2. Image folders, one folder per character, searched recursively, e.g.
       0/ ... 9/   A/ ... Z/ (or A_caps/ ... Z_caps/)   a/ ... z/ (or a_small/ ...)
       e.g. https://www.kaggle.com/datasets/sujaymann/handwritten-english-characters-and-digits
       (which classes are used depends on CLASS_MODE in config.py)
  3. An index CSV with columns "image,label" pointing to image files
       (e.g. english.csv from the "English Handwritten Characters" dataset)

Whatever the source, every image is converted to the SAME format:
    28 x 28, grayscale, WHITE letter on BLACK background, centred.
The Tkinter app and predict.py use the exact same `preprocess_image()` so that
the model sees drawings in the same style it was trained on.
"""

import csv
import glob
import os
import re
import string

import numpy as np
from PIL import Image, ImageOps

import config

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")
LETTER_TO_INDEX = {c: i for i, c in enumerate(config.CLASS_NAMES)}


# ==========================================================================
# Preprocessing (shared by training, prediction and the GUI)
# ==========================================================================
def preprocess_image(img, size=config.IMG_SIZE):
    """
    Convert any letter image into a 28x28 uint8 array (white ink on black).

    Steps:
      1. Convert to grayscale.
      2. Invert if the background is light (paper / white canvas) so the
         letter becomes white on black, like the training data.
      3. Crop to the bounding box of the letter (removes empty margins).
      4. Resize the letter to fit in a 20x20 box, keeping aspect ratio.
      5. Paste it in the centre of a 28x28 black image (MNIST-style padding).
    """
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img).astype(np.uint8))
    img = img.convert("L")                         # 1. grayscale

    arr = np.asarray(img, dtype=np.uint8)
    # 2. If the border of the image is bright, the background is white -> invert
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        img = ImageOps.invert(img)
        arr = np.asarray(img, dtype=np.uint8)

    # Remove faint noise (paper texture, JPEG artefacts) before cropping
    mask = arr > 50
    if not mask.any():                             # blank image
        return np.zeros((size, size), dtype=np.uint8)

    # 3. Crop to the letter's bounding box
    rows, cols = np.where(mask)
    img = img.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))

    # 4. Fit inside a 20x20 box (keeps the 4px margin MNIST-style data has)
    inner = int(size * 20 / 28)
    w, h = img.size
    scale = inner / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # 5. Centre on a black 28x28 canvas
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(img, ((size - new_w) // 2, (size - new_h) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def to_model_input(arr28):
    """Reshape a 28x28 array (or a batch) to (N, 28, 28, 1) float32.
    Pixel values stay in 0-255: normalisation to 0-1 is done INSIDE the
    model by its Rescaling layer, so no script can forget to do it."""
    arr = np.asarray(arr28, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    return arr.reshape(-1, config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS)


# ==========================================================================
# Dataset format detection
# ==========================================================================
def _find_pixel_csv(dataset_dir):
    """Return the first CSV whose rows have 785 columns (label + 28*28)."""
    for path in glob.glob(os.path.join(dataset_dir, "**", "*.csv"), recursive=True):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                first = f.readline()
            if first.count(",") == config.IMG_SIZE * config.IMG_SIZE:
                return path
        except OSError:
            continue
    return None


def _find_index_csv(dataset_dir):
    """Return a CSV that has 'image' and 'label' columns (path + class)."""
    for path in glob.glob(os.path.join(dataset_dir, "**", "*.csv"), recursive=True):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                header = [h.strip().lower() for h in f.readline().split(",")]
            if "image" in header and "label" in header:
                return path
        except OSError:
            continue
    return None


# Folder names we accept for each kind of character:
#   capitals : "A", "A_caps", "A_upper", "A_capital", "upper_A"
#   small    : "a", "a_small", "a_lower", "a_lowercase", "lower_a"
#   digits   : "0" ... "9"
LETTER_FOLDER_PATTERN = re.compile(
    r"^(?:(?:upper|caps?|capital)[_\- ]?)?([A-Z])(?:[_\- ]?(?:caps?|upper|uppercase|capital))?$")
LOWER_FOLDER_PATTERN = re.compile(
    r"^(?:(?:lower|small)[_\- ]?)?([a-z])(?:[_\- ]?(?:small|lower|lowercase))?$")
DIGIT_FOLDER_PATTERN = re.compile(r"^(?:digit[_\- ]?)?([0-9])$")


def folder_to_class(name):
    """Return the character a folder name stands for (e.g. 'A_caps' -> 'A'), or None."""
    for pattern in (LETTER_FOLDER_PATTERN, LOWER_FOLDER_PATTERN, DIGIT_FOLDER_PATTERN):
        m = pattern.match(name)
        if m and m.group(1) in LETTER_TO_INDEX:      # only classes chosen in config.py
            return m.group(1)
    return None


def _find_letter_folders(dataset_dir):
    """Recursively find one folder per character class."""
    found = {c: [] for c in config.CLASS_NAMES}
    for root, dirs, _ in os.walk(dataset_dir):
        for d in dirs:
            c = folder_to_class(d)
            if c:
                found[c].append(os.path.join(root, d))
    return found if any(found.values()) else None


# ==========================================================================
# Loaders
# ==========================================================================
def _cap_per_class(X, y, max_per_class, rng):
    """Randomly keep at most `max_per_class` samples of every class."""
    if not max_per_class:
        return X, y
    keep = []
    for c in range(config.NUM_CLASSES):
        idx = np.where(y == c)[0]
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    return X[keep], y[keep]


def _load_pixel_csv(path, max_per_class, rng):
    import pandas as pd
    print(f"[data] Reading pixel CSV: {path}  (this can take ~1 minute)")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip().split(",")
    # If every value on the first line is a whole number it is data,
    # otherwise (e.g. "label", "0.1") it is a header row to skip.
    header = None if all(t.strip().isdigit() for t in first) else 0
    # Read the file in chunks and keep only a random sample of each letter,
    # so the whole 370,000-row file never has to fit in memory at once.
    keep_X, keep_y = [], []
    counts = np.zeros(config.NUM_CLASSES, dtype=np.int64)   # rows kept so far per letter
    for i, chunk in enumerate(pd.read_csv(path, header=header, dtype=np.uint8, chunksize=20000)):
        data = chunk.to_numpy(dtype=np.uint8)
        if max_per_class:
            # keep at most `max_per_class` rows per letter in total
            data = data[rng.permutation(len(data))]
            order = np.argsort(data[:, 0], kind="stable")
            ranks = np.empty(len(data), dtype=np.int64)
            sorted_labels = data[order, 0]
            starts = np.searchsorted(sorted_labels, sorted_labels)
            ranks[order] = np.arange(len(data)) - starts
            quota = np.maximum(max_per_class - counts, 0)       # how many more each letter may keep
            data = data[ranks < quota[data[:, 0]]]
            counts += np.bincount(data[:, 0], minlength=config.NUM_CLASSES)
        keep_X.append(data[:, 1:].copy()); keep_y.append(data[:, 0].astype(np.int64))
        print(f"[data] Read {(i + 1) * 20000:,} rows ...")
    X = np.concatenate(keep_X).reshape(-1, config.IMG_SIZE, config.IMG_SIZE)
    # The CSV labels 0-25 mean A-Z; convert them to this project's class numbers
    y = np.array([LETTER_TO_INDEX[string.ascii_uppercase[v]] for v in range(26)])[np.concatenate(keep_y)]
    if config.NUM_CLASSES != 26:
        print("[data] NOTE: this CSV only contains capital letters A-Z. For digits and "
              "small letters use the image-folder dataset instead.")
    # This dataset is already 28x28, white-on-black and centred.
    X, y = _cap_per_class(X, y, max_per_class, rng)
    return X, y


def _load_image_list(items, max_per_class, rng):
    """items: list of (image_path, class_index). Loads + preprocesses images."""
    by_class = {}
    for p, c in items:
        by_class.setdefault(c, []).append(p)
    selected = []
    for c, paths in by_class.items():
        if max_per_class and len(paths) > max_per_class:
            paths = list(rng.choice(paths, max_per_class, replace=False))
        selected += [(p, c) for p in paths]
    rng.shuffle(selected)

    X, y = [], []
    total = len(selected)
    for i, (p, c) in enumerate(selected, 1):
        try:
            with Image.open(p) as im:
                X.append(preprocess_image(im))
            y.append(c)
        except Exception as e:  # corrupt / unreadable file
            print(f"[data] Skipping {p}: {e}")
        if i % 2000 == 0 or i == total:
            print(f"[data] Preprocessed {i}/{total} images")
    return np.stack(X), np.array(y, dtype=np.int64)


def _load_letter_folders(folders, max_per_class, rng):
    items = []
    for letter, dirs in folders.items():
        for d in dirs:
            for f in os.listdir(d):
                if f.lower().endswith(IMAGE_EXTENSIONS):
                    items.append((os.path.join(d, f), LETTER_TO_INDEX[letter]))
    print(f"[data] Found {len(items)} images in {sum(1 for d in folders.values() if d)} class folders")
    return _load_image_list(items, max_per_class, rng)


def _load_index_csv(path, max_per_class, rng):
    base = os.path.dirname(path)
    items = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): v.strip() for k, v in row.items() if k}
            label = row.get("label", "")
            if label in LETTER_TO_INDEX:              # only classes chosen in config.py
                items.append((os.path.join(base, row["image"]), LETTER_TO_INDEX[label]))
    print(f"[data] Found {len(items)} images listed in {path}")
    return _load_image_list(items, max_per_class, rng)


def load_dataset(dataset_dir=config.DATASET_DIR,
                 max_per_class=config.MAX_SAMPLES_PER_CLASS,
                 seed=config.RANDOM_SEED):
    """
    Load the dataset from `dataset_dir` and return:
        X       : uint8 array, shape (N, 28, 28, 1)
        y       : int array,   shape (N,)  values 0..25  (0='A', 25='Z')
        source  : short description of the detected dataset format
    """
    rng = np.random.default_rng(seed)

    pixel_csv = _find_pixel_csv(dataset_dir)
    if pixel_csv:
        X, y = _load_pixel_csv(pixel_csv, max_per_class, rng)
        source = f"Pixel CSV ({os.path.basename(pixel_csv)})"
    else:
        folders = _find_letter_folders(dataset_dir)
        index_csv = None if folders else _find_index_csv(dataset_dir)
        if folders:
            X, y = _load_letter_folders(folders, max_per_class, rng)
            source = f"Image folders (one folder per class: {config.CLASSES_TEXT})"
        elif index_csv:
            X, y = _load_index_csv(index_csv, max_per_class, rng)
            source = f"Image files listed in {os.path.basename(index_csv)}"
        else:
            raise FileNotFoundError(
                f"No dataset found in '{dataset_dir}'.\n"
                "Download the A-Z handwritten dataset from Kaggle and extract it "
                "into the 'dataset' folder (see How_to_Run_the_Project.pdf).")

    X = X.reshape(-1, config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS)  # reshaping
    print(f"[data] Loaded {len(X)} images from: {source}")
    return X, y, source


def split_dataset(X, y, val_split=config.VAL_SPLIT, test_split=config.TEST_SPLIT,
                  seed=config.RANDOM_SEED):
    """Step 5: stratified split into training, validation and test sets."""
    from sklearn.model_selection import train_test_split

    def split(a, b, size):
        try:      # stratified = same class proportions in every set
            return train_test_split(a, b, test_size=size, stratify=b, random_state=seed)
        except ValueError:   # a class has too few images to stratify -> plain random split
            return train_test_split(a, b, test_size=size, random_state=seed)

    X_train, X_tmp, y_train, y_tmp = split(X, y, val_split + test_split)
    X_val, X_test, y_val, y_test = split(X_tmp, y_tmp, test_split / (val_split + test_split))
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
