"""
train.py
--------
Trains the CNN for handwritten A-Z alphabet recognition.
Implements Steps 1-11 of the expected workflow:

  Step 1-2  Load the dataset into Python               (data_loader.load_dataset)
  Step 3    Preprocess: resize, reshape, normalise      (data_loader + Rescaling layer)
  Step 4    Visualise sample images                     -> outputs/dataset_samples.png
  Step 5    Create train / validation / test datasets   (70% / 15% / 15%)
  Step 6    Build the CNN architecture
  Step 7    Compile the model
  Step 8    Train the model
  Step 9    Evaluate on the test data
  Step 10   Plot accuracy & loss graphs                 -> outputs/accuracy_graph.png, loss_graph.png
  Step 11   Save the trained model                      -> models/handwritten_az_cnn.keras

Usage:
    python train.py                       # default settings from config.py
    python train.py --epochs 10           # fewer epochs (faster)
    python train.py --max-per-class 0     # use ALL images (slower, more accurate)
"""

import low_memory  # noqa: F401  (must be first: limits memory use)
import argparse
import os
import time

import numpy as np

import config
import data_loader
import utils

# Reduce TensorFlow's console noise (must be set before importing tensorflow)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf                                   # noqa: E402
from tensorflow import keras                              # noqa: E402
from tensorflow.keras import layers                       # noqa: E402


# ==========================================================================
# Step 6: CNN architecture
# ==========================================================================
def build_model(input_shape=(config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS),
                num_classes=config.NUM_CLASSES):
    """
    Three convolutional blocks followed by a dense classifier.

    Data augmentation layers are only active during training (they are
    skipped automatically at prediction time). They make the model more
    robust to the slightly rotated / shifted letters people draw in the GUI.
    """
    model = keras.Sequential(name="Handwritten_AZ_CNN")
    model.add(keras.Input(shape=input_shape, name="input_image"))

    # --- Data augmentation (training only) ---
    model.add(layers.RandomRotation(0.08, fill_mode="constant", name="aug_rotation"))
    model.add(layers.RandomZoom(0.10, fill_mode="constant", name="aug_zoom"))
    model.add(layers.RandomTranslation(0.08, 0.08, fill_mode="constant", name="aug_shift"))

    # --- Normalisation: pixel values 0-255 -> 0-1 ---
    model.add(layers.Rescaling(1.0 / 255, name="rescaling"))

    # --- Block 1: learns edges and simple strokes ---
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_1"))
    model.add(layers.BatchNormalization(name="bn1"))
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_2"))
    model.add(layers.MaxPooling2D((2, 2), name="pool1"))           # 28x28 -> 14x14
    model.add(layers.Dropout(0.25, name="drop1"))

    # --- Block 2: learns curves and stroke combinations ---
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_1"))
    model.add(layers.BatchNormalization(name="bn2"))
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_2"))
    model.add(layers.MaxPooling2D((2, 2), name="pool2"))           # 14x14 -> 7x7
    model.add(layers.Dropout(0.25, name="drop2"))

    # --- Block 3: learns letter parts (loops, crossings, junctions) ---
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3"))
    model.add(layers.BatchNormalization(name="bn3"))
    model.add(layers.MaxPooling2D((2, 2), name="pool3"))           # 7x7 -> 3x3
    model.add(layers.Dropout(0.30, name="drop3"))

    # --- Classifier ---
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(256, activation="relu", name="dense"))
    model.add(layers.Dropout(0.5, name="drop_dense"))
    model.add(layers.Dense(num_classes, activation="softmax", name="softmax_output"))
    return model


def describe_layers(model):
    """List of (name, type, output shape, params) used in the report."""
    rows = []
    for layer in model.layers:
        try:
            shape = str(tuple(layer.output.shape)).replace("None", "N")
        except Exception:
            shape = "-"
        rows.append([layer.name, layer.__class__.__name__, shape, int(layer.count_params())])
    return rows


class EpochTimer(keras.callbacks.Callback):
    """Records how long every epoch takes (shown in the report)."""
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self._t)


def main():
    parser = argparse.ArgumentParser(description="Train the handwritten A-Z CNN")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--max-per-class", type=int, default=config.MAX_SAMPLES_PER_CLASS,
                        help="cap images per letter (0 = use all)")
    parser.add_argument("--dataset", default=config.DATASET_DIR, help="dataset folder")
    args = parser.parse_args()

    config.ensure_dirs()
    tf.random.set_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    out = lambda name: os.path.join(config.OUTPUT_DIR, name)

    print("=" * 70)
    print(f" HANDWRITTEN CHARACTER RECOGNITION - TRAINING ({config.NUM_CLASSES} classes)")
    print(f" Classes: {config.CLASSES_TEXT}")
    print(f" TensorFlow {tf.__version__} | GPU available: {bool(tf.config.list_physical_devices('GPU'))}")
    print("=" * 70)

    # ---------------- Steps 1-3: load + preprocess ----------------
    X, y, source = data_loader.load_dataset(args.dataset, args.max_per_class)
    print(f"[info] Image array shape: {X.shape}, labels: {y.shape}")

    # ---------------- Step 4: visualise ----------------
    utils.plot_dataset_samples(X, y, out("dataset_samples.png"))
    utils.plot_class_distribution(y, out("class_distribution.png"))
    print("[info] Saved dataset_samples.png and class_distribution.png")

    # ---------------- Step 5: split ----------------
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_loader.split_dataset(X, y)
    print(f"[info] Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
    np.savez_compressed(config.TEST_DATA_PATH, X_test=X_test, y_test=y_test)
    total_images = len(X)
    del X, y                      # free memory: the split copies are all we need now
    import gc; gc.collect()

    # Images stay as small uint8 arrays; each batch is converted to float32
    # only when it is used. This keeps memory use low on 4 GB laptops.
    def make_ds(images, labels, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((images, labels))
        if shuffle:
            ds = ds.shuffle(min(len(images), 10000), seed=config.RANDOM_SEED)
        return (ds.batch(args.batch_size)
                  .map(lambda a, b: (tf.cast(a, tf.float32), b))
                  .prefetch(1))

    # Class weights compensate for letters that have fewer images
    counts = np.bincount(y_train, minlength=config.NUM_CLASSES)
    class_weight = {i: len(y_train) / (config.NUM_CLASSES * max(c, 1))
                    for i, c in enumerate(counts)}

    # ---------------- Step 6: build ----------------
    model = build_model()
    summary_lines = []
    model.summary(print_fn=lambda line, *a, **k: summary_lines.append(line))
    with open(out("model_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    print("\n".join(summary_lines))

    # ---------------- Step 7: compile ----------------
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # ---------------- Step 8: train ----------------
    timer = EpochTimer()
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=config.EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2,
                                          min_lr=1e-5, verbose=1),
        keras.callbacks.ModelCheckpoint(config.BEST_MODEL_PATH, monitor="val_accuracy",
                                        save_best_only=True, verbose=0),
        keras.callbacks.CSVLogger(out("training_log.csv")),
        timer,
    ]
    t0 = time.time()
    train_ds = make_ds(X_train, y_train, shuffle=True)
    val_ds = make_ds(X_val, y_val)
    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                     class_weight=class_weight, callbacks=callbacks, verbose=2)
    train_time = time.time() - t0
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    utils.save_json(history, out("history.json"))

    # ---------------- Step 9: evaluate ----------------
    test_loss, test_acc = model.evaluate(make_ds(X_test, y_test), verbose=0)
    print(f"\n[result] TEST ACCURACY: {test_acc * 100:.2f}%   TEST LOSS: {test_loss:.4f}")

    # ---------------- Step 10: plots ----------------
    utils.plot_history(history, out("accuracy_graph.png"), out("loss_graph.png"))
    utils.plot_training_table(history, out("training_process.png"))

    # ---------------- Step 11: save model ----------------
    model.save(config.MODEL_PATH)
    utils.save_json(config.CLASS_NAMES, config.CLASS_NAMES_PATH)
    print(f"[info] Model saved to {config.MODEL_PATH}")

    best_epoch = int(np.argmax(history["val_accuracy"])) + 1
    metrics = {
        "dataset_source": source,
        "total_images": int(total_images),
        "train_images": int(len(X_train)),
        "val_images": int(len(X_val)),
        "test_images": int(len(X_test)),
        "max_per_class": int(args.max_per_class),
        "epochs_requested": int(args.epochs),
        "epochs_run": len(history["accuracy"]),
        "best_epoch": best_epoch,
        "batch_size": int(args.batch_size),
        "learning_rate": config.LEARNING_RATE,
        "final_train_accuracy": history["accuracy"][-1],
        "best_val_accuracy": max(history["val_accuracy"]),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "training_time_sec": round(train_time, 1),
        "avg_epoch_time_sec": round(float(np.mean(timer.times)), 1) if timer.times else None,
        "total_params": int(model.count_params()),
        "tensorflow_version": tf.__version__,
        "layers": describe_layers(model),
    }
    utils.save_json(metrics, out("metrics.json"))

    # Detailed evaluation (confusion matrix, per-class accuracy, predictions)
    import evaluate
    evaluate.run_evaluation(model=model)

    print("\nDone! Next steps:")
    print("  python app.py              -> draw letters and see predictions")
    print("  python generate_report.py  -> build Project_Report.pdf")


if __name__ == "__main__":
    main()
