"""
evaluate.py
-----------
Model evaluation on the held-out TEST set (images the model never saw
during training). Runs automatically at the end of train.py, and can also be
run on its own any time after training:

    python evaluate.py

Creates in outputs/:
    classification_report.txt   precision / recall / F1 for every letter
    confusion_matrix.png        which letters get confused with which
    per_class_accuracy.png      accuracy of each letter
    prediction_results.png      random test images with predicted letter + confidence
    misclassified_examples.png  examples the model got wrong
and adds the results to outputs/metrics.json.
"""

import low_memory  # noqa: F401  (must be first: limits memory use)
import os

import numpy as np

import config
import utils

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def load_trained_model():
    from tensorflow import keras
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(f"No trained model at {config.MODEL_PATH}. Run: python train.py")
    return keras.models.load_model(config.MODEL_PATH)


def run_evaluation(model=None):
    from sklearn.metrics import classification_report, confusion_matrix

    out = lambda name: os.path.join(config.OUTPUT_DIR, name)
    if model is None:
        model = load_trained_model()
        config.use_trained_class_names()
    if not os.path.exists(config.TEST_DATA_PATH):
        raise FileNotFoundError("Test split not found. Run: python train.py")

    data = np.load(config.TEST_DATA_PATH)
    X_test, y_test = data["X_test"], data["y_test"]
    print(f"[eval] Evaluating on {len(X_test)} test images ...")

    probs = np.concatenate([model.predict(X_test[i:i + 512].astype("float32"), verbose=0)
                            for i in range(0, len(X_test), 512)])
    y_pred = probs.argmax(axis=1)
    acc = float((y_pred == y_test).mean())
    print(f"[eval] Test accuracy: {acc * 100:.2f}%")

    # --- Classification report (precision / recall / F1 per class) ---
    report = classification_report(y_test, y_pred, labels=range(config.NUM_CLASSES),
                                   target_names=config.CLASS_NAMES, digits=4, zero_division=0)
    with open(out("classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)

    # --- Confusion matrix & per-class accuracy ---
    cm = confusion_matrix(y_test, y_pred, labels=range(config.NUM_CLASSES))
    utils.plot_confusion_matrix(cm, out("confusion_matrix.png"))
    per_class = {config.CLASS_NAMES[i]: float(cm[i, i] / max(cm[i].sum(), 1))
                 for i in range(config.NUM_CLASSES)}
    utils.plot_per_class_accuracy(per_class, out("per_class_accuracy.png"))

    # Most common mistakes (true -> predicted)
    off = cm.copy(); np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0][:5]
    confusions = [[config.CLASS_NAMES[t], config.CLASS_NAMES[p], int(off[t, p])]
                  for t, p in top if off[t, p] > 0]

    # --- Prediction results on random test images ---
    rng = np.random.default_rng(7)
    idx = rng.choice(len(X_test), size=min(32, len(X_test)), replace=False)
    utils.plot_prediction_grid(X_test[idx], probs[idx], out("prediction_results.png"),
                               true_labels=y_test[idx],
                               title="Prediction results on unseen test images (green = correct)")

    wrong = np.where(y_pred != y_test)[0]
    if len(wrong):
        w = rng.choice(wrong, size=min(16, len(wrong)), replace=False)
        utils.plot_prediction_grid(X_test[w], probs[w], out("misclassified_examples.png"),
                                   true_labels=y_test[w], title="Misclassified examples")

    # --- Save results into metrics.json ---
    metrics = utils.load_json(out("metrics.json"), default={})
    metrics.update({
        "test_accuracy": acc,
        "per_class_accuracy": per_class,
        "top_confusions": confusions,
        "macro_f1": float(classification_report(
            y_test, y_pred, labels=range(config.NUM_CLASSES), output_dict=True,
            zero_division=0)["macro avg"]["f1-score"]),
    })
    utils.save_json(metrics, out("metrics.json"))

    # --- Also predict any images the user put in unseen_images/ ---
    try:
        import predict
        predict.predict_folder(config.UNSEEN_DIR, model=model, quiet=True)
    except Exception as e:
        print(f"[eval] Skipped unseen_images predictions: {e}")

    print("[eval] Saved confusion_matrix.png, per_class_accuracy.png, "
          "prediction_results.png, classification_report.txt")
    return metrics


if __name__ == "__main__":
    config.ensure_dirs()
    run_evaluation()
