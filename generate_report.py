"""
generate_report.py
------------------
Builds the Project Report PDF automatically from YOUR training results.

It reads outputs/metrics.json, the graphs in outputs/ and any screenshots you
saved in outputs/screenshots/, and writes  Project_Report.pdf  with every
section the assignment asks for:

    Project Title, Objective, Dataset Information, CNN Architecture,
    Training Process, Accuracy Achieved, Results, Screenshots,
    Demonstration, Real-World Applications, Challenges Faced, Conclusion

Usage (after python train.py):
    python generate_report.py
"""

import datetime
import glob
import os

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

import config
import utils

OUT = config.OUTPUT_DIR
PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 4 * cm
ACCENT = colors.HexColor("#3b6ea8")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, textColor=ACCENT,
                    spaceBefore=10, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=11, leading=15.5, spaceAfter=6)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)
CAPTION = ParagraphStyle("Caption", parent=BODY, fontSize=9.5, textColor=colors.grey,
                         alignment=TA_CENTER, spaceAfter=10)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText="•") for t in items]


def figure(path, caption, max_w=CONTENT_W, max_h=11 * cm):
    """Image scaled to fit, with a caption. Returns [] if the file is missing."""
    if not os.path.exists(path):
        return [P(f"<i>[Missing image: {os.path.basename(path)} - run train.py first]</i>", CAPTION)]
    with PILImage.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    return [KeepTogether([Image(path, width=w * scale, height=h * scale), P(caption, CAPTION)])]


def table(rows, col_widths=None, header=True, font=9.5):
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", font),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2cc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font)]
    t.setStyle(TableStyle(style))
    return t


def pct(x):
    return f"{x * 100:.2f}%" if isinstance(x, (int, float)) else "-"


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "Handwritten Character Recognition (CNN)")
    canvas.drawRightString(PAGE_W - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    config.use_trained_class_names()
    if len(config.CLASS_NAMES) == 26:
        config.CLASSES_TEXT = "capital letters A-Z"
    elif len(config.CLASS_NAMES) == 62:
        config.CLASSES_TEXT = "digits 0-9, capital letters A-Z and small letters a-z"
    m = utils.load_json(os.path.join(OUT, "metrics.json"))
    if not m:
        raise SystemExit("outputs/metrics.json not found. Run  python train.py  first.")
    story = []

    # ------------------------------------------------------------ Cover
    story += [Spacer(1, 5 * cm),
              P(config.PROJECT_TITLE, ParagraphStyle("T", parent=styles["Title"], fontSize=24,
                                                     leading=30, textColor=ACCENT)),
              Spacer(1, 0.6 * cm),
              P("Project Report - Deep Learning / CNN", ParagraphStyle(
                  "S", parent=BODY, alignment=TA_CENTER, fontSize=13)),
              Spacer(1, 3 * cm)]
    info = [["Submitted by", config.AUTHOR or "-"]]
    if config.INSTITUTION:
        info.append(["Institution", config.INSTITUTION])
    info += [["Date", datetime.date.today().strftime("%d %B %Y")],
             ["Test accuracy", pct(m.get("test_accuracy"))],
             ["Tools", f"Python, TensorFlow/Keras {m.get('tensorflow_version', '')}, "
                       "NumPy, Matplotlib, scikit-learn, Tkinter"]]
    info = [[P(f"<b>{k}</b>"), P(v)] for k, v in info]
    story += [table(info, [4.5 * cm, 11 * cm], header=False, font=11), PageBreak()]

    # ------------------------------------------------------------ 1. Title
    story += [P("1. Project Title", H1), P(f"<b>{config.PROJECT_TITLE}</b>")]

    # ------------------------------------------------------------ 2. Objective
    story += [P("2. Objective", H1),
              P("The objective of this project is to design, train and evaluate a Convolutional "
                f"Neural Network (CNN) that recognises handwritten {config.CLASSES_TEXT} "
                f"({config.NUM_CLASSES} classes) from grayscale images, and to deploy the trained "
                "model in an interactive Tkinter desktop application where a user draws a character "
                "with the mouse and instantly sees the predicted character with a confidence score.")]
    story += bullets([
        f"Load and preprocess a {config.NUM_CLASSES}-class handwritten character dataset (resizing, normalisation, reshaping).",
        "Build a CNN using Rescaling, Conv2D, MaxPooling2D, Flatten, Dense, Dropout and a Softmax output layer.",
        "Train with separate training / validation sets and measure accuracy on an unseen test set.",
        "Visualise training accuracy and loss, and analyse errors with a confusion matrix.",
        "Save the model and use it for real-time prediction in a drawing GUI.",
    ])

    # ------------------------------------------------------------ 3. Dataset
    story += [P("3. Dataset Information", H1),
              P("<b>Dataset:</b> A-Z Handwritten Alphabets Dataset (Kaggle). Recommended source: "
                "kaggle.com/datasets/sujaymann/handwritten-english-characters-and-digits "
                f"(classes used: {config.CLASSES_TEXT}). <b>Format detected:</b> {m['dataset_source']}."),
              table([["Property", "Value"],
                     ["Number of classes", f"{config.NUM_CLASSES} ({config.CLASSES_TEXT})"],
                     ["Image type", "Grayscale, white character on black background"],
                     ["Input size", f"{config.IMG_SIZE} x {config.IMG_SIZE} x 1"],
                     ["Images used", f"{m['total_images']:,}"
                      + (f" (max {m['max_per_class']:,} per class)" if m.get("max_per_class") else " (all)")],
                     ["Training set (70%)", f"{m['train_images']:,}"],
                     ["Validation set (15%)", f"{m['val_images']:,}"],
                     ["Test set (15%)", f"{m['test_images']:,}"]],
                    [6 * cm, 9 * cm]),
              Spacer(1, 8),
              P("3.1 Preprocessing", H2)]
    story += bullets([
        "<b>Resizing:</b> every image is cropped to the character's bounding box, scaled to fit a "
        "20x20 box (aspect ratio kept) and centred on a 28x28 canvas.",
        "<b>Colour normalisation:</b> images with a light background are inverted so all characters "
        "are white on black, matching the training data.",
        "<b>Normalisation:</b> pixel values 0-255 are scaled to 0-1 by a Rescaling(1/255) layer "
        "inside the model, so the GUI and prediction scripts always apply it.",
        "<b>Reshaping:</b> arrays are reshaped to (N, 28, 28, 1) as required by Conv2D.",
        "<b>Splitting:</b> stratified 70/15/15 split so every class appears in each set in the same proportion.",
    ])
    story += figure(os.path.join(OUT, "dataset_samples.png"), "Figure 1: Dataset samples, one per class")
    story += figure(os.path.join(OUT, "class_distribution.png"), "Figure 2: Number of images per class",
                    max_h=7 * cm)

    # ------------------------------------------------------------ 4. Architecture
    story += [PageBreak(), P("4. CNN Architecture", H1),
              P("The network has three convolutional blocks that learn increasingly complex "
                "features (strokes, then curves, then character parts), followed by a fully "
                "connected classifier. Random rotation, zoom and shift layers augment the data "
                "during training only, which makes the model robust to how different people write. "
                f"Total trainable parameters: <b>{m['total_params']:,}</b>.")]
    rows = [["#", "Layer name", "Type", "Output shape", "Params"]]
    for i, (name, typ, shape, params) in enumerate(m["layers"], 1):
        rows.append([str(i), name, typ, shape, f"{params:,}"])
    story += [table(rows, [0.8 * cm, 3.4 * cm, 4.2 * cm, 4.3 * cm, 2.3 * cm], font=8.5),
              Spacer(1, 6), P("Key design choices", H2)]
    story += bullets([
        "<b>Conv2D (3x3, ReLU, same padding):</b> 32 -> 64 -> 128 filters extract local features.",
        "<b>BatchNormalization:</b> stabilises and speeds up training.",
        "<b>MaxPooling2D (2x2):</b> halves the spatial size (28 -> 14 -> 7 -> 3) and adds shift tolerance.",
        "<b>Dropout (0.25-0.5):</b> randomly disables neurons to reduce overfitting.",
        "<b>Flatten + Dense(256):</b> combines the learned features.",
        f"<b>Dense({config.NUM_CLASSES}, Softmax):</b> outputs a probability for each class; the highest is the prediction "
        "and its value is the confidence score.",
    ])

    # ------------------------------------------------------------ 5. Training
    story += [P("5. Training Process", H1),
              table([["Setting", "Value"],
                     ["Optimizer", f"Adam (learning rate {m['learning_rate']})"],
                     ["Loss function", "Sparse categorical cross-entropy"],
                     ["Metric", "Accuracy"],
                     ["Batch size", str(m["batch_size"])],
                     ["Epochs", f"{m['epochs_run']} run (max {m['epochs_requested']}), "
                                f"best at epoch {m['best_epoch']}"],
                     ["Class weights", "Balanced (compensates for classes with fewer images)"],
                     ["Callbacks", "EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger"],
                     ["Training time", f"{m['training_time_sec'] / 60:.1f} min"
                      + (f" (~{m['avg_epoch_time_sec']} s per epoch)" if m.get("avg_epoch_time_sec") else "")]],
                    [5 * cm, 10 * cm]),
              Spacer(1, 6),
              P("The model is trained on the training set while the validation set is checked after "
                "every epoch. EarlyStopping stops training when validation accuracy stops improving "
                "and restores the best weights; ReduceLROnPlateau halves the learning rate when "
                "validation loss plateaus. The trained model is saved as "
                "<b>models/handwritten_az_cnn.keras</b>.")]
    story += figure(os.path.join(OUT, "training_process.png"),
                    "Figure 3: Training process - loss and accuracy per epoch", max_h=13 * cm)

    # ------------------------------------------------------------ 6. Accuracy
    story += [PageBreak(), P("6. Accuracy Achieved", H1),
              table([["Metric", "Value"],
                     ["Final training accuracy", pct(m.get("final_train_accuracy"))],
                     ["Best validation accuracy", pct(m.get("best_val_accuracy"))],
                     ["Test accuracy (unseen data)", pct(m.get("test_accuracy"))],
                     ["Test loss", f"{m.get('test_loss', 0):.4f}"],
                     ["Macro F1-score", f"{m['macro_f1']:.4f}" if "macro_f1" in m else "-"]],
                    [7 * cm, 8 * cm], font=11),
              Spacer(1, 8),
              P(f"The model correctly classifies <b>{pct(m.get('test_accuracy'))}</b> of the "
                f"{m['test_images']:,} test images, which were never used during training.")]

    # ------------------------------------------------------------ 7. Results
    story += [P("7. Results", H1)]
    story += figure(os.path.join(OUT, "accuracy_graph.png"), "Figure 4: Training vs validation accuracy",
                    max_h=8 * cm)
    story += figure(os.path.join(OUT, "loss_graph.png"), "Figure 5: Training vs validation loss",
                    max_h=8 * cm)
    story += [P("Both curves rise (accuracy) and fall (loss) together and stay close, showing that the "
                "model learns general character shapes rather than memorising the training images.")]
    story += figure(os.path.join(OUT, "confusion_matrix.png"), "Figure 6: Confusion matrix on the test set",
                    max_h=14 * cm)
    if m.get("top_confusions"):
        story += [P("Most frequent mistakes", H2),
                  table([["True class", "Predicted as", "Count"]] +
                        [[t, p, str(c)] for t, p, c in m["top_confusions"]],
                        [4 * cm, 4 * cm, 3 * cm]),
                  Spacer(1, 6)]
    story += figure(os.path.join(OUT, "per_class_accuracy.png"), "Figure 7: Accuracy per class",
                    max_h=7 * cm)
    story += figure(os.path.join(OUT, "prediction_results.png"),
                    "Figure 8: Prediction results on test images (green = correct, red = wrong)",
                    max_h=12 * cm)
    story += figure(os.path.join(OUT, "misclassified_examples.png"),
                    "Figure 9: Examples the model got wrong", max_h=8 * cm) \
        if os.path.exists(os.path.join(OUT, "misclassified_examples.png")) else []
    if os.path.exists(os.path.join(OUT, "unseen_predictions.png")):
        story += figure(os.path.join(OUT, "unseen_predictions.png"),
                        "Figure 10: Predictions on new, unseen images (unseen_images folder)",
                        max_h=8 * cm)

    # ------------------------------------------------------------ 8. Screenshots
    shots = sorted(glob.glob(os.path.join(config.SCREENSHOT_DIR, "*.png")) +
                   glob.glob(os.path.join(config.SCREENSHOT_DIR, "*.jpg")))
    story += [PageBreak(), P("8. Screenshots", H1),
              P("Dataset samples, the training process, the accuracy and loss graphs and the "
                "prediction results are shown in Figures 1-10 above. Screenshots of the terminal "
                "and the Tkinter application are below.")]
    for i, s in enumerate(shots, 1):
        story += figure(s, f"Screenshot {i}: {os.path.splitext(os.path.basename(s))[0].replace('_', ' ')}",
                        max_h=10 * cm)
    if not shots:
        story += [P("<i>No screenshots found in outputs/screenshots/. Use the 'Save screenshot' "
                    "button in app.py, or save terminal screenshots there, then run this script again.</i>")]

    # ------------------------------------------------------------ 9. Demonstration
    story += [P("9. Demonstration", H1)]
    story += bullets([
        "<b>Model training:</b> <font face='Courier'>python train.py</font> loads the data, "
        "trains the CNN and saves the model and all graphs.",
        "<b>Model evaluation:</b> <font face='Courier'>python evaluate.py</font> measures test "
        "accuracy and creates the confusion matrix and prediction results.",
        "<b>Prediction on unseen images:</b> <font face='Courier'>python predict.py</font> "
        "classifies any character images placed in the unseen_images folder.",
        "<b>Live demo:</b> <font face='Courier'>python app.py</font> opens the drawing window; "
        "the user draws a character and the predicted character and confidence appear instantly.",
    ])

    # ------------------------------------------------------------ 10. Applications
    story += [P("10. Real-World Applications", H1)]
    story += bullets(["Postal mail sorting (reading handwritten addresses)",
                      "Handwritten form digitisation (banks, hospitals, government forms)",
                      "Educational apps that check children's handwriting",
                      "Document recognition and OCR systems"])

    # ------------------------------------------------------------ 11. Challenges
    story += [P("11. Challenges Faced", H1)]
    story += bullets([
        "<b>Class imbalance:</b> some classes have more samples than others "
        "(e.g. I, F). Solved by capping samples per class and using balanced class weights.",
        ("<b>Capital vs small letters that look the same:</b> c/C, o/O/0, s/S, v/V, w/W, x/X, z/Z, "
         "k/K, p/P and l/I/1 have almost the same shape; after resizing, only the writing style tells "
         "them apart, so these pairs cause most of the errors. "
         if config.NUM_CLASSES > 26 else "") +
        "<b>Similar-looking letters:</b> pairs such as O/D/Q, U/V, I/J and C/G are easily confused; "
        "deeper convolutional blocks and augmentation reduced these errors.",
        "<b>Overfitting:</b> controlled with Dropout, BatchNormalization, data augmentation and EarlyStopping.",
        "<b>GUI drawings differ from dataset images:</b> mouse drawings have different stroke width, "
        "size and position. Solved by applying the same crop-resize-centre preprocessing to drawings "
        "as to the training data and using a thick brush.",
        "<b>Training time on a CPU:</b> the full dataset is large; a per-class cap and a compact "
        "network keep training to minutes on a laptop.",
    ])

    # ------------------------------------------------------------ 12. Conclusion
    story += [KeepTogether([P("12. Conclusion", H1),
              P(f"A CNN was successfully built and trained to recognise handwritten {config.CLASSES_TEXT}, "
                f"reaching <b>{pct(m.get('test_accuracy'))}</b> accuracy on unseen test data. "
                "The project covers the full deep-learning workflow: data loading and preprocessing, "
                "visualisation, CNN design, training with validation, evaluation, and deployment in "
                "a Tkinter application that predicts drawn characters in real time with a confidence "
                + ("score. Future improvements include adding lowercase letters and digits, recognising "
                 if config.NUM_CLASSES == 26 else "score. Future improvements include recognising ")
                + "whole words by segmenting characters, and deploying the model as a web or mobile app.")])]

    doc = SimpleDocTemplate(config.REPORT_PATH, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title=config.PROJECT_TITLE, author=config.AUTHOR)
    doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=on_page)
    print(f"Report saved to {config.REPORT_PATH}")


if __name__ == "__main__":
    build()
