"""
app.py
------
Steps 12-14: Tkinter drawing application.

  Step 12  Draw an alphabet letter on the canvas with the mouse.
  Step 13  The drawing is captured, preprocessed (same steps as the training
           data) and passed to the trained CNN.
  Step 14  The predicted letter, its confidence score and the top-3
           alternatives are shown in the window.

Run (after training):
    python app.py

Controls:
    Left mouse  : draw          Enter : predict
    Clear (Esc) : erase canvas  "Auto predict" predicts every time you lift the mouse
    Save drawing    -> unseen_images/  (reuse later with predict.py)
    Save screenshot -> outputs/screenshots/  (for your report)
"""

import low_memory  # noqa: F401  (must be first: limits memory use)
import os
import sys
import time
import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageTk

import config
import data_loader

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Make screenshots line up correctly on Windows laptops with display scaling
if sys.platform.startswith("win"):
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

CANVAS_SIZE = 320       # drawing area in pixels
BRUSH = 22              # pen thickness (thick strokes look like the training data)
BG = "#f4f6fa"
ACCENT = "#3b6ea8"


class AlphabetApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.last_xy = None
        root.title("Handwritten Character Recogniser (CNN)")
        root.configure(bg=BG)
        root.resizable(False, False)

        # Off-screen PIL image that mirrors the canvas. We draw on both, then
        # feed the PIL image to the model (no screen capture needed).
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.draw = ImageDraw.Draw(self.image)

        prompt = ("Draw a capital letter (A-Z)" if config.NUM_CLASSES == 26
                  else "Draw a digit or letter (0-9, A-Z, a-z)")
        tk.Label(root, text=prompt, font=("Segoe UI", 15, "bold"),
                 bg=BG, fg="#222").grid(row=0, column=0, columnspan=2, pady=(12, 4))

        # ---------------- Left: drawing canvas ----------------
        left = tk.Frame(root, bg=BG)
        left.grid(row=1, column=0, padx=14, pady=6)
        self.canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white",
                                cursor="pencil", highlightthickness=2,
                                highlightbackground=ACCENT)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        btns = tk.Frame(left, bg=BG)
        btns.pack(pady=8)
        style = dict(font=("Segoe UI", 10, "bold"), width=11, relief="flat", cursor="hand2")
        tk.Button(btns, text="Predict", bg=ACCENT, fg="white", command=self.predict,
                  **style).grid(row=0, column=0, padx=3)
        tk.Button(btns, text="Clear", bg="#d9534f", fg="white", command=self.clear,
                  **style).grid(row=0, column=1, padx=3)
        tk.Button(btns, text="Save drawing", bg="#5a6268", fg="white",
                  command=self.save_drawing, **style).grid(row=1, column=0, padx=3, pady=4)
        tk.Button(btns, text="Save screenshot", bg="#5a6268", fg="white",
                  command=self.save_screenshot, **style).grid(row=1, column=1, padx=3, pady=4)
        self.auto = tk.BooleanVar(value=True)
        tk.Checkbutton(left, text="Auto predict when I lift the mouse", variable=self.auto,
                       bg=BG, font=("Segoe UI", 9)).pack()

        # ---------------- Right: results ----------------
        right = tk.Frame(root, bg="white", highlightthickness=1, highlightbackground="#ccd")
        right.grid(row=1, column=1, padx=(0, 14), pady=6, sticky="n")
        tk.Label(right, text="Prediction", font=("Segoe UI", 11), bg="white",
                 fg="#555").pack(pady=(10, 0))
        self.pred_label = tk.Label(right, text="?", font=("Segoe UI", 72, "bold"),
                                   bg="white", fg=ACCENT, width=3)
        self.pred_label.pack()
        self.conf_label = tk.Label(right, text="Confidence: -", font=("Segoe UI", 12, "bold"),
                                   bg="white")
        self.conf_label.pack()

        tk.Label(right, text="Top 3 guesses", font=("Segoe UI", 10), bg="white",
                 fg="#555").pack(pady=(10, 2))
        self.bars = tk.Canvas(right, width=220, height=80, bg="white", highlightthickness=0)
        self.bars.pack(padx=10)

        tk.Label(right, text="What the CNN sees (28x28)", font=("Segoe UI", 9), bg="white",
                 fg="#555").pack(pady=(8, 2))
        self.blank = ImageTk.PhotoImage(Image.new("L", (112, 112), 0))
        self.preview = tk.Label(right, image=self.blank, bg="black", bd=0)
        self.preview.pack(pady=(0, 12))

        self.status = tk.Label(root, text="Model loaded. Start drawing!", bg=BG, fg="#555",
                               font=("Segoe UI", 9))
        self.status.grid(row=2, column=0, columnspan=2, pady=(0, 8))

        root.bind("<Return>", lambda e: self.predict())
        root.bind("<Escape>", lambda e: self.clear())

    # ---------------- Drawing ----------------
    def start_stroke(self, event):
        self.last_xy = (event.x, event.y)
        self._dot(event.x, event.y)

    def _dot(self, x, y):
        r = BRUSH // 2
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black", outline="black")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=0)

    def paint(self, event):
        x, y = event.x, event.y
        if self.last_xy:
            x0, y0 = self.last_xy
            self.canvas.create_line(x0, y0, x, y, width=BRUSH, fill="black",
                                    capstyle=tk.ROUND, smooth=True)
            self.draw.line([x0, y0, x, y], fill=0, width=BRUSH)
            self._dot(x, y)
        self.last_xy = (x, y)

    def end_stroke(self, _event):
        self.last_xy = None
        if self.auto.get():
            self.predict()

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=255)
        self.pred_label.config(text="?")
        self.conf_label.config(text="Confidence: -", fg="black")
        self.bars.delete("all")
        self.preview.config(image=self.blank)
        self.status.config(text="Canvas cleared.")

    # ---------------- Prediction (Steps 13 & 14) ----------------
    def predict(self):
        processed = data_loader.preprocess_image(self.image)       # Step 13: preprocess
        if processed.max() == 0:
            self.status.config(text="Canvas is empty - draw a letter first.")
            return
        probs = self.model.predict(data_loader.to_model_input(processed), verbose=0)[0]
        top3 = np.argsort(probs)[::-1][:3]
        letter, conf = config.CLASS_NAMES[top3[0]], probs[top3[0]] * 100

        # Step 14: display letter + confidence
        self.pred_label.config(text=letter)
        color = "#2e8b57" if conf >= 80 else ("#e0a800" if conf >= 50 else "#d9534f")
        self.conf_label.config(text=f"Confidence: {conf:.1f}%", fg=color)

        self.bars.delete("all")
        for i, idx in enumerate(top3):
            p = float(probs[idx]); y = 6 + i * 25
            self.bars.create_text(10, y + 8, text=config.CLASS_NAMES[idx],
                                  font=("Segoe UI", 11, "bold"))
            self.bars.create_rectangle(26, y, 26 + 150, y + 16, fill="#e9ecef", outline="")
            self.bars.create_rectangle(26, y, 26 + 150 * p, y + 16,
                                       fill=ACCENT if i == 0 else "#9bb7d8", outline="")
            self.bars.create_text(184, y + 8, text=f"{p * 100:.1f}%", anchor="w",
                                  font=("Segoe UI", 9))

        big = Image.fromarray(processed).resize((112, 112), Image.NEAREST)
        self.preview_img = ImageTk.PhotoImage(big)     # keep a reference
        self.preview.config(image=self.preview_img)
        self.status.config(text=f"Predicted '{letter}' with {conf:.1f}% confidence.")

    # ---------------- Saving ----------------
    def save_drawing(self):
        os.makedirs(config.UNSEEN_DIR, exist_ok=True)
        name = f"drawing_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path = os.path.join(config.UNSEEN_DIR, name)
        self.image.save(path)
        self.status.config(text=f"Saved drawing to unseen_images/{name}")

    def save_screenshot(self):
        try:
            from PIL import ImageGrab
            self.root.update()
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            w, h = self.root.winfo_width(), self.root.winfo_height()
            os.makedirs(config.SCREENSHOT_DIR, exist_ok=True)
            name = f"gui_prediction_{time.strftime('%Y%m%d_%H%M%S')}.png"
            ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(os.path.join(config.SCREENSHOT_DIR, name))
            self.status.config(text=f"Screenshot saved to outputs/screenshots/{name}")
        except Exception as e:
            messagebox.showwarning("Screenshot", f"Could not capture the window:\n{e}\n"
                                   "Use Windows + Shift + S instead.")


def main():
    if not os.path.exists(config.MODEL_PATH):
        tk.Tk().withdraw()
        messagebox.showerror("Model not found",
                             f"Trained model not found:\n{config.MODEL_PATH}\n\n"
                             "Run  python train.py  first.")
        return
    print("Loading model ...")
    from tensorflow import keras
    model = keras.models.load_model(config.MODEL_PATH)
    config.use_trained_class_names()          # classes the model was trained on
    root = tk.Tk()
    AlphabetApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
