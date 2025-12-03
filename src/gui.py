import os
import argparse
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import joblib
from src.utils import extract_rgb_hist


class App:
    def __init__(self, root, models_dir):
        self.root = root
        self.root.title("Cats vs Dogs — Unsupervised (Spectral)")
        self.models_dir = models_dir
        self._load_models()
        self._build_ui()

    def _load_models(self):
        scaler_p = os.path.join(self.models_dir, "scaler.pkl")
        pca_p = os.path.join(self.models_dir, "pca_model.pkl")
        clf_p = os.path.join(self.models_dir, "classifier.pkl")
        mapping_p = os.path.join(self.models_dir, "label_mapping.json")
        if not (os.path.exists(scaler_p) and os.path.exists(pca_p) and os.path.exists(clf_p)):
            raise FileNotFoundError("Models not found in models_dir. Run train.py first.")
        self.scaler = joblib.load(scaler_p)
        self.pca = joblib.load(pca_p)
        self.clf = joblib.load(clf_p)
        # optional mapping from cluster -> human-readable label (e.g., 'cat'/'dog')
        self.label_mapping = None
        if os.path.exists(mapping_p):
            try:
                import json
                with open(mapping_p, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                # mapping stored under 'mapping'
                self.label_mapping = {int(k): v for k, v in data.get('mapping', {}).items()}
            except Exception:
                self.label_mapping = None

    def _build_ui(self):
        frm = tk.Frame(self.root)
        frm.pack(padx=10, pady=10)

        btn = tk.Button(frm, text="Upload Image", command=self.upload)
        btn.grid(row=0, column=0, sticky="ew")

        self.canvas = tk.Label(frm)
        self.canvas.grid(row=1, column=0, pady=8)

        self.result_var = tk.StringVar(value="No prediction yet")
        lbl = tk.Label(frm, textvariable=self.result_var, font=(None, 12))
        lbl.grid(row=2, column=0)

    def upload(self):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if not p:
            return
        try:
            img = Image.open(p).convert("RGB")
            img.thumbnail((300, 300))
            self.tkimg = ImageTk.PhotoImage(img)
            self.canvas.configure(image=self.tkimg)

            # predict
            feat = extract_rgb_hist(p)
            feat = feat.reshape(1, -1)
            Xs = self.scaler.transform(feat)
            Xp = self.pca.transform(Xs)
            pred = self.clf.predict(Xp)[0]
            # Map cluster id to human label if mapping available
            if self.label_mapping is not None:
                human = self.label_mapping.get(int(pred), None)
                if human is not None:
                    lbl = f"{human.title()} (cluster {int(pred)})"
                else:
                    lbl = f"Cluster {int(pred)}"
            else:
                # fallback
                lbl = f"Cluster {int(pred)}"
            self.result_var.set(lbl)
        except Exception as e:
            messagebox.showerror("Error", str(e))


def main(models_dir):
    root = tk.Tk()
    app = App(root, models_dir)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_dir", type=str, default="saved_models", help="Path to saved models")
    args = parser.parse_args()
    main(args.models_dir)
