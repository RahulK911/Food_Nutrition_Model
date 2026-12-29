"""Open a small desktop interface for testing the food nutrition model."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
PREDICT_SCRIPT = ROOT / "scripts/predict.py"


class FoodModelApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Food photo nutrition estimator")
        self.root.geometry("760x620")
        self.root.minsize(640, 520)
        self.image_path: Path | None = None
        self.preview_image = None

        outer = ttk.Frame(root, padding=20)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Test a food photo", font=("TkDefaultFont", 18, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Predictions are approximate. A photo cannot reveal exact weight or hidden ingredients.",
            wraplength=680,
        ).pack(anchor="w", pady=(4, 16))

        controls = ttk.Frame(outer)
        controls.pack(fill="x")
        ttk.Button(controls, text="Choose photo…", command=self.choose_image).pack(side="left")
        self.file_label = ttk.Label(controls, text="No photo selected", width=54)
        self.file_label.pack(side="left", padx=10)

        portion_row = ttk.Frame(outer)
        portion_row.pack(fill="x", pady=(14, 10))
        ttk.Label(portion_row, text="Serving weight (optional):").pack(side="left")
        self.portion = ttk.Entry(portion_row, width=12)
        self.portion.pack(side="left", padx=8)
        ttk.Label(portion_row, text="grams").pack(side="left")
        self.run_button = ttk.Button(portion_row, text="Estimate", command=self.estimate)
        self.run_button.pack(side="left", padx=18)

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True, pady=(8, 0))
        self.preview = ttk.Label(body, text="Photo preview", anchor="center", width=34)
        self.preview.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.output = tk.Text(body, wrap="word", height=18, width=42, state="disabled", font=("TkFixedFont", 11))
        self.output.pack(side="left", fill="both", expand=True)
        self._show_result("Choose a photo to get started.")

    def choose_image(self) -> None:
        name = filedialog.askopenfilename(
            title="Choose a food photo",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"), ("All files", "*")],
        )
        if not name:
            return
        self.image_path = Path(name)
        self.file_label.configure(text=self.image_path.name)
        try:
            with Image.open(self.image_path) as image:
                image.thumbnail((320, 380))
                self.preview_image = ImageTk.PhotoImage(image.copy())
            self.preview.configure(image=self.preview_image, text="")
            self._show_result("Photo ready. Add a serving weight if you know it, then select Estimate.")
        except OSError as error:
            messagebox.showerror("Could not open photo", str(error))

    def estimate(self) -> None:
        if self.image_path is None:
            messagebox.showinfo("Choose a photo", "Select a food photo first.")
            return
        value = self.portion.get().strip()
        command = [sys.executable, str(PREDICT_SCRIPT), str(self.image_path)]
        if value:
            try:
                grams = float(value)
                if grams <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid serving weight", "Enter a positive number of grams, or leave it blank.")
                return
            command.extend(["--portion-g", str(grams)])

        self.run_button.configure(state="disabled", text="Estimating…")
        self._show_result("Running model…")

        def worker() -> None:
            try:
                completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
                prediction = json.loads(completed.stdout)
                result = self.format_result(prediction)
                self.root.after(0, lambda: self._finish(result))
            except (subprocess.CalledProcessError, json.JSONDecodeError, OSError) as error:
                details = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) else str(error)
                message = f"Could not estimate this photo.\n\n{details}"
                self.root.after(0, lambda message=message: self._finish(message))

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def format_result(result: dict) -> str:
        lines = [
            "ESTIMATE",
            f"Calories: {result['estimated_calories_kcal']:.0f} kcal",
            f"Visual serving: {result['estimated_mass_g']:.0f} g",
            f"Serving basis: {result['portion_source'].replace('_', ' ')}",
        ]
        if "portion_g" in result:
            lines.extend([f"Entered serving: {result['portion_g']:.0f} g", f"Calories for serving: {result['calories_for_portion_kcal']:.0f} kcal"])
        ingredients = result.get("predicted_ingredients", [])
        lines.extend(["", "LIKELY INGREDIENTS"])
        if ingredients:
            lines.extend(f"• {item['name']} ({item['confidence']:.0%})" for item in ingredients)
        else:
            lines.append("No ingredients passed the model threshold.")
        lines.extend(["", "Use this as a rough estimate; check the food and portion yourself."])
        return "\n".join(lines)

    def _finish(self, value: str) -> None:
        self.run_button.configure(state="normal", text="Estimate")
        self._show_result(value)

    def _show_result(self, value: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", value)
        self.output.configure(state="disabled")


def main() -> None:
    root = tk.Tk()
    FoodModelApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
