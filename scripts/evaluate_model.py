"""Evaluate the saved model on the untouched official test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from predict import ROOT, load_model, predict_image


def parse_ingredients(value: str) -> set[str]:
    return {part.rsplit(":", 1)[0].strip().lower() for part in value.split(";") if part.strip()}


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    total_variance = float(np.sum(np.square(actual - actual.mean())))
    return {
        "mae": mae,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "mape_percent": float(np.mean(np.abs(errors) / np.maximum(np.abs(actual), 1e-8)) * 100.0),
        "r2": float(1.0 - np.sum(np.square(errors)) / total_variance) if total_variance > 0 else 0.0,
    }


def multilabel_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    tp = int(np.logical_and(truth, predicted).sum())
    fp = int(np.logical_and(~truth, predicted).sum())
    fn = int(np.logical_and(truth, ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "exact_match_accuracy": float(np.all(truth == predicted, axis=1).mean()),
        "hamming_accuracy": float((truth == predicted).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/Nutrition5k/cleaned_manifest.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models/food_nutrition_model.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "models/evaluation_report.json")
    args = parser.parse_args()
    with args.manifest.open(newline="", encoding="utf-8") as file:
        all_rows = list(csv.DictReader(file))
    rows = [row for row in all_rows if row["split"] == "test"]
    if not rows:
        parser.error("test split is empty")

    runtime = load_model(args.model)
    actual_calories, predicted_calories = [], []
    actual_mass, predicted_mass = [], []
    true_ingredients, predicted_ingredients = [], []
    class_names = runtime["checkpoint"].get("ingredient_classes", [])
    threshold = float(runtime["checkpoint"].get("classification_threshold", 0.5))
    for row in rows:
        with Image.open(row["image_path"]) as image:
            result = predict_image(image, runtime)
        actual_calories.append(float(row["calories_kcal"]))
        predicted_calories.append(result["estimated_calories_kcal"])
        actual_mass.append(float(row["mass_g"]))
        predicted_mass.append(result["estimated_mass_g"])
        actual_names = parse_ingredients(row["ingredients"])
        true_ingredients.append([name in actual_names for name in class_names])
        predicted_names = {item["name"] for item in result.get("ingredient_scores", []) if item["confidence"] >= threshold}
        predicted_ingredients.append([name in predicted_names for name in class_names])

    y_cal = np.asarray(actual_calories)
    p_cal = np.asarray(predicted_calories)
    y_mass = np.asarray(actual_mass)
    p_mass = np.asarray(predicted_mass)
    metrics = {
        "evaluation_split": "official test",
        "test_examples": len(rows),
        "calories_kcal": regression_metrics(y_cal, p_cal),
        "mass_g": regression_metrics(y_mass, p_mass),
        "calorie_median_baseline_mae": float(np.mean(np.abs(y_cal - np.median([
            float(row["calories_kcal"]) for row in all_rows if row["split"] == "train"
        ])))),
        "ingredients": multilabel_metrics(np.asarray(true_ingredients, dtype=bool), np.asarray(predicted_ingredients, dtype=bool)),
        "ingredient_threshold": threshold,
        "ingredient_classes": len(class_names),
        "caveat": "Only 25 official test images are locally available; these held-out metrics are highly uncertain and not representative of all cuisines or phone photos.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
