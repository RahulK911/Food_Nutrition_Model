"""Predict dish calories, mass, and common ingredients from one food image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


ROOT = Path(__file__).resolve().parents[1]


def load_model(model_path: Path = ROOT / "models/food_nutrition_model.pt") -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(f"trained model not found: {model_path}; run scripts/train_model.py first")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    backbone = mobilenet_v3_small(weights=None)
    backbone.load_state_dict(checkpoint["backbone_state"])
    backbone.eval()
    return {
        "checkpoint": checkpoint,
        "backbone": backbone,
        "transform": MobileNet_V3_Small_Weights.DEFAULT.transforms(),
    }


def predict_image(image: Image.Image, runtime: dict, portion_g: float | None = None) -> dict:
    if portion_g is not None and portion_g <= 0:
        raise ValueError("serving weight must be greater than zero")
    checkpoint = runtime["checkpoint"]
    tensor = runtime["transform"](image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        features = runtime["backbone"].avgpool(runtime["backbone"].features(tensor)).flatten(1).numpy()[0].astype(np.float64)

    estimates = {}
    for target, model in checkpoint["regressors"].items():
        x_mean = model["x_mean"].numpy()
        x_scale = model["x_scale"].numpy()
        coef = model["coef"].numpy()
        estimate = ((features - x_mean) / x_scale) @ coef
        estimate = float(estimate * model["y_scale"].item() + model["y_mean"].item())
        estimates[target] = max(0.0, estimate)

    calories = estimates["calories_kcal"]
    estimated_mass = estimates["mass_g"]
    result = {
        "estimated_calories_kcal": round(calories, 1),
        "estimated_mass_g": round(estimated_mass, 1),
        "portion_source": "visual_estimate",
    }
    if portion_g is not None:
        kcal_per_g = calories / max(estimated_mass, 1.0)
        result.update({
            "portion_source": "user_provided",
            "portion_g": round(portion_g, 1),
            "calories_for_portion_kcal": round(kcal_per_g * portion_g, 1),
        })

    classifier = checkpoint.get("ingredient_classifier")
    if classifier and checkpoint.get("ingredient_classes"):
        x = (features - classifier["x_mean"].numpy()) / classifier["x_scale"].numpy()
        logits = classifier["weight"].numpy() @ x + classifier["bias"].numpy()
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        threshold = float(checkpoint["classification_threshold"])
        scores = [
            {"name": name, "confidence": round(float(probability), 4)}
            for name, probability in zip(checkpoint["ingredient_classes"], probabilities)
        ]
        scores.sort(key=lambda item: item["confidence"], reverse=True)
        result["ingredient_scores"] = scores
        result["predicted_ingredients"] = [item for item in scores if item["confidence"] >= threshold]
        result["ingredient_threshold"] = threshold
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="food image file")
    parser.add_argument("--portion-g", type=float, help="optional user-provided serving weight in grams")
    parser.add_argument("--model", type=Path, default=ROOT / "models/food_nutrition_model.pt")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"image not found: {args.image}")
    if args.portion_g is not None and args.portion_g <= 0:
        parser.error("--portion-g must be greater than zero")
    try:
        runtime = load_model(args.model)
        with Image.open(args.image) as image:
            result = predict_image(image, runtime, args.portion_g)
    except (FileNotFoundError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
