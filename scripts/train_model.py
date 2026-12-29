"""Train a small-sample Nutrition5k model using frozen MobileNet features."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


ROOT = Path(__file__).resolve().parents[1]


class FoodImages(Dataset):
    def __init__(self, rows: list[dict[str, str]], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


def extract_features(backbone: nn.Module, rows: list[dict[str, str]], transform, device: torch.device) -> np.ndarray:
    loader = DataLoader(FoodImages(rows, transform), batch_size=16, shuffle=False, num_workers=0)
    batches = []
    backbone.eval()
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)
            features = backbone.avgpool(backbone.features(images)).flatten(1)
            batches.append(features.cpu().numpy())
    return np.concatenate(batches, axis=0).astype(np.float64)


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    x_mean = x.mean(axis=0)
    x_scale = x.std(axis=0)
    x_scale[x_scale < 1e-8] = 1.0
    xs = (x - x_mean) / x_scale
    y_mean = float(y.mean())
    y_scale = float(y.std()) or 1.0
    ys = (y - y_mean) / y_scale
    gram = xs.T @ xs + alpha * np.eye(xs.shape[1], dtype=np.float64)
    coef = np.linalg.solve(gram, xs.T @ ys)
    return {"x_mean": x_mean, "x_scale": x_scale, "y_mean": np.array(y_mean), "y_scale": np.array(y_scale), "coef": coef}


def predict_ridge(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    xs = (x - model["x_mean"]) / model["x_scale"]
    return (xs @ model["coef"]) * float(model["y_scale"]) + float(model["y_mean"])


def choose_alpha(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, dict[str, float]]:
    candidates = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
    order = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(order, min(5, len(y)))
    scores: dict[str, float] = {}
    for alpha in candidates:
        errors = []
        for fold in folds:
            train = np.setdiff1d(order, fold, assume_unique=True)
            model = fit_ridge(x[train], y[train], alpha)
            errors.extend(np.abs(predict_ridge(model, x[fold]) - y[fold]).tolist())
        scores[str(alpha)] = float(np.mean(errors))
    return float(min(candidates, key=lambda alpha: scores[str(alpha)])), scores


def parse_ingredients(value: str) -> set[str]:
    names = set()
    for item in value.split(";"):
        name = item.rsplit(":", 1)[0].strip().lower()
        name = re.sub(r"\s+", " ", name)
        if name:
            names.add(name)
    return names


def classification_metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    true_bool = true.astype(bool)
    pred_bool = pred.astype(bool)
    tp = int(np.logical_and(true_bool, pred_bool).sum())
    fp = int(np.logical_and(~true_bool, pred_bool).sum())
    fn = int(np.logical_and(true_bool, ~pred_bool).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"micro_precision": precision, "micro_recall": recall, "micro_f1": f1}


def fit_logistic(x: np.ndarray, y: np.ndarray, device: torch.device, epochs: int = 180) -> nn.Linear:
    x_tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device)
    linear = nn.Linear(x.shape[1], y.shape[1]).to(device)
    positive = y_tensor.sum(dim=0).clamp(min=1.0)
    negative = len(y) - positive
    criterion = nn.BCEWithLogitsLoss(pos_weight=(negative / positive).clamp(max=8.0))
    optimizer = torch.optim.AdamW(linear.parameters(), lr=0.02, weight_decay=0.2)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(linear(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    return linear


def to_tensor(value: np.ndarray | float) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/Nutrition5k/cleaned_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--pretrained-weights",
        type=Path,
        default=ROOT / "models/mobilenet_v3_small-047dcff4.pth",
        help="local official ImageNet MobileNetV3-small state dict",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="cpu",
                        help="use CPU by default for stable training; select MPS explicitly if desired")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not args.manifest.is_file():
        parser.error(f"clean manifest not found: {args.manifest}; run scripts/prepare_dataset.py first")

    with args.manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if len(train_rows) < 10 or not test_rows:
        parser.error("need at least 10 clean training rows and one clean test row")

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is not available")
    device = torch.device("mps" if args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available()) else "cpu")
    weights = MobileNet_V3_Small_Weights.DEFAULT
    transform = weights.transforms()
    if not args.pretrained_weights.is_file():
        parser.error(
            f"pretrained weights not found: {args.pretrained_weights}; download the official file from "
            "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
        )
    backbone = mobilenet_v3_small(weights=None)
    backbone.load_state_dict(torch.load(args.pretrained_weights, map_location="cpu", weights_only=True))
    backbone = backbone.to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    print(f"Extracting ImageNet-pretrained MobileNetV3-small features on {device}...")
    features = extract_features(backbone, rows, transform, device)
    train_indices = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    test_indices = np.array([i for i, row in enumerate(rows) if row["split"] == "test"])
    x_train = features[train_indices]
    x_test = features[test_indices]
    y_calories = np.array([float(row["calories_kcal"]) for row in rows], dtype=np.float64)
    y_mass = np.array([float(row["mass_g"]) for row in rows], dtype=np.float64)

    selected_alphas = {}
    cv_scores = {}
    regressors = {}
    predictions = {}
    targets = {"calories_kcal": y_calories, "mass_g": y_mass}
    for name, target in targets.items():
        alpha, scores = choose_alpha(x_train, target[train_indices], args.seed)
        model = fit_ridge(x_train, target[train_indices], alpha)
        selected_alphas[name] = alpha
        cv_scores[name] = scores
        regressors[name] = model
        predictions[name] = predict_ridge(model, x_test)

    class_counts = Counter(ingredient for row in train_rows for ingredient in parse_ingredients(row["ingredients"]))
    ingredient_classes = [
        name for name, count in sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= 8
    ][:20]
    classifier_report = {"classes": ingredient_classes, "train_class_counts": {name: class_counts[name] for name in ingredient_classes}}
    classifier_artifact = None
    if ingredient_classes:
        class_index = {name: index for index, name in enumerate(ingredient_classes)}
        y_multi = np.zeros((len(rows), len(ingredient_classes)), dtype=np.float32)
        for index, row in enumerate(rows):
            for ingredient in parse_ingredients(row["ingredients"]):
                if ingredient in class_index:
                    y_multi[index, class_index[ingredient]] = 1.0
        x_mean = x_train.mean(axis=0)
        x_scale = x_train.std(axis=0)
        x_scale[x_scale < 1e-8] = 1.0
        x_all = ((features - x_mean) / x_scale).astype(np.float32)
        y_train = y_multi[train_indices]
        order = np.random.default_rng(args.seed).permutation(len(train_indices))
        folds = np.array_split(order, min(5, len(train_indices)))
        oof_probabilities = np.zeros_like(y_train)
        all_train = np.arange(len(train_indices))
        for fold in folds:
            fold_train = np.setdiff1d(all_train, fold, assume_unique=True)
            fold_mean = x_train[fold_train].mean(axis=0)
            fold_scale = x_train[fold_train].std(axis=0)
            fold_scale[fold_scale < 1e-8] = 1.0
            xs_fold_train = ((x_train[fold_train] - fold_mean) / fold_scale).astype(np.float32)
            xs_fold_valid = ((x_train[fold] - fold_mean) / fold_scale).astype(np.float32)
            cv_linear = fit_logistic(xs_fold_train, y_train[fold_train], device, epochs=120)
            with torch.inference_mode():
                logits = cv_linear(torch.as_tensor(xs_fold_valid, dtype=torch.float32, device=device))
                oof_probabilities[fold] = torch.sigmoid(logits).cpu().numpy()
        threshold_scores = {
            float(threshold): classification_metrics(y_train, oof_probabilities >= threshold)["micro_f1"]
            for threshold in np.arange(0.15, 0.86, 0.05)
        }
        classification_threshold = max(threshold_scores, key=threshold_scores.get)
        xs = ((x_train - x_mean) / x_scale).astype(np.float32)
        linear = fit_logistic(xs, y_train, device)
        with torch.inference_mode():
            test_logits = linear(torch.as_tensor(x_all[test_indices], dtype=torch.float32, device=device))
            test_probabilities = torch.sigmoid(test_logits).cpu().numpy()
        classifier_report["threshold_selected_by_train_oof_f1"] = classification_threshold
        classifier_report["train_oof_threshold_scores"] = {str(key): value for key, value in threshold_scores.items()}
        classifier_report.update(classification_metrics(y_multi[test_indices], test_probabilities >= classification_threshold))
        classifier_artifact = {
            "x_mean": to_tensor(x_mean),
            "x_scale": to_tensor(x_scale),
            "weight": linear.weight.detach().cpu(),
            "bias": linear.bias.detach().cpu(),
        }
    else:
        test_probabilities = np.zeros((len(test_indices), 0), dtype=np.float32)
        classifier_report["note"] = "No ingredients met the minimum four training examples."

    metrics = {}
    baseline = float(np.median(y_calories[train_indices]))
    baseline_mae = float(np.mean(np.abs(y_calories[test_indices] - baseline)))
    for name, target in targets.items():
        actual = target[test_indices]
        predicted = predictions[name]
        metrics[name] = {
            "mae": float(np.mean(np.abs(actual - predicted))),
            "rmse": float(np.sqrt(np.mean(np.square(actual - predicted)))),
            "median_absolute_error": float(np.median(np.abs(actual - predicted))),
        }
    metrics["calories_kcal"]["train_median_baseline_mae"] = baseline_mae
    metrics["calories_kcal"]["improvement_vs_train_median"] = float(1.0 - metrics["calories_kcal"]["mae"] / baseline_mae) if baseline_mae else 0.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "architecture": "mobilenet_v3_small",
        "backbone_state": {name: tensor.detach().cpu() for name, tensor in backbone.state_dict().items()},
        "regressors": {
            target: {key: to_tensor(value) for key, value in model.items()}
            for target, model in regressors.items()
        },
        "ingredient_classes": ingredient_classes,
        "ingredient_classifier": classifier_artifact,
        "classification_threshold": classification_threshold if ingredient_classes else 0.5,
        "input_size": 224,
    }
    model_path = args.output_dir / "food_nutrition_model.pt"
    torch.save(checkpoint, model_path)
    report = {
        "training_rows": len(train_indices),
        "test_rows": len(test_indices),
        "feature_extractor": "ImageNet-pretrained MobileNetV3-small, frozen",
        "regression": "ridge regression on frozen image features; alpha selected by 5-fold CV within training split",
        "classification": "regularized multi-label logistic regression for frequent ingredients",
        "selected_alpha": selected_alphas,
        "cv_mae": cv_scores,
        "test_metrics": metrics,
        "ingredient_classifier": classifier_report,
        "model_path": model_path.relative_to(ROOT).as_posix() if model_path.is_relative_to(ROOT) else model_path.as_posix(),
        "limitation": "The local dataset has only 25 official test images, so held-out metrics are noisy. This remains a research baseline rather than a reliable real-world nutrition estimator.",
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
