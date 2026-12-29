"""Validate Nutrition5k image/label pairs and write a clean training manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/Nutrition5k"))
    args = parser.parse_args()
    data_dir = args.data_dir
    source = data_dir / "manifest.csv"
    if not source.is_file():
        source = data_dir / "subset_manifest.csv"
    output = data_dir / "cleaned_manifest.csv"
    stats_path = data_dir / "cleaning_report.json"
    rejected: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    kept: list[dict[str, str]] = []

    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        try:
            calories = float(row["calories_kcal"])
            mass = float(row["mass_g"])
            if not math.isfinite(calories) or calories <= 0:
                rejected["invalid_calories"] += 1
                continue
            if not math.isfinite(mass) or mass <= 0:
                rejected["invalid_mass"] += 1
                continue

            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = Path.cwd() / image_path
            if not image_path.is_file():
                rejected["missing_image"] += 1
                continue
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                image.convert("RGB")
            if width < 128 or height < 128:
                rejected["image_too_small"] += 1
                continue
            digest = hashlib.sha1(image_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                rejected["duplicate_image"] += 1
                continue
            seen_hashes.add(digest)
            row["image_path"] = image_path.as_posix()
            row["calories_kcal"] = f"{calories:.6f}"
            row["mass_g"] = f"{mass:.6f}"
            row["width"] = str(width)
            row["height"] = str(height)
            kept.append(row)
        except (KeyError, ValueError, OSError, UnidentifiedImageError):
            rejected["invalid_record_or_image"] += 1

    fields = ["split", "dish_id", "image_path", "calories_kcal", "mass_g", "ingredients", "width", "height"]
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)

    split_counts = Counter(row["split"] for row in kept)
    report = {
        "source_rows": len(rows),
        "clean_rows": len(kept),
        "split_counts": dict(split_counts),
        "rejected": dict(rejected),
        "output": output.as_posix(),
    }
    stats_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
