"""Join all downloaded Nutrition5k RGB images to their dish nutrition labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/Nutrition5k")
    args = parser.parse_args()
    data_dir = args.data_dir
    metadata: dict[str, list[str]] = {}
    for path in sorted((data_dir / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.reader(file):
                if row:
                    metadata[row[0]] = row

    output = data_dir / "manifest.csv"
    count = 0
    missing_labels = 0
    missing_images = 0
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "dish_id", "image_path", "calories_kcal", "mass_g", "ingredients"))
        for split in ("train", "test"):
            ids_path = data_dir / "dish_ids/splits" / f"available_{split}_ids.txt"
            ids = [line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for dish_id in ids:
                row = metadata.get(dish_id)
                image_path = data_dir / "imagery/realsense_overhead" / dish_id / "rgb.png"
                if row is None:
                    missing_labels += 1
                    continue
                if not image_path.is_file():
                    missing_images += 1
                    continue
                try:
                    ingredient_count = max(0, (len(row) - 6) // 7)
                    ingredients = [
                        f"{row[offset + 1]}:{float(row[offset + 2]):.2f}g"
                        for offset in range(6, min(len(row), 6 + ingredient_count * 7), 7)
                    ]
                    calories = float(row[1])
                    mass = float(row[2])
                except (IndexError, TypeError, ValueError):
                    missing_labels += 1
                    continue
                writer.writerow((split, dish_id, image_path.as_posix(), calories, mass, "; ".join(ingredients)))
                count += 1

    print(f"Wrote {count} image/label pairs to {output}")
    print(f"Missing labels: {missing_labels}; missing images: {missing_images}")


if __name__ == "__main__":
    main()
