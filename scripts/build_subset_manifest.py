"""Join the selected Nutrition5k image IDs to dish nutrition labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_metadata(metadata_dir: Path) -> dict[str, list[str]]:
    records: dict[str, list[str]] = {}
    for path in sorted(metadata_dir.glob("dish_metadata_cafe*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.reader(file):
                if row:
                    records[row[0]] = row
    return records


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/Nutrition5k"))
    args = parser.parse_args()

    data_dir = args.data_dir
    metadata = read_metadata(data_dir / "metadata")
    out_path = data_dir / "subset_manifest.csv"
    missing_labels: list[str] = []
    missing_images: list[str] = []
    count = 0

    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "dish_id", "image_path", "calories_kcal", "mass_g", "ingredients"))
        for split in ("train", "test"):
            ids_path = data_dir / "dish_ids/splits" / f"subset_{split}_ids.txt"
            for dish_id in read_ids(ids_path):
                image_path = data_dir / "imagery/realsense_overhead" / dish_id / "rgb.png"
                row = metadata.get(dish_id)
                if not row:
                    missing_labels.append(dish_id)
                    continue
                if not image_path.is_file():
                    missing_images.append(dish_id)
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
                    missing_labels.append(dish_id)
                    continue
                writer.writerow((split, dish_id, image_path.as_posix(), calories, mass, "; ".join(ingredients)))
                count += 1

    print(f"Wrote {count} labeled images to {out_path}")
    if missing_labels:
        print(f"Missing or invalid labels: {len(missing_labels)}")
    if missing_images:
        print(f"Missing images: {len(missing_images)}")


if __name__ == "__main__":
    main()
