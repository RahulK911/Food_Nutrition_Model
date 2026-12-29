"""Summarize Nutrition5k dish metadata after the user downloads the dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def inspect(path: Path) -> None:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))

    print(f"File: {path}")
    print(f"Dish rows: {len(rows)}")
    if not rows:
        return

    print("Format: headerless Nutrition5k dish metadata")
    for field, index in (("total_calories", 1), ("total_mass_g", 2)):
        values = []
        for row in rows:
            try:
                values.append(float(row[index]))
            except (IndexError, TypeError, ValueError):
                continue
        if values:
            mean = sum(values) / len(values)
            print(f"{field}: {len(values)} numeric values; mean={mean:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metadata",
        nargs="?",
        type=Path,
        default=Path("data/Nutrition5k/metadata/dish_metadata_cafe1.csv"),
        help="path to a Nutrition5k dish_metadata_cafe*.csv file",
    )
    args = parser.parse_args()
    if not args.metadata.is_file():
        parser.error(f"metadata file not found: {args.metadata}")
    inspect(args.metadata)


if __name__ == "__main__":
    main()
