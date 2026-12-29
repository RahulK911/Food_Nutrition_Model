"""Download available Nutrition5k overhead RGB images in the official RGB splits."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUCKET = "nutrition5k_dataset"
OBJECT_PREFIX = "nutrition5k_dataset/imagery/realsense_overhead/"
BASE_URL = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead"


def curl_json(url: str) -> dict:
    raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "40", url])
    return json.loads(raw)


def list_rgb_objects() -> dict[str, int]:
    token = None
    images: dict[str, int] = {}
    while True:
        params = {"prefix": OBJECT_PREFIX, "maxResults": 1000}
        if token:
            params["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?{urllib.parse.urlencode(params)}"
        page = curl_json(url)
        for item in page.get("items", []):
            name = item["name"]
            if name.endswith("/rgb.png"):
                dish_id = name.rsplit("/", 2)[-2]
                images[dish_id] = int(item.get("size", 0))
        token = page.get("nextPageToken")
        if not token:
            return images


def metadata_ids(data_dir: Path) -> set[str]:
    ids = set()
    for path in sorted((data_dir / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.reader(file):
                if len(row) >= 6:
                    try:
                        if float(row[1]) > 0 and float(row[2]) > 0:
                            ids.add(row[0])
                    except ValueError:
                        continue
    return ids


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/Nutrition5k")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    split_dir = args.data_dir / "dish_ids/splits"
    available = list_rgb_objects()
    labeled = metadata_ids(args.data_dir)
    selected: dict[str, list[str]] = {}

    for split in ("train", "test"):
        official = read_ids(split_dir / f"rgb_{split}_ids.txt")
        selected[split] = [dish_id for dish_id in official if dish_id in available and dish_id in labeled]
        out = split_dir / f"available_{split}_ids.txt"
        out.write_text("\n".join(selected[split]) + "\n", encoding="utf-8")

    ids = [dish_id for split in ("train", "test") for dish_id in selected[split]]
    expected_bytes = sum(available[dish_id] for dish_id in ids)
    print(f"Selected {len(selected['train'])} train + {len(selected['test'])} test images; "
          f"{expected_bytes / 1024**3:.2f} GiB total (existing files are skipped).")

    def fetch(dish_id: str) -> tuple[str, str | None]:
        target = args.data_dir / "imagery/realsense_overhead" / dish_id / "rgb.png"
        if target.is_file() and target.stat().st_size > 0:
            return dish_id, None
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/{dish_id}/rgb.png"
        result = subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "120", url, "-o", str(target)],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            target.unlink(missing_ok=True)
            return dish_id, result.stderr.strip()
        return dish_id, None

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, dish_id) for dish_id in ids]
        for index, future in enumerate(as_completed(futures), 1):
            dish_id, error = future.result()
            if error:
                failures.append((dish_id, error))
            if index % 250 == 0 or index == len(futures):
                print(f"Finished {index}/{len(futures)} image downloads; failures so far: {len(failures)}")
    if failures:
        print("Failed image IDs:")
        for dish_id, error in failures:
            print(dish_id, error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
