
from pathlib import Path
import json
from PIL import Image

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "processed" / "CrowdHuman"

splits = {
    "train": "annotation_train.odgt",
    "val": "annotation_val.odgt",
}

for split, annotation_filename in splits.items():

    image_dir = DATASET_DIR / "images" / split
    annotation_path = DATASET_DIR / "annotations" / annotation_filename

    image_lookup = {
        path.stem: path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    print(f"\n{split.upper()} SET")
    print("=" * 60)

    found = 0

    with open(annotation_path, "r", encoding="utf-8") as file:

        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            image_id = record["ID"]
            image_path = image_lookup.get(image_id)

            if image_path is None:
                continue

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            for box in record.get("gtboxes", []):

                if box.get("tag") != "person":
                    continue

                extra = box.get("extra") or {}

                if extra.get("ignore", 0) == 1:
                    continue

                x, y, width, height = map(float, box["fbox"])

                if (
                    x < 0
                    or y < 0
                    or x + width > image_width
                    or y + height > image_height
                ):

                    print(f"Image ID: {image_id}")
                    print(f"Image dimensions: {image_width} x {image_height}")
                    print(f"fbox: {[x, y, width, height]}")

                    print(
                        "Right edge:", x + width,
                        "| Bottom edge:", y + height
                    )

                    print("-" * 40)

                    found += 1

                    if found >= 10:
                        break

            if found >= 10:
                break

    print(f"Examples displayed: {found}")
