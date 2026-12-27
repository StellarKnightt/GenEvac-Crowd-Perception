
from pathlib import Path
from collections import Counter
import json
import math
from PIL import Image

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "processed" / "CrowdHuman"

splits = {
    "train": "annotation_train.odgt",
    "val": "annotation_val.odgt",
}

print("CROWDHUMAN BOUNDING BOX VALIDATION")
print("=" * 50)

for split, annotation_filename in splits.items():

    image_dir = DATASET_DIR / "images" / split
    annotation_path = DATASET_DIR / "annotations" / annotation_filename

    print(f"\nProcessing {split.upper()} set...")

    # Build an image lookup using image IDs.
    image_lookup = {
        path.stem: path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    counts = Counter()

    with open(annotation_path, "r", encoding="utf-8") as file:

        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            image_id = record["ID"]

            image_path = image_lookup.get(image_id)

            if image_path is None:
                counts["missing_images"] += 1
                continue

            try:
                with Image.open(image_path) as image:
                    image_width, image_height = image.size
            except Exception:
                counts["unreadable_images"] += 1
                continue

            counts["images_checked"] += 1

            for box in record.get("gtboxes", []):

                if box.get("tag") != "person":
                    counts["non_person_boxes"] += 1
                    continue

                extra = box.get("extra") or {}

                if extra.get("ignore", 0) == 1:
                    counts["ignored_person_boxes"] += 1
                    continue

                fbox = box.get("fbox")

                if not isinstance(fbox, list) or len(fbox) != 4:
                    counts["malformed_boxes"] += 1
                    continue

                try:
                    x, y, width, height = map(float, fbox)
                except (TypeError, ValueError):
                    counts["malformed_boxes"] += 1
                    continue

                if not all(math.isfinite(v) for v in [x, y, width, height]):
                    counts["malformed_boxes"] += 1
                    continue

                if width <= 0 or height <= 0:
                    counts["invalid_dimensions"] += 1
                    continue

                if (
                    x < 0
                    or y < 0
                    or x + width > image_width
                    or y + height > image_height
                ):
                    counts["out_of_bounds_boxes"] += 1
                    continue

                counts["valid_person_boxes"] += 1

    print("-" * 40)
    print(f"Images checked: {counts['images_checked']}")
    print(f"Missing images: {counts['missing_images']}")
    print(f"Unreadable images: {counts['unreadable_images']}")
    print(f"Non-person boxes: {counts['non_person_boxes']}")
    print(f"Ignored person boxes: {counts['ignored_person_boxes']}")
    print(f"Malformed boxes: {counts['malformed_boxes']}")
    print(f"Invalid dimensions: {counts['invalid_dimensions']}")
    print(f"Out-of-bounds boxes: {counts['out_of_bounds_boxes']}")
    print(f"Valid person boxes: {counts['valid_person_boxes']}")

print("\nBOUNDING BOX VALIDATION COMPLETED")
