
from pathlib import Path
from collections import Counter
import json
from PIL import Image

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "processed" / "CrowdHuman"

splits = {
    "train": "annotation_train.odgt",
    "val": "annotation_val.odgt",
}

print("CROWDHUMAN CLIPPING AUDIT")
print("=" * 50)

for split, annotation_filename in splits.items():

    image_dir = DATASET_DIR / "images" / split
    annotation_path = DATASET_DIR / "annotations" / annotation_filename

    image_lookup = {
        path.stem: path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    counts = Counter()

    with open(annotation_path, "r", encoding="utf-8") as file:

        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            image_path = image_lookup.get(record["ID"])

            if image_path is None:
                counts["missing_images"] += 1
                continue

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            for box in record.get("gtboxes", []):

                if box.get("tag") != "person":
                    continue

                extra = box.get("extra") or {}

                if extra.get("ignore", 0) == 1:
                    continue

                counts["person_boxes"] += 1

                x, y, width, height = map(float, box["fbox"])

                # Original bounding-box corners.
                x1 = x
                y1 = y
                x2 = x + width
                y2 = y + height

                # Clip the box to image boundaries.
                clipped_x1 = max(0.0, x1)
                clipped_y1 = max(0.0, y1)
                clipped_x2 = min(float(image_width), x2)
                clipped_y2 = min(float(image_height), y2)

                # Check whether the box intersects the image.
                if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
                    counts["no_image_intersection"] += 1
                    continue

                clipped_width = clipped_x2 - clipped_x1
                clipped_height = clipped_y2 - clipped_y1

                if (
                    clipped_x1 != x1
                    or clipped_y1 != y1
                    or clipped_x2 != x2
                    or clipped_y2 != y2
                ):
                    counts["clipped_boxes"] += 1
                else:
                    counts["unchanged_boxes"] += 1

                if clipped_width > 0 and clipped_height > 0:
                    counts["valid_after_clipping"] += 1

    print(f"\n{split.upper()} SET")
    print("-" * 40)
    print(f"Person boxes considered: {counts['person_boxes']}")
    print(f"Unchanged boxes: {counts['unchanged_boxes']}")
    print(f"Boxes requiring clipping: {counts['clipped_boxes']}")
    print(f"Boxes with no image intersection: {counts['no_image_intersection']}")
    print(f"Valid boxes after clipping: {counts['valid_after_clipping']}")
    print(f"Missing images: {counts['missing_images']}")

print("\nCLIPPING AUDIT COMPLETED")
