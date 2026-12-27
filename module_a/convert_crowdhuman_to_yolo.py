
from pathlib import Path
import json
import math
from PIL import Image

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "processed" / "CrowdHuman"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

splits = {
    "train": "annotation_train.odgt",
    "val": "annotation_val.odgt",
}

print("CROWDHUMAN TO YOLO CONVERSION")
print("=" * 50)

for split, annotation_filename in splits.items():

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    annotation_path = (
        DATASET_DIR / "annotations" / annotation_filename
    )

    # Create a lookup for all images, including nested folders.
    image_lookup = {
        path.stem: path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    }

    counts = {
        "images_processed": 0,
        "person_annotations": 0,
        "ignored_annotations": 0,
        "mask_annotations": 0,
        "labels_written": 0,
        "invalid_boxes": 0,
    }

    print(f"\nConverting {split.upper()} set...")

    with open(annotation_path, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)
            image_id = record["ID"]

            image_path = image_lookup.get(image_id)

            if image_path is None:
                raise FileNotFoundError(
                    f"Image not found: {image_id}"
                )

            # Preserve the nested Images directory structure.
            relative_path = image_path.relative_to(image_dir)

            label_path = (
                label_dir / relative_path.with_suffix(".txt")
            )

            label_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            yolo_labels = []

            for box in record.get("gtboxes", []):

                if box.get("tag") != "person":
                    counts["mask_annotations"] += 1
                    continue

                extra = box.get("extra") or {}

                if extra.get("ignore", 0) == 1:
                    counts["ignored_annotations"] += 1
                    continue

                counts["person_annotations"] += 1

                fbox = box.get("fbox")

                if not isinstance(fbox, list) or len(fbox) != 4:
                    counts["invalid_boxes"] += 1
                    continue

                try:
                    x, y, width, height = map(float, fbox)
                except (TypeError, ValueError):
                    counts["invalid_boxes"] += 1
                    continue

                if not all(
                    math.isfinite(v)
                    for v in [x, y, width, height]
                ):
                    counts["invalid_boxes"] += 1
                    continue

                if width <= 0 or height <= 0:
                    counts["invalid_boxes"] += 1
                    continue

                # Convert to corner coordinates and clip.
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(image_width), x + width)
                y2 = min(float(image_height), y + height)

                clipped_width = x2 - x1
                clipped_height = y2 - y1

                if clipped_width <= 0 or clipped_height <= 0:
                    counts["invalid_boxes"] += 1
                    continue

                # Convert to normalized YOLO coordinates.
                x_center = (x1 + x2) / 2.0 / image_width
                y_center = (y1 + y2) / 2.0 / image_height

                normalized_width = clipped_width / image_width
                normalized_height = clipped_height / image_height

                yolo_labels.append(
                    f"0 {x_center:.6f} {y_center:.6f} "
                    f"{normalized_width:.6f} "
                    f"{normalized_height:.6f}"
                )

            # Write one label file per image.
            # Empty files are valid for images without usable boxes.
            with open(label_path, "w", encoding="utf-8") as label_file:
                if yolo_labels:
                    label_file.write("\n".join(yolo_labels) + "\n")

            counts["images_processed"] += 1
            counts["labels_written"] += 1

    print("-" * 40)
    for key, value in counts.items():
        print(f"{key.replace('_', ' ').title()}: {value}")

print("\nYOLO CONVERSION COMPLETED")
