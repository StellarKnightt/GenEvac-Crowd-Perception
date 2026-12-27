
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

print("CROWDHUMAN ANNOTATION AUDIT")
print("=" * 45)

for split, annotation_filename in splits.items():

    annotation_path = DATASET_DIR / "annotations" / annotation_filename
    image_dir = DATASET_DIR / "images" / split

    tag_counts = Counter()
    ignore_counts = Counter()
    head_ignore_counts = Counter()

    total_boxes = 0

    with open(annotation_path, "r", encoding="utf-8") as file:

        first_line = file.readline()
        first_record = json.loads(first_line)

        image_id = first_record["ID"]

        # Search recursively, including subdirectories.
        image_matches = list(image_dir.rglob(f"{image_id}.*"))

        if not image_matches:
            raise FileNotFoundError(
                f"Image not found for annotation ID: {image_id}"
            )

        with Image.open(image_matches[0]) as image:
            image_width, image_height = image.size

        # Process the first record.
        records = [first_record]

        # Process remaining records without loading them all into memory.
        for line in file:
            if line.strip():
                records.append(json.loads(line))

                if len(records) >= 500:
                    for record in records:
                        for box in record.get("gtboxes", []):
                            total_boxes += 1
                            tag = box.get("tag", "missing")
                            tag_counts[tag] += 1

                            extra = box.get("extra") or {}
                            if extra.get("ignore", 0) == 1:
                                ignore_counts[tag] += 1

                            head_attr = box.get("head_attr") or {}
                            if head_attr.get("ignore", 0) == 1:
                                head_ignore_counts[tag] += 1

                    records = []

        # Process any remaining records.
        for record in records:
            for box in record.get("gtboxes", []):
                total_boxes += 1
                tag = box.get("tag", "missing")
                tag_counts[tag] += 1

                extra = box.get("extra") or {}
                if extra.get("ignore", 0) == 1:
                    ignore_counts[tag] += 1

                head_attr = box.get("head_attr") or {}
                if head_attr.get("ignore", 0) == 1:
                    head_ignore_counts[tag] += 1

    print(f"\n{split.upper()} SET")
    print("-" * 35)
    print(f"Total annotated boxes: {total_boxes}")
    print(f"Annotation types: {dict(tag_counts)}")
    print(f"Ignore flags by type: {dict(ignore_counts)}")
    print(f"Head ignore flags by type: {dict(head_ignore_counts)}")
    print(f"First image dimensions: {image_width} x {image_height}")

print("\nANNOTATION AUDIT COMPLETED")
