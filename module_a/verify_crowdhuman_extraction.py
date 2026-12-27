
from pathlib import Path
import json

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "processed" / "CrowdHuman"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

splits = {
    "train": "annotation_train.odgt",
    "val": "annotation_val.odgt",
}

print("CROWDHUMAN EXTRACTION VERIFICATION")
print("-" * 45)

for split, annotation_file in splits.items():
    image_dir = DATASET_DIR / "images" / split
    annotation_path = DATASET_DIR / "annotations" / annotation_file

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    if not annotation_path.exists():
        raise FileNotFoundError(annotation_path)

    images = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    with open(annotation_path, "r", encoding="utf-8") as file:
        annotations = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    print(f"\n{split.upper()} SET")
    print(f"Images found: {len(images)}")
    print(f"Annotation records: {len(annotations)}")

    image_ids = {p.stem for p in images}
    annotation_ids = {str(item["ID"]) for item in annotations}

    print(f"Unique image IDs: {len(image_ids)}")
    print(f"Unique annotation IDs: {len(annotation_ids)}")

    missing_images = annotation_ids - image_ids
    print(f"Annotations without matching images: {len(missing_images)}")

    if missing_images:
        print("First few missing IDs:", list(missing_images)[:5])

print("\nVERIFICATION COMPLETED")
