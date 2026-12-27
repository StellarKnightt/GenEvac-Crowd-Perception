
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "processed" / "CrowdHuman"

splits = ["train", "val"]

print("CROWDHUMAN YOLO LABEL VERIFICATION")
print("=" * 50)

for split in splits:

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    image_extensions = {".jpg", ".jpeg", ".png"}

    images = [
        path for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in image_extensions
    ]

    labels = list(label_dir.rglob("*.txt"))

    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}

    missing_labels = image_stems - label_stems
    extra_labels = label_stems - image_stems

    counts = Counter()
    total_boxes = 0

    for label_path in labels:

        with open(label_path, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                values = line.split()

                if len(values) != 5:
                    counts["invalid_format"] += 1
                    continue

                try:
                    class_id = int(values[0])
                    x_center, y_center, width, height = map(
                        float, values[1:]
                    )
                except ValueError:
                    counts["invalid_values"] += 1
                    continue

                if class_id != 0:
                    counts["incorrect_class"] += 1
                    continue

                if not all(
                    0 <= value <= 1
                    for value in [
                        x_center,
                        y_center,
                        width,
                        height
                    ]
                ):
                    counts["out_of_range"] += 1
                    continue

                if width <= 0 or height <= 0:
                    counts["invalid_dimensions"] += 1
                    continue

                counts["valid_boxes"] += 1
                total_boxes += 1

    print(f"\n{split.upper()} SET")
    print("-" * 40)
    print(f"Images found: {len(images)}")
    print(f"Label files found: {len(labels)}")
    print(f"Images missing labels: {len(missing_labels)}")
    print(f"Extra label files: {len(extra_labels)}")
    print(f"Valid bounding boxes: {total_boxes}")
    print(f"Invalid format: {counts['invalid_format']}")
    print(f"Invalid values: {counts['invalid_values']}")
    print(f"Incorrect class IDs: {counts['incorrect_class']}")
    print(f"Out-of-range coordinates: {counts['out_of_range']}")
    print(f"Invalid dimensions: {counts['invalid_dimensions']}")

print("\nYOLO LABEL VERIFICATION COMPLETED")
