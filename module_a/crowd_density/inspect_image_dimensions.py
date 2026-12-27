from pathlib import Path
from collections import Counter

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ShanghaiTech_Crowd_Counting_Dataset"
)

PARTS = ["part_A_final", "part_B_final"]

for part in PARTS:

    print(f"\n{'=' * 50}")
    print(f"{part}")
    print("=" * 50)

    dimensions = []
    unreadable = []

    for split in ["train_data", "test_data"]:

        image_dir = IMAGE_ROOT / part / split / "images"

        for image_path in image_dir.glob("*.jpg"):

            image = cv2.imread(str(image_path))

            if image is None:
                unreadable.append(image_path.name)
                continue

            height, width = image.shape[:2]
            dimensions.append((width, height))

    dimension_counts = Counter(dimensions)

    print(f"Total readable images: {len(dimensions)}")
    print(f"Unique image dimensions: {len(dimension_counts)}")

    print("\nMost common dimensions:")

    for (width, height), count in dimension_counts.most_common(10):
        print(f"{width} x {height}: {count} images")

    if dimensions:
        print("\nMinimum width:", min(w for w, h in dimensions))
        print("Minimum height:", min(h for w, h in dimensions))

    print("\nUnreadable images:", len(unreadable))