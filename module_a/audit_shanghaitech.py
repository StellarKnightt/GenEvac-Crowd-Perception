
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from scipy.io import loadmat


DATASET_ROOT = Path(
    "data/raw/ShanghaiTech_Crowd_Counting_Dataset"
)

PARTS = ["part_A_final", "part_B_final"]
SPLITS = ["train_data", "test_data"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_head_points(annotation_path):
    """Extract head-point coordinates from a ShanghaiTech MAT file."""

    data = loadmat(annotation_path)
    image_info = data["image_info"]

    points = np.asarray(
        image_info[0, 0][0, 0][0],
        dtype=np.float64
    )

    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"Unexpected point format in {annotation_path.name}: "
            f"{points.shape}"
        )

    return points


for part in PARTS:

    for split in SPLITS:

        print("\n" + "=" * 65)
        print(f"{part} | {split}")
        print("=" * 65)

        split_path = DATASET_ROOT / part / split

        image_dir = split_path / "images"
        gt_dir = split_path / "ground_truth"

        image_files = {
            file.stem: file
            for file in image_dir.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        }

        annotation_files = sorted(gt_dir.glob("*.mat"))

        matched_pairs = 0
        missing_images = 0
        unreadable_images = 0
        invalid_annotations = 0
        non_finite_points = 0
        out_of_bounds_points = 0

        crowd_counts = []
        image_dimensions = Counter()

        matched_image_stems = set()

        for annotation_path in annotation_files:

            # GT_IMG_1.mat should correspond to IMG_1.jpg
            expected_image_stem = annotation_path.stem

            if expected_image_stem.startswith("GT_"):
                expected_image_stem = expected_image_stem[3:]

            image_path = image_files.get(expected_image_stem)

            if image_path is None:
                missing_images += 1
                continue

            matched_image_stems.add(expected_image_stem)

            image = cv2.imread(str(image_path))

            if image is None:
                unreadable_images += 1
                continue

            height, width = image.shape[:2]

            image_dimensions[(width, height)] += 1

            try:
                points = load_head_points(annotation_path)
            except Exception as error:
                invalid_annotations += 1
                print(
                    f"Invalid annotation: {annotation_path.name}"
                    f" | {error}"
                )
                continue

            matched_pairs += 1

            number_of_points = len(points)
            crowd_counts.append(number_of_points)

            finite_mask = np.isfinite(points).all(axis=1)

            non_finite_points += int(
                np.sum(~finite_mask)
            )

            valid_finite_points = points[finite_mask]

            inside_mask = (
                (valid_finite_points[:, 0] >= 0)
                & (valid_finite_points[:, 0] < width)
                & (valid_finite_points[:, 1] >= 0)
                & (valid_finite_points[:, 1] < height)
            )

            out_of_bounds_points += int(
                np.sum(~inside_mask)
            )

        images_without_annotations = (
            set(image_files.keys()) - matched_image_stems
        )

        print(f"Image files: {len(image_files)}")
        print(f"Annotation files: {len(annotation_files)}")
        print(f"Matched and readable pairs: {matched_pairs}")

        print(f"Missing images: {missing_images}")
        print(f"Images without annotations: {len(images_without_annotations)}")
        print(f"Unreadable images: {unreadable_images}")
        print(f"Invalid annotations: {invalid_annotations}")

        print(f"Non-finite head points: {non_finite_points}")
        print(f"Out-of-bounds head points: {out_of_bounds_points}")

        if crowd_counts:

            counts = np.asarray(crowd_counts)

            print("\nCrowd-count statistics:")
            print(f"Minimum people/image: {counts.min()}")
            print(f"Maximum people/image: {counts.max()}")
            print(f"Mean people/image: {counts.mean():.2f}")
            print(f"Median people/image: {np.median(counts):.2f}")
            print(f"Total annotated people: {counts.sum()}")

            print("\nMost common image dimensions:")

            for dimensions, frequency in image_dimensions.most_common(5):
                width, height = dimensions
                print(
                    f"{width} x {height}: {frequency} images"
                )

print("\n" + "=" * 65)
print("SHANGHAITECH DATASET AUDIT COMPLETED")
print("=" * 65)
