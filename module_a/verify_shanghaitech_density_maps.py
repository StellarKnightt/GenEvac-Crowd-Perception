
from pathlib import Path
import json

import cv2
import numpy as np


DATASET_ROOT = Path(
    "data/raw/ShanghaiTech_Crowd_Counting_Dataset"
)

CLEANED_ROOT = Path(
    "data/processed/ShanghaiTech_Cleaned"
)

DENSITY_ROOT = Path(
    "runs/module_a/shanghaitech_density_maps"
)

CLEANING_REPORT = (
    CLEANED_ROOT / "cleaning_report.json"
)

GENERATION_REPORT = (
    DENSITY_ROOT / "density_map_generation_report.json"
)

PARTS = ["part_A_final", "part_B_final"]
SPLITS = ["train_data", "test_data"]

COUNT_TOLERANCE = 0.001


with open(CLEANING_REPORT, "r", encoding="utf-8") as file:
    cleaning_report = json.load(file)

with open(GENERATION_REPORT, "r", encoding="utf-8") as file:
    generation_report = json.load(file)


total_expected = 0
total_verified = 0
total_people = 0

missing_maps = []
unexpected_maps = []
shape_errors = []
invalid_maps = []
count_errors = []

maximum_count_error = 0.0


for part in PARTS:
    for split in SPLITS:

        key = f"{part}/{split}"

        print("\n" + "=" * 65)
        print(key)
        print("=" * 65)

        image_dir = (
            DATASET_ROOT / part / split / "images"
        )

        annotation_dir = CLEANED_ROOT / part / split

        density_dir = DENSITY_ROOT / part / split

        expected_annotations = sorted(
            annotation_dir.glob("*.npy")
        )

        actual_density_files = {
            path.name
            for path in density_dir.glob("*.npy")
        }

        expected_density_files = {
            path.name
            for path in expected_annotations
        }

        missing = (
            expected_density_files - actual_density_files
        )

        unexpected = (
            actual_density_files - expected_density_files
        )

        missing_maps.extend(
            f"{key}/{name}" for name in missing
        )

        unexpected_maps.extend(
            f"{key}/{name}" for name in unexpected
        )

        split_verified = 0
        split_people = 0
        split_max_error = 0.0

        for annotation_path in expected_annotations:

            image_name = annotation_path.stem

            image_path = image_dir / f"{image_name}.jpg"

            density_path = (
                density_dir / f"{image_name}.npy"
            )

            if not density_path.exists():
                continue

            if not image_path.exists():
                shape_errors.append(
                    f"{key}/{image_name}: source image missing"
                )
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                shape_errors.append(
                    f"{key}/{image_name}: unreadable image"
                )
                continue

            points = np.load(
                annotation_path,
                allow_pickle=False
            )

            density_map = np.load(
                density_path,
                allow_pickle=False
            )

            height, width = image.shape[:2]

            # Check density-map dimensions.
            if density_map.shape != (height, width):
                shape_errors.append(
                    f"{key}/{image_name}: "
                    f"expected {(height, width)}, "
                    f"got {density_map.shape}"
                )
                continue

            # Check numerical validity.
            if (
                density_map.dtype != np.float32
                or not np.isfinite(density_map).all()
                or np.any(density_map < 0)
            ):
                invalid_maps.append(
                    f"{key}/{image_name}"
                )
                continue

            # Verify density-map sum against annotations.
            expected_count = len(points)
            actual_count = float(density_map.sum())

            error = abs(
                expected_count - actual_count
            )

            split_max_error = max(
                split_max_error, error
            )

            maximum_count_error = max(
                maximum_count_error, error
            )

            if error > COUNT_TOLERANCE:
                count_errors.append({
                    "image": f"{key}/{image_name}",
                    "expected": expected_count,
                    "actual": actual_count,
                    "error": error
                })
                continue

            split_verified += 1
            split_people += expected_count

        split_expected = len(expected_annotations)

        total_expected += split_expected
        total_verified += split_verified
        total_people += split_people

        print(f"Expected maps: {split_expected}")
        print(f"Actual maps: {len(actual_density_files)}")
        print(f"Verified maps: {split_verified}")
        print(f"Missing maps: {len(missing)}")
        print(f"Unexpected maps: {len(unexpected)}")
        print(f"Verified people: {split_people}")
        print(
            f"Maximum count error: {split_max_error:.8f}"
        )


print("\n" + "=" * 65)
print("FINAL DENSITY-MAP VERIFICATION")
print("=" * 65)

print(f"Expected maps: {total_expected}")
print(f"Verified maps: {total_verified}")
print(f"Verified annotated people: {total_people}")

print(f"Missing maps: {len(missing_maps)}")
print(f"Unexpected maps: {len(unexpected_maps)}")
print(f"Shape errors: {len(shape_errors)}")
print(f"Invalid maps: {len(invalid_maps)}")
print(f"Count errors: {len(count_errors)}")

print(
    f"Maximum individual count error: "
    f"{maximum_count_error:.8f}"
)

success = (
    total_expected == 1195
    and total_verified == 1195
    and total_people == 328823
    and not missing_maps
    and not unexpected_maps
    and not shape_errors
    and not invalid_maps
    and not count_errors
)

if success:
    print("\nSUCCESS: All density maps verified.")
else:
    print("\nWARNING: Verification failed.")

    if missing_maps:
        print("\nMissing maps:", missing_maps[:10])

    if unexpected_maps:
        print("\nUnexpected maps:", unexpected_maps[:10])

    if shape_errors:
        print("\nShape errors:", shape_errors[:10])

    if invalid_maps:
        print("\nInvalid maps:", invalid_maps[:10])

    if count_errors:
        print("\nCount errors:", count_errors[:10])
