
from pathlib import Path
import json

import numpy as np


ROOT = Path("data/processed/ShanghaiTech_Cleaned")

REPORT_PATH = ROOT / "cleaning_report.json"

with open(REPORT_PATH, "r", encoding="utf-8") as file:
    report = json.load(file)


total_files = 0
total_points = 0
invalid_points = 0
out_of_bounds_points = 0
missing_files = []
unexpected_files = []

for split_name, split_data in report["splits"].items():

    print("\n" + "=" * 60)
    print(split_name)
    print("=" * 60)

    split_path = ROOT / split_name

    expected_files = {
        record["image"].rsplit(".", 1)[0] + ".npy"
        for record in split_data["image_records"]
        if record["status"] == "retained"
    }

    actual_files = {
        path.name
        for path in split_path.glob("*.npy")
    }

    missing = expected_files - actual_files
    unexpected = actual_files - expected_files

    missing_files.extend(
        f"{split_name}/{name}" for name in missing
    )

    unexpected_files.extend(
        f"{split_name}/{name}" for name in unexpected
    )

    split_points = 0

    for filename in sorted(actual_files):

        points = np.load(split_path / filename)

        if points.ndim != 2 or points.shape[1] != 2:
            invalid_points += 1
            continue

        if not np.isfinite(points).all():
            invalid_points += 1
            continue

        split_points += len(points)

    total_files += len(actual_files)
    total_points += split_points

    print(f"Expected files: {len(expected_files)}")
    print(f"Actual files: {len(actual_files)}")
    print(f"Missing files: {len(missing)}")
    print(f"Unexpected files: {len(unexpected)}")
    print(f"Saved head points: {split_points}")


print("\n" + "=" * 60)
print("FINAL VERIFICATION")
print("=" * 60)

print(f"Total saved annotation files: {total_files}")
print(f"Total saved head points: {total_points}")
print(f"Invalid annotation arrays: {invalid_points}")
print(f"Missing files: {len(missing_files)}")
print(f"Unexpected files: {len(unexpected_files)}")

print(
    "Matches cleaning report:",
    total_files == report["summary"]["images_retained"]
    and total_points == report["summary"]["points_in_retained_images"]
)

if (
    total_files == report["summary"]["images_retained"]
    and total_points == report["summary"]["points_in_retained_images"]
    and invalid_points == 0
    and not missing_files
    and not unexpected_files
):
    print("\nSUCCESS: Cleaned annotations verified.")
else:
    print("\nWARNING: Verification failed. Investigate before proceeding.")
