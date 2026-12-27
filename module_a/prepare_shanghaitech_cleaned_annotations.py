
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.io import loadmat


ROOT = Path("data/raw/ShanghaiTech_Crowd_Counting_Dataset")

OUTPUT_ROOT = Path(
    "data/processed/ShanghaiTech_Cleaned"
)

PARTS = ["part_A_final", "part_B_final"]
SPLITS = ["train_data", "test_data"]

MAX_OUTSIDE_PERCENT = 5.0
MIN_OUTSIDE_POINTS_FOR_EXCLUSION = 5

report = {
    "dataset": "ShanghaiTech",
    "cleaning_policy": {
        "max_outside_percent": MAX_OUTSIDE_PERCENT,
        "min_outside_points_for_exclusion":
            MIN_OUTSIDE_POINTS_FOR_EXCLUSION,
        "individual_out_of_bounds_points": "excluded",
        "original_annotations": "preserved"
    },
    "splits": {},
    "summary": {
        "images_processed": 0,
        "images_retained": 0,
        "images_excluded": 0,
        "original_points": 0,
        "individual_points_removed": 0,
        "points_in_retained_images": 0
    }
}


def load_points(annotation_path):

    data = loadmat(annotation_path)

    points = np.asarray(
        data["image_info"][0, 0][0, 0][0],
        dtype=np.float64
    )

    return points.reshape(-1, 2)


for part in PARTS:

    for split in SPLITS:

        split_name = f"{part}/{split}"

        print("\n" + "=" * 65)
        print(split_name)
        print("=" * 65)

        input_path = ROOT / part / split

        image_dir = input_path / "images"
        gt_dir = input_path / "ground_truth"

        output_dir = OUTPUT_ROOT / part / split

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        split_report = {
            "images_processed": 0,
            "images_retained": 0,
            "images_excluded": 0,
            "original_points": 0,
            "individual_points_removed": 0,
            "retained_points": 0,
            "excluded_images": [],
            "image_records": []
        }

        for gt_path in sorted(gt_dir.glob("*.mat")):

            image_name = gt_path.stem.removeprefix("GT_")

            image_matches = list(
                image_dir.glob(image_name + ".*")
            )

            if not image_matches:
                raise FileNotFoundError(
                    f"Missing image for {gt_path.name}"
                )

            image_path = image_matches[0]

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Unreadable image: {image_path}"
                )

            height, width = image.shape[:2]

            points = load_points(gt_path)

            if not np.isfinite(points).all():
                raise ValueError(
                    f"Non-finite points in {gt_path.name}"
                )

            total_points = len(points)

            inside_mask = (
                (points[:, 0] >= 0)
                & (points[:, 0] < width)
                & (points[:, 1] >= 0)
                & (points[:, 1] < height)
            )

            outside_count = int((~inside_mask).sum())

            outside_percentage = (
                outside_count / total_points * 100
                if total_points else 0
            )

            exclude_image = (
                outside_percentage > MAX_OUTSIDE_PERCENT
                and outside_count >=
                MIN_OUTSIDE_POINTS_FOR_EXCLUSION
            )

            split_report["images_processed"] += 1
            split_report["original_points"] += total_points

            record = {
                "image": image_path.name,
                "original_points": total_points,
                "outside_points": outside_count,
                "outside_percentage": round(
                    outside_percentage, 3
                ),
                "status": None
            }

            if exclude_image:

                record["status"] = "excluded"

                split_report["images_excluded"] += 1
                split_report["excluded_images"].append(
                    image_path.name
                )

            else:

                clean_points = points[inside_mask]

                output_file = (
                    output_dir / f"{image_name}.npy"
                )

                np.save(output_file, clean_points)

                record["status"] = "retained"
                record["retained_points"] = len(clean_points)

                split_report["images_retained"] += 1

                split_report[
                    "individual_points_removed"
                ] += outside_count

                split_report["retained_points"] += len(
                    clean_points
                )

            split_report["image_records"].append(record)

        report["splits"][split_name] = split_report

        for key in [
            "images_processed",
            "images_retained",
            "images_excluded",
            "original_points",
            "individual_points_removed",
            "retained_points"
        ]:
            summary_key = {
                "retained_points": "points_in_retained_images"
            }.get(key, key)

            report["summary"][summary_key] += (
                split_report[key]
            )

        print(
            f"Images processed: "
            f"{split_report['images_processed']}"
        )
        print(
            f"Images retained: "
            f"{split_report['images_retained']}"
        )
        print(
            f"Images excluded: "
            f"{split_report['images_excluded']}"
        )
        print(
            f"Individual points removed: "
            f"{split_report['individual_points_removed']}"
        )
        print(
            f"Retained head points: "
            f"{split_report['retained_points']}"
        )


OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

report_path = OUTPUT_ROOT / "cleaning_report.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 65)
print("CLEANING COMPLETED")
print("=" * 65)

print(json.dumps(report["summary"], indent=4))
print(f"\nReport saved to: {report_path}")
