
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


ROOT = Path("data/raw/ShanghaiTech_Crowd_Counting_Dataset")

PARTS = ["part_A_final", "part_B_final"]
SPLITS = ["train_data", "test_data"]


def load_points(path):
    data = loadmat(path)
    return np.asarray(
        data["image_info"][0, 0][0, 0][0],
        dtype=np.float64
    )


for part in PARTS:
    for split in SPLITS:

        folder = ROOT / part / split
        image_dir = folder / "images"
        gt_dir = folder / "ground_truth"

        records = []

        for gt_path in sorted(gt_dir.glob("*.mat")):

            image_name = gt_path.stem.removeprefix("GT_")
            matches = list(image_dir.glob(image_name + ".*"))

            if not matches:
                continue

            image = cv2.imread(str(matches[0]))

            if image is None:
                continue

            height, width = image.shape[:2]
            points = load_points(gt_path)

            finite = np.isfinite(points).all(axis=1)
            points = points[finite]

            inside = (
                (points[:, 0] >= 0)
                & (points[:, 0] < width)
                & (points[:, 1] >= 0)
                & (points[:, 1] < height)
            )

            total = len(points)
            outside_count = int((~inside).sum())

            percentage = (
                outside_count / total * 100
                if total else 0
            )

            records.append({
                "image": image_name,
                "total": total,
                "outside": outside_count,
                "outside_pct": percentage,
                "width": width,
                "height": height
            })

        records.sort(
            key=lambda item: item["outside_pct"],
            reverse=True
        )

        print("\n" + "=" * 70)
        print(f"{part} | {split}")
        print("=" * 70)

        affected = [
            item for item in records
            if item["outside"] > 0
        ]

        significant = [
            item for item in records
            if item["outside_pct"] >= 5
        ]

        print(f"Total images: {len(records)}")
        print(f"Images with out-of-bounds points: {len(affected)}")
        print(f"Images with at least 5% out-of-bounds points: {len(significant)}")

        print("\nTop 15 affected images:")

        for item in records[:15]:
            print(
                f"{item['image']}: "
                f"total={item['total']}, "
                f"outside={item['outside']}, "
                f"outside_pct={item['outside_pct']:.2f}%, "
                f"size={item['width']}x{item['height']}"
            )
