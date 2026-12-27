
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


ROOT = Path("data/raw/ShanghaiTech_Crowd_Counting_Dataset")

PARTS = ["part_A_final", "part_B_final"]
SPLITS = ["train_data", "test_data"]


def load_points(path):
    data = loadmat(path)
    points = data["image_info"][0, 0][0, 0][0]
    return np.asarray(points, dtype=np.float64)


for part in PARTS:
    for split in SPLITS:

        print("\n" + "=" * 65)
        print(f"{part} | {split}")
        print("=" * 65)

        folder = ROOT / part / split
        image_dir = folder / "images"
        gt_dir = folder / "ground_truth"

        counts = {
            "negative_x": 0,
            "negative_y": 0,
            "x_equal_width": 0,
            "y_equal_height": 0,
            "x_greater_width": 0,
            "y_greater_height": 0,
        }

        examples = {key: [] for key in counts}

        for gt_file in sorted(gt_dir.glob("*.mat")):

            image_stem = gt_file.stem.removeprefix("GT_")

            image_path = None
            for extension in [".jpg", ".jpeg", ".png"]:
                candidate = image_dir / f"{image_stem}{extension}"
                if candidate.exists():
                    image_path = candidate
                    break

            if image_path is None:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]
            points = load_points(gt_file)

            for x, y in points:

                if not np.isfinite([x, y]).all():
                    continue

                conditions = {
                    "negative_x": x < 0,
                    "negative_y": y < 0,
                    "x_equal_width": x == width,
                    "y_equal_height": y == height,
                    "x_greater_width": x > width,
                    "y_greater_height": y > height,
                }

                for key, condition in conditions.items():
                    if condition:
                        counts[key] += 1

                        if len(examples[key]) < 5:
                            examples[key].append(
                                (gt_file.name, image_path.name,
                                 width, height, float(x), float(y))
                            )

        for key, value in counts.items():
            print(f"{key}: {value}")

            for example in examples[key]:
                gt_name, img_name, w, h, x, y = example

                print(
                    f"  {gt_name} | {img_name} | "
                    f"image={w}x{h} | point=({x:.3f}, {y:.3f})"
                )

print("\nCoordinate inspection completed.")
