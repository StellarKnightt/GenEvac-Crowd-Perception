
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


DATASET_ROOT = Path(
    "data/raw/ShanghaiTech_Crowd_Counting_Dataset"
)

OUTPUT_DIR = Path(
    "runs/module_a/shanghaitech_coordinate_review"
)

SAMPLES = [
    ("part_A_final", "train_data", "GT_IMG_228.mat"),
    ("part_A_final", "train_data", "GT_IMG_36.mat"),
]


def load_head_points(annotation_path):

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
            f"Unexpected annotation shape: {points.shape}"
        )

    return points


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


for part, split, annotation_name in SAMPLES:

    print("\n" + "=" * 60)
    print(f"{part} | {split} | {annotation_name}")
    print("=" * 60)

    split_path = DATASET_ROOT / part / split

    annotation_path = (
        split_path / "ground_truth" / annotation_name
    )

    image_stem = annotation_path.stem.removeprefix("GT_")

    image_matches = list(
        (split_path / "images").glob(image_stem + ".*")
    )

    if not annotation_path.exists():
        print("Annotation file not found.")
        continue

    if not image_matches:
        print("Corresponding image not found.")
        continue

    image_path = image_matches[0]

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read image.")
        continue

    height, width = image.shape[:2]

    points = load_head_points(annotation_path)

    finite_mask = np.isfinite(points).all(axis=1)
    finite_points = points[finite_mask]

    inside_mask = (
        (finite_points[:, 0] >= 0)
        & (finite_points[:, 0] < width)
        & (finite_points[:, 1] >= 0)
        & (finite_points[:, 1] < height)
    )

    inside_points = finite_points[inside_mask]
    outside_points = finite_points[~inside_mask]

    # Create a separate canvas with a header.
    header_height = 60

    canvas = np.full(
        (height + header_height, width, 3),
        255,
        dtype=np.uint8
    )

    canvas[header_height:, :] = image

    # Draw valid head positions in green.
    for x, y in inside_points:

        cv2.circle(
            canvas,
            (int(round(x)), int(round(y)) + header_height),
            2,
            (0, 180, 0),
            -1
        )

    # Project out-of-bounds points onto the nearest boundary.
    for x, y in outside_points:

        projected_x = int(np.clip(round(x), 0, width - 1))
        projected_y = int(np.clip(round(y), 0, height - 1))

        cv2.circle(
            canvas,
            (projected_x, projected_y + header_height),
            6,
            (0, 0, 255),
            2
        )

    cv2.putText(
        canvas,
        f"{part} | {split} | {image_stem}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1
    )

    cv2.putText(
        canvas,
        f"Inside: {len(inside_points)} | Outside: {len(outside_points)}",
        (10, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1
    )

    output_name = (
        f"{part}_{split}_{image_stem}_review.jpg"
    )

    output_path = OUTPUT_DIR / output_name

    cv2.imwrite(str(output_path), canvas)

    print(f"Image dimensions: {width} x {height}")
    print(f"Total points: {len(points)}")
    print(f"Inside points: {len(inside_points)}")
    print(f"Outside points: {len(outside_points)}")
    print(f"Saved: {output_path}")

    if len(outside_points) > 0:

        print("\nFirst 10 out-of-bounds coordinates:")

        for point in outside_points[:10]:
            print(
                f"x={point[0]:.3f}, y={point[1]:.3f}"
            )


print("\nCoordinate visualization completed.")
