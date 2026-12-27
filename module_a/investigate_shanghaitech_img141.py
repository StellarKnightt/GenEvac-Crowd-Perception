
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


ROOT = Path("data/raw/ShanghaiTech_Crowd_Counting_Dataset")

image_path = (
    ROOT / "part_A_final" / "train_data"
    / "images" / "IMG_141.jpg"
)

annotation_path = (
    ROOT / "part_A_final" / "train_data"
    / "ground_truth" / "GT_IMG_141.mat"
)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

height, width = image.shape[:2]

data = loadmat(annotation_path)
image_info = data["image_info"]

points = np.asarray(
    image_info[0, 0][0, 0][0],
    dtype=np.float64
)

finite = np.isfinite(points).all(axis=1)
points = points[finite]

inside = (
    (points[:, 0] >= 0)
    & (points[:, 0] < width)
    & (points[:, 1] >= 0)
    & (points[:, 1] < height)
)

inside_points = points[inside]
outside_points = points[~inside]

print("=" * 60)
print("IMG_141 ANNOTATION INVESTIGATION")
print("=" * 60)

print(f"Image dimensions: {width} x {height}")
print(f"Total valid points: {len(points)}")
print(f"Inside points: {len(inside_points)}")
print(f"Outside points: {len(outside_points)}")

print("\nComplete coordinate ranges:")

print(
    f"X: min={points[:, 0].min():.2f}, "
    f"max={points[:, 0].max():.2f}"
)

print(
    f"Y: min={points[:, 1].min():.2f}, "
    f"max={points[:, 1].max():.2f}"
)

print("\nInside-point ranges:")

if len(inside_points):
    print(
        f"X: {inside_points[:, 0].min():.2f} "
        f"to {inside_points[:, 0].max():.2f}"
    )
    print(
        f"Y: {inside_points[:, 1].min():.2f} "
        f"to {inside_points[:, 1].max():.2f}"
    )

print("\nOutside-point ranges:")

if len(outside_points):
    print(
        f"X: {outside_points[:, 0].min():.2f} "
        f"to {outside_points[:, 0].max():.2f}"
    )
    print(
        f"Y: {outside_points[:, 1].min():.2f} "
        f"to {outside_points[:, 1].max():.2f}"
    )

print("\nOutside-point classification:")

print(
    "Negative X:",
    np.sum(outside_points[:, 0] < 0)
)

print(
    "Negative Y:",
    np.sum(outside_points[:, 1] < 0)
)

print(
    "X beyond image width:",
    np.sum(outside_points[:, 0] >= width)
)

print(
    "Y beyond image height:",
    np.sum(outside_points[:, 1] >= height)
)

print("\nCoordinate percentiles:")

for axis, name in [(0, "X"), (1, "Y")]:
    values = np.percentile(
        points[:, axis],
        [0, 10, 25, 50, 75, 90, 95, 99, 100]
    )

    print(f"\n{name}:")
    print(values)

print("\nFirst 20 outside points:")

for point in outside_points[:20]:
    print(f"({point[0]:.3f}, {point[1]:.3f})")

print("\nInvestigation completed.")
