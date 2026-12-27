
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree


DATASET_ROOT = Path(
    "data/raw/ShanghaiTech_Crowd_Counting_Dataset"
)

CLEANED_ROOT = Path(
    "data/processed/ShanghaiTech_Cleaned"
)

OUTPUT_ROOT = Path(
    "runs/module_a/sample_density_maps"
)

SAMPLES = [
    ("part_A_final", "train_data", "IMG_1"),
    ("part_B_final", "train_data", "IMG_1"),
]

K_NEIGHBORS = 3
BETA = 0.3
MIN_SIGMA = 1.0


def calculate_adaptive_sigmas(points):
    """
    Calculate a Gaussian sigma for each head point
    using the distances to its three nearest neighbors.
    """

    number_of_points = len(points)

    if number_of_points <= K_NEIGHBORS:
        return np.full(
            number_of_points,
            4.0,
            dtype=np.float32
        )

    tree = cKDTree(points)

    distances, _ = tree.query(
        points,
        k=K_NEIGHBORS + 1
    )

    # The first distance is zero because it is the
    # distance from each point to itself.
    neighbor_distances = distances[:, 1:]

    mean_distances = neighbor_distances.mean(axis=1)

    sigmas = BETA * mean_distances

    sigmas = np.maximum(sigmas, MIN_SIGMA)

    return sigmas.astype(np.float32)


def generate_density_map(image_shape, points):
    """
    Generate a density map.
    Each head point contributes exactly one unit of density.
    """

    height, width = image_shape[:2]

    density_map = np.zeros(
        (height, width),
        dtype=np.float32
    )

    if len(points) == 0:
        return density_map

    sigmas = calculate_adaptive_sigmas(points)

    for (x, y), sigma in zip(points, sigmas):

        radius = int(np.ceil(3 * sigma))

        center_x = int(round(x))
        center_y = int(round(y))

        x1 = max(0, center_x - radius)
        x2 = min(width, center_x + radius + 1)

        y1 = max(0, center_y - radius)
        y2 = min(height, center_y + radius + 1)

        grid_x, grid_y = np.meshgrid(
            np.arange(x1, x2),
            np.arange(y1, y2)
        )

        gaussian = np.exp(
            -(
                (grid_x - x) ** 2
                + (grid_y - y) ** 2
            ) / (2 * sigma ** 2)
        )

        gaussian_sum = gaussian.sum()

        if gaussian_sum > 0:
            gaussian /= gaussian_sum

        density_map[y1:y2, x1:x2] += gaussian

    return density_map


OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


for part, split, image_name in SAMPLES:

    print("\n" + "=" * 60)
    print(f"{part} | {split} | {image_name}")
    print("=" * 60)

    image_path = (
        DATASET_ROOT / part / split
        / "images" / f"{image_name}.jpg"
    )

    points_path = (
        CLEANED_ROOT / part / split
        / f"{image_name}.npy"
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not points_path.exists():
        raise FileNotFoundError(points_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    points = np.load(points_path)

    density_map = generate_density_map(
        image.shape,
        points
    )

    original_count = len(points)
    estimated_count = float(density_map.sum())

    difference = abs(
        original_count - estimated_count
    )

    print(f"Image dimensions: {image.shape[1]} x {image.shape[0]}")
    print(f"Annotated people: {original_count}")
    print(f"Density-map count: {estimated_count:.4f}")
    print(f"Absolute count difference: {difference:.8f}")

    # Save the numerical density map.
    density_path = (
        OUTPUT_ROOT /
        f"{part}_{split}_{image_name}_density.npy"
    )

    np.save(density_path, density_map)

    # Create a visual comparison.
    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(image)

    if len(points):
        axes[1].scatter(
            points[:, 0],
            points[:, 1],
            s=5,
            c="lime"
        )

    axes[1].set_title(
        f"Head Annotations ({original_count})"
    )
    axes[1].axis("off")

    # Improve visualization contrast without changing
    # the actual density-map values.

    positive_values = density_map[density_map > 0]

    if len(positive_values) > 0:
        display_max = np.percentile(positive_values, 99.5)

        axes[2].imshow(
            density_map,
            cmap="jet",
            vmin=0,
            vmax=display_max
        )
    else:
        axes[2].imshow(density_map, cmap="jet")

    axes[2].set_title(
        f"Density Map (Count: {estimated_count:.2f})"
    )
    axes[2].axis("off")

    fig.suptitle(
        f"{part} | {image_name}",
        fontsize=14
    )

    plt.tight_layout()

    visualization_path = (
        OUTPUT_ROOT /
        f"{part}_{split}_{image_name}_visualization.png"
    )

    plt.savefig(
        visualization_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved density map: {density_path}")
    print(f"Saved visualization: {visualization_path}")


print("\nSample density-map generation completed.")
