
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree


DATASET_ROOT = Path(
    "data/raw/ShanghaiTech_Crowd_Counting_Dataset"
)

CLEANED_ROOT = Path(
    "data/processed/ShanghaiTech_Cleaned"
)

OUTPUT_ROOT = Path(
    "runs/module_a/shanghaitech_density_maps"
)

PARTS = ["part_A_final", "part_B_final"]
SPLITS = ["train_data", "test_data"]

K_NEIGHBORS = 3
BETA = 0.3
MIN_SIGMA = 1.0


def calculate_adaptive_sigmas(points):
    """Calculate adaptive Gaussian sigma for each head point."""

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

    neighbor_distances = distances[:, 1:]
    mean_distances = neighbor_distances.mean(axis=1)

    sigmas = BETA * mean_distances
    sigmas = np.maximum(sigmas, MIN_SIGMA)

    return sigmas.astype(np.float32)


def generate_density_map(image_shape, points):
    """Generate a density map whose sum represents person count."""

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


def process_dataset(part, split):

    annotation_dir = CLEANED_ROOT / part / split

    image_dir = (
        DATASET_ROOT / part / split / "images"
    )

    output_dir = OUTPUT_ROOT / part / split
    output_dir.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(
        annotation_dir.glob("*.npy")
    )

    if not annotation_files:
        raise FileNotFoundError(
            f"No cleaned annotations found in {annotation_dir}"
        )

    stats = {
        "images_processed": 0,
        "annotated_people": 0,
        "density_map_count": 0.0,
        "max_count_error": 0.0,
        "errors": []
    }

    print("\n" + "=" * 65)
    print(f"{part} | {split}")
    print("=" * 65)

    for index, annotation_path in enumerate(
        annotation_files, start=1
    ):

        image_name = annotation_path.stem

        image_path = image_dir / f"{image_name}.jpg"
        density_path = output_dir / f"{image_name}.npy"

        try:
            if not image_path.exists():
                raise FileNotFoundError(image_path)

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Could not read image: {image_path}"
                )

            points = np.load(annotation_path)

            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError(
                    f"Unexpected annotation shape: {points.shape}"
                )

            if not np.isfinite(points).all():
                raise ValueError(
                    "Annotations contain non-finite coordinates"
                )

            height, width = image.shape[:2]

            if len(points) > 0:
                if (
                    np.any(points[:, 0] < 0)
                    or np.any(points[:, 0] >= width)
                    or np.any(points[:, 1] < 0)
                    or np.any(points[:, 1] >= height)
                ):
                    raise ValueError(
                        "Out-of-bounds coordinates found"
                    )

            density_map = generate_density_map(
                image.shape,
                points
            )

            original_count = len(points)
            estimated_count = float(density_map.sum())

            count_error = abs(
                original_count - estimated_count
            )

            np.save(density_path, density_map)

            stats["images_processed"] += 1
            stats["annotated_people"] += original_count
            stats["density_map_count"] += estimated_count

            stats["max_count_error"] = max(
                stats["max_count_error"],
                count_error
            )

            if index % 50 == 0 or index == len(annotation_files):
                print(
                    f"Processed {index}/{len(annotation_files)} images"
                )

        except Exception as error:

            stats["errors"].append({
                "image": image_name,
                "error": str(error)
            })

            print(f"ERROR: {image_name}: {error}")

    print(f"\nImages processed: {stats['images_processed']}")
    print(f"Annotated people: {stats['annotated_people']}")
    print(
        f"Density-map count: {stats['density_map_count']:.4f}"
    )
    print(
        f"Maximum individual count error: "
        f"{stats['max_count_error']:.8f}"
    )
    print(f"Errors: {len(stats['errors'])}")

    return stats


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "dataset": "ShanghaiTech",
        "generation_method": "Adaptive Gaussian density maps",
        "parameters": {
            "k_neighbors": K_NEIGHBORS,
            "beta": BETA,
            "min_sigma": MIN_SIGMA
        },
        "results": {},
        "totals": {
            "images_processed": 0,
            "annotated_people": 0,
            "density_map_count": 0.0,
            "errors": 0
        }
    }

    for part in PARTS:
        for split in SPLITS:

            key = f"{part}/{split}"

            stats = process_dataset(part, split)

            report["results"][key] = stats

            report["totals"]["images_processed"] += (
                stats["images_processed"]
            )

            report["totals"]["annotated_people"] += (
                stats["annotated_people"]
            )

            report["totals"]["density_map_count"] += (
                stats["density_map_count"]
            )

            report["totals"]["errors"] += len(
                stats["errors"]
            )

    report_path = (
        OUTPUT_ROOT / "density_map_generation_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("BATCH DENSITY-MAP GENERATION COMPLETED")
    print("=" * 65)

    print(
        "Total images processed:",
        report["totals"]["images_processed"]
    )

    print(
        "Total annotated people:",
        report["totals"]["annotated_people"]
    )

    print(
        "Total density-map count:",
        f"{report['totals']['density_map_count']:.4f}"
    )

    print(
        "Total errors:",
        report["totals"]["errors"]
    )

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
