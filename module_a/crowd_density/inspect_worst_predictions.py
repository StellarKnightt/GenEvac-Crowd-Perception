
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


REPORT_PATH = Path(
    "runs/module_a/crowd_density_evaluation/test_results.json"
)

DATASET_ROOT = Path(
    "data/raw/ShanghaiTech_Crowd_Counting_Dataset"
)

OUTPUT_DIR = Path(
    "runs/module_a/crowd_density_evaluation/worst_cases"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


with open(REPORT_PATH, "r", encoding="utf-8") as file:
    report = json.load(file)

results = report["results"]["per_image_results"]


for part in sorted(set(item["part"] for item in results)):

    records = [
        item for item in results
        if item["part"] == part
    ]

    records.sort(
        key=lambda item: item["absolute_error"],
        reverse=True
    )

    worst_records = records[:5]

    image_dir = (
        DATASET_ROOT
        / part
        / "test_data"
        / "images"
    )

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()

    for index, (ax, item) in enumerate(
        zip(axes, worst_records)
    ):

        image_id = item["image_id"]

        matches = list(image_dir.glob(f"{image_id}.*"))

        if not matches:
            raise FileNotFoundError(
                f"Image not found: {image_id} in {image_dir}"
            )

        image = cv2.imread(str(matches[0]))

        if image is None:
            raise ValueError(
                f"Could not read image: {matches[0]}"
            )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        actual = item["actual_count"]
        predicted = item["predicted_count"]
        error = predicted - actual

        ax.imshow(image)

        ax.set_title(
            f"{image_id}\n"
            f"Actual: {actual:.1f} | "
            f"Predicted: {predicted:.1f}\n"
            f"Error: {error:+.1f}",
            fontsize=10
        )

        ax.axis("off")

    for ax in axes[len(worst_records):]:
        ax.axis("off")

    fig.suptitle(
        f"Worst 5 Crowd Count Predictions: {part}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{part}_worst5.png"

    plt.savefig(output_path, dpi=180)
    plt.close()

    print("Saved:", output_path)


print("\nSUCCESS: Worst-case images generated.")
