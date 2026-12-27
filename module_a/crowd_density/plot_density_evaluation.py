
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPORT_PATH = Path(
    "runs/module_a/crowd_density_evaluation/test_results.json"
)

OUTPUT_DIR = Path(
    "runs/module_a/crowd_density_evaluation/plots"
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

    actual = np.array([
        item["actual_count"] for item in records
    ])

    predicted = np.array([
        item["predicted_count"] for item in records
    ])

    upper_limit = max(
        float(actual.max()),
        float(predicted.max())
    )

    plt.figure(figsize=(8, 8))

    plt.scatter(
        actual,
        predicted,
        alpha=0.65,
        s=25
    )

    plt.plot(
        [0, upper_limit],
        [0, upper_limit],
        linestyle="--",
        label="Ideal prediction"
    )

    plt.xlabel("Actual People Count")
    plt.ylabel("Predicted People Count")
    plt.title(f"Actual vs Predicted Crowd Counts: {part}")

    plt.xlim(0, upper_limit * 1.05)
    plt.ylim(0, upper_limit * 1.05)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{part}_scatter.png"

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("Saved:", output_path)


print("\nSUCCESS: Evaluation plots generated.")
