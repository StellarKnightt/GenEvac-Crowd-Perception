
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    ROOT
    / "runs"
    / "module_a"
    / "optical_flow_inspection"
    / "umn_optical_flow_metrics.csv"
)

OUTPUT_DIR = (
    ROOT
    / "runs"
    / "module_a"
    / "optical_flow_inspection"
    / "plots"
)


def load_metrics():

    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The optical-flow CSV is empty.")

    numeric_fields = [
        "scenario_id",
        "start_seconds",
        "end_seconds",
        "mean_motion",
        "median_motion",
        "p95_motion",
        "moving_pixel_percentage",
        "directional_consistency"
    ]

    for row in rows:
        for field in numeric_fields:
            row[field] = float(row[field])

    return rows


def plot_scenario(scenario_id, records):

    records = sorted(
        records,
        key=lambda item: item["start_seconds"]
    )

    times = [
        (item["start_seconds"] + item["end_seconds"]) / 2
        for item in records
    ]

    mean_motion = [
        item["mean_motion"] for item in records
    ]

    p95_motion = [
        item["p95_motion"] for item in records
    ]

    moving_pixels = [
        item["moving_pixel_percentage"] for item in records
    ]

    dir_consistency = [
        item["directional_consistency"] for item in records
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 11),
        sharex=True
    )

    axes[0].plot(times, mean_motion, marker="o", markersize=3)
    axes[0].set_ylabel("Mean Motion")
    axes[0].set_title("Average Optical-Flow Magnitude")

    axes[1].plot(times, p95_motion, marker="o", markersize=3)
    axes[1].set_ylabel("P95 Motion")
    axes[1].set_title("95th Percentile Motion Magnitude")

    axes[2].plot(times, moving_pixels, marker="o", markersize=3)
    axes[2].set_ylabel("Moving Pixels (%)")
    axes[2].set_title("Percentage of Moving Pixels")

    axes[3].plot(times, dir_consistency, marker="o", markersize=3)
    axes[3].set_ylabel("Dir. Consistency")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_xlabel("Video Time (seconds)")
    axes[3].set_title("Directional Consistency (0 = Dispersed, 1 = Unidirectional)")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"UMN Optical-Flow Analysis: Scenario {scenario_id:02d}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / f"scenario_{scenario_id:02d}_metrics.png"
    )

    plt.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


def plot_all_scenarios(rows):

    rows = sorted(
        rows,
        key=lambda item: item["start_seconds"]
    )

    times = [
        (item["start_seconds"] + item["end_seconds"]) / 2
        for item in rows
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16, 12),
        sharex=True
    )

    axes[0].plot(times, [
        item["mean_motion"] for item in rows
    ], marker=".", markersize=4)

    axes[0].set_ylabel("Mean Motion")
    axes[0].set_title("Average Optical-Flow Magnitude")

    axes[1].plot(times, [
        item["p95_motion"] for item in rows
    ], marker=".", markersize=4)

    axes[1].set_ylabel("P95 Motion")
    axes[1].set_title("95th Percentile Motion Magnitude")

    axes[2].plot(times, [
        item["moving_pixel_percentage"] for item in rows
    ], marker=".", markersize=4)

    axes[2].set_ylabel("Moving Pixels (%)")
    axes[2].set_title("Percentage of Moving Pixels")

    axes[3].plot(times, [
        item["directional_consistency"] for item in rows
    ], marker=".", markersize=4)

    axes[3].set_ylabel("Dir. Consistency")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_xlabel("Video Time (seconds)")
    axes[3].set_title("Directional Consistency (0 = Dispersed, 1 = Unidirectional)")

    # Mark scenario boundaries.
    scenario_starts = {}

    for item in rows:
        scenario_id = int(item["scenario_id"])

        if scenario_id not in scenario_starts:
            scenario_starts[scenario_id] = item["start_seconds"]

    for ax in axes:

        for scenario_id, start_time in scenario_starts.items():

            ax.axvline(
                start_time,
                linestyle="--",
                alpha=0.25
            )

        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "UMN Crowd Activity: Optical-Flow Overview",
        fontsize=15
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "all_scenarios_overview.png"

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = load_metrics()

    scenario_ids = sorted({
        int(item["scenario_id"])
        for item in rows
    })

    print("OPTICAL-FLOW METRIC VISUALIZATION")
    print("=" * 50)
    print("Measurement intervals:", len(rows))
    print("Scenarios:", len(scenario_ids))

    for scenario_id in scenario_ids:

        records = [
            item for item in rows
            if int(item["scenario_id"]) == scenario_id
        ]

        plot_scenario(scenario_id, records)

    plot_all_scenarios(rows)

    print("\nSUCCESS: All optical-flow graphs generated.")


if __name__ == "__main__":
    main()
