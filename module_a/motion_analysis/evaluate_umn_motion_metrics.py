import csv
from pathlib import Path

import cv2
import numpy as np

from visualize_umn_optical_flow import (
    calculate_directional_consistency,
    calculate_optical_flow,
)

ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"
MANIFEST_PATH = ROOT / "runs/module_a/umn_scenarios/scenario_manifest.csv"
METRICS_CSV_PATH = (
    ROOT / "runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv"
)
OUTPUT_DIR = ROOT / "runs/module_a/optical_flow_inspection"

CAMERA_VIEWS = {
    1: "View 1 (Lawn)",
    2: "View 1 (Lawn)",
    3: "View 2 (Hallway)",
    4: "View 2 (Hallway)",
    5: "View 2 (Hallway)",
    6: "View 2 (Hallway)",
    7: "View 2 (Hallway)",
    8: "View 2 (Hallway)",
    9: "View 3 (Plaza)",
    10: "View 3 (Plaza)",
    11: "View 3 (Plaza)",
}


def analyze_existing_csv():
    """Evaluate baseline vs peak intervals and temporal acceleration per scenario."""
    with open(METRICS_CSV_PATH, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    by_scenario = {}
    for row in rows:
        sid = int(row["scenario_id"])
        by_scenario.setdefault(sid, []).append(row)

    print("\nPER-SCENARIO BASELINE VS PEAK & TEMPORAL ACCELERATION")
    print("=" * 95)
    print(
        f"{'Scen':>4} {'View':<16} {'BaseMean':>8} {'PeakMean':>8} {'Ratio':>6} "
        f"{'MaxDelta':>8} {'PeakP95':>8} {'PeakMov%':>8} {'PeakDC':>7}"
    )

    view_stats = {}
    for sid in sorted(by_scenario):
        rs = by_scenario[sid]
        means = [float(r["mean_motion"]) for r in rs]
        # Exclude the final boundary interval when computing baseline median
        # if it's shorter or contains a scene cut, or just use median of all intervals.
        baseline_mean = float(np.median(means))
        peak_row = max(rs, key=lambda r: float(r["mean_motion"]))
        peak_mean = float(peak_row["mean_motion"])
        deltas = [means[i] - means[i - 1] for i in range(1, len(means))]
        max_delta = max(deltas) if deltas else 0.0
        ratio = peak_mean / baseline_mean if baseline_mean > 0 else 0.0
        view = CAMERA_VIEWS[sid]

        print(
            f"{sid:4d} {view:<16} {baseline_mean:8.4f} {peak_mean:8.4f} {ratio:6.2f}x "
            f"{max_delta:+8.4f} {float(peak_row['p95_motion']):8.4f} "
            f"{float(peak_row['moving_pixel_percentage']):8.2f} "
            f"{float(peak_row['directional_consistency']):7.4f}"
        )

        view_stats.setdefault(view, {"base": [], "peak": []})
        view_stats[view]["base"].append(baseline_mean)
        view_stats[view]["peak"].append(peak_mean)

    print("\nCAMERA-VIEW SUMMARY (median baseline vs mean peak):")
    for view, vals in view_stats.items():
        print(
            f"  {view:<16}: baseline_median={np.median(vals['base']):.4f}, "
            f"peak_mean={np.mean(vals['peak']):.4f}"
        )


def threshold_sensitivity_sweep(thresholds=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0)):
    """
    Compare moving_pixel_percentage and directional_consistency across thresholds
    on representative normal vs peak intervals from each camera view.
    """
    sample_windows = [
        ("S01 Normal (Lawn)", 181, 240),
        ("S01 Peak   (Lawn)", 481, 540),
        ("S04 Normal (Hallway)", 2183, 2242),
        ("S04 Peak   (Hallway)", 2603, 2662),
        ("S09 Normal (Plaza)", 5656, 5715),
        ("S09 Peak   (Plaza)", 6137, 6196),
        ("S10 Peak   (Plaza)", 6855, 6914),
    ]

    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    print("\nTHRESHOLD SENSITIVITY SWEEP (moving_pixel_percentage% / dir_consistency)")
    print("=" * 105)
    header = f"{'Window':<22} " + " ".join(f"{t:>12.2f}" for t in thresholds)
    print(header)

    results = []
    for label, start_f, end_f in sample_windows:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_f - 1)
        ok, prev = capture.read()
        if not ok:
            continue

        mags = []
        angs = []
        for _ in range(start_f, end_f + 1):
            ok, curr = capture.read()
            if not ok:
                break
            mag, ang = calculate_optical_flow(prev, curr)
            mags.append(mag)
            angs.append(ang)
            prev = curr

        row_cells = []
        for thr in thresholds:
            mov_pcts = [
                float(np.count_nonzero(m > thr) / m.size * 100.0) for m in mags
            ]
            dcs = [
                calculate_directional_consistency(m, a, thr)
                for m, a in zip(mags, angs)
            ]
            mean_mov = float(np.mean(mov_pcts))
            mean_dc = float(np.mean(dcs))
            row_cells.append(f"{mean_mov:5.1f}%/{mean_dc:.2f}")
            results.append(
                {
                    "window": label,
                    "threshold": thr,
                    "moving_pixel_percentage": round(mean_mov, 4),
                    "directional_consistency": round(mean_dc, 4),
                }
            )
        print(f"{label:<22} " + " ".join(f"{c:>12}" for c in row_cells))

    capture.release()

    out_csv = OUTPUT_DIR / "threshold_sensitivity_comparison.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window",
                "threshold",
                "moving_pixel_percentage",
                "directional_consistency",
            ],
        )
        writer.writeheader()
        writer.writerows(results)
    print("\nSaved threshold comparison CSV:", out_csv)


def main():
    analyze_existing_csv()
    threshold_sensitivity_sweep()


if __name__ == "__main__":
    main()

