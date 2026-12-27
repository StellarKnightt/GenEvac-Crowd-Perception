import csv
from pathlib import Path

import cv2
import numpy as np

from visualize_umn_optical_flow import (
    calculate_directional_consistency,
    calculate_optical_flow,
    create_flow_visualization,
)

ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"
MANIFEST_PATH = ROOT / "runs/module_a/umn_scenarios/scenario_manifest.csv"
METRICS_CSV_PATH = (
    ROOT / "runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv"
)
OUTPUT_DIR = ROOT / "runs/module_a/optical_flow_inspection/temporal_inspection"


def load_peak_intervals_per_scenario():
    """Return the highest mean_motion interval for each scenario."""
    with open(METRICS_CSV_PATH, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    peaks = {}
    for row in rows:
        sid = int(row["scenario_id"])
        if sid not in peaks or float(row["mean_motion"]) > float(
            peaks[sid]["mean_motion"]
        ):
            peaks[sid] = row
    return [peaks[sid] for sid in sorted(peaks)]


def read_frame_pair(capture, frame_idx):
    """Read frame_idx - 1 and frame_idx for consecutive-frame optical flow."""
    prev_idx = max(0, frame_idx - 1)
    capture.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
    ok1, prev_frame = capture.read()
    ok2, curr_frame = capture.read()
    if not ok1 or not ok2:
        return None, None
    return prev_frame, curr_frame


def draw_flow_vectors(frame, prev_frame, step=16, threshold=1.0):
    """Overlay optical-flow arrows on a copy of the frame."""
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    vis = frame.copy()
    h, w = vis.shape[:2]
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            fx, fy = flow[y, x]
            mag = float(np.hypot(fx, fy))
            if mag >= threshold:
                end_pt = (int(round(x + fx * 3.0)), int(round(y + fy * 3.0)))
                cv2.arrowedLine(
                    vis, (x, y), end_pt, (0, 255, 255), 1, tipLength=0.35
                )
    return vis


def inspect_boundaries(capture):
    """Check frame-to-frame mean optical flow across all scenario boundaries."""
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        scenarios = list(csv.DictReader(file))

    print("\nBOUNDARY SCENE-CUT CHECK")
    print("=" * 60)
    for idx in range(len(scenarios) - 1):
        curr_s = scenarios[idx]
        next_s = scenarios[idx + 1]
        end_f = int(curr_s["end_frame"])
        print(
            f"Boundary S{int(curr_s['scenario_id']):02d}->S{int(next_s['scenario_id']):02d} "
            f"(manifest end={end_f}, next start={next_s['start_frame']}):"
        )
        for f in range(max(1, end_f - 2), end_f + 4):
            prev_img, curr_img = read_frame_pair(capture, f)
            if prev_img is None:
                continue
            mag, _ = calculate_optical_flow(prev_img, curr_img)
            print(
                f"  frame {f - 1}->{f}: mean_flow={np.mean(mag):.4f}, "
                f"p95={np.percentile(mag, 95):.4f}"
            )


def build_scenario_peak_sheet(capture, peak_row, fps):
    """Create a before/during/after inspection sheet for one scenario peak."""
    sid = int(peak_row["scenario_id"])
    start_f = int(peak_row["start_frame"])
    end_f = int(peak_row["end_frame"])
    mid_f = (start_f + end_f) // 2
    before_f = max(1, start_f - 30)
    after_f = min(7738, end_f + 30)

    checkpoints = [
        ("BEFORE (-1s)", before_f),
        ("PEAK START", start_f),
        ("PEAK MID", mid_f),
        ("PEAK END", end_f),
        ("AFTER (+1s)", after_f),
    ]

    columns = []
    for tag, f_idx in checkpoints:
        prev_img, curr_img = read_frame_pair(capture, f_idx)
        if prev_img is None:
            continue
        mag, ang = calculate_optical_flow(prev_img, curr_img)
        mean_m = float(np.mean(mag))
        p95_m = float(np.percentile(mag, 95))
        mov_pct = float(np.count_nonzero(mag > 1.0) / mag.size * 100.0)
        dir_cons = calculate_directional_consistency(mag, ang, 1.0)

        vec_vis = draw_flow_vectors(curr_img, prev_img, step=16, threshold=1.0)
        hsv_vis = create_flow_visualization(mag, ang)

        top = cv2.resize(vec_vis, (320, 240))
        bot = cv2.resize(hsv_vis, (320, 240))

        cv2.rectangle(top, (0, 0), (320, 38), (0, 0, 0), -1)
        cv2.putText(
            top,
            f"{tag} | f={f_idx} ({f_idx / fps:.2f}s)",
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            top,
            f"mean={mean_m:.3f} p95={p95_m:.2f} mov={mov_pct:.1f}% dc={dir_cons:.2f}",
            (6, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 255, 180),
            1,
        )
        columns.append(np.vstack([top, bot]))

    grid = np.hstack(columns)
    header = np.zeros((44, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        header,
        f"Scenario {sid:02d} Peak Interval {peak_row['start_seconds']}-{peak_row['end_seconds']}s "
        f"(frames {start_f}-{end_f}) | Interval Mean={float(peak_row['mean_motion']):.4f}, "
        f"P95={float(peak_row['p95_motion']):.4f}, Moving={float(peak_row['moving_pixel_percentage']):.2f}%, "
        f"DirCons={float(peak_row['directional_consistency']):.4f}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
    )
    return np.vstack([header, grid])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    inspect_boundaries(capture)

    peaks = load_peak_intervals_per_scenario()
    print("\nGENERATING TEMPORAL PEAK INSPECTION SHEETS")
    print("=" * 60)
    for peak in peaks:
        sid = int(peak["scenario_id"])
        sheet = build_scenario_peak_sheet(capture, peak, fps)
        out_path = OUTPUT_DIR / f"scenario_{sid:02d}_peak_temporal.jpg"
        cv2.imwrite(str(out_path), sheet)
        print(f"Saved {out_path.name}")

    capture.release()
    print("\nSUCCESS: Temporal inspection completed.")


if __name__ == "__main__":
    main()

