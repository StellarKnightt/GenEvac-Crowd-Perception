
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"

MANIFEST_PATH = (
    ROOT / "runs/module_a/umn_scenarios/scenario_manifest.csv"
)

OUTPUT_DIR = (
    ROOT / "runs/module_a/optical_flow_inspection"
)

CSV_PATH = OUTPUT_DIR / "umn_optical_flow_metrics.csv"


def calculate_optical_flow(previous, current):

    previous_gray = cv2.cvtColor(
        previous, cv2.COLOR_BGR2GRAY
    )

    current_gray = cv2.cvtColor(
        current, cv2.COLOR_BGR2GRAY
    )

    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1]
    )

    return magnitude, angle

def calculate_directional_consistency(
    magnitude,
    angle,
    motion_threshold
):
    """
    Measure how consistently moving pixels share
    a common optical-flow direction.

    Returns a value between 0 and 1.
    """

    moving_mask = magnitude > motion_threshold

    if not np.any(moving_mask):
        return 0.0

    moving_magnitudes = magnitude[moving_mask]
    moving_angles = angle[moving_mask]

    # Convert polar optical flow into horizontal
    # and vertical vector components.
    flow_x = (
        moving_magnitudes * np.cos(moving_angles)
    )

    flow_y = (
        moving_magnitudes * np.sin(moving_angles)
    )

    mean_flow_x = np.mean(flow_x)
    mean_flow_y = np.mean(flow_y)

    mean_magnitude = np.mean(moving_magnitudes)

    if mean_magnitude <= 1e-8:
        return 0.0

    consistency = (
        np.sqrt(mean_flow_x ** 2 + mean_flow_y ** 2)
        / mean_magnitude
    )

    return float(np.clip(consistency, 0.0, 1.0))

def create_flow_visualization(magnitude, angle):

    hsv = np.zeros(
        (*magnitude.shape, 3),
        dtype=np.uint8
    )

    hsv[..., 0] = (
        angle * 180 / np.pi / 2
    ).astype(np.uint8)

    hsv[..., 1] = 255

    scale = np.percentile(magnitude, 99)

    if scale > 0:
        normalized = np.clip(
            magnitude / scale, 0, 1
        )
    else:
        normalized = np.zeros_like(magnitude)

    hsv[..., 2] = (
        normalized * 255
    ).astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )


def create_contact_sheet(samples):

    columns = 2
    rows = (len(samples) + columns - 1) // columns

    height, width = samples[0].shape[:2]

    sheet = np.zeros(
        (rows * height, columns * width, 3),
        dtype=np.uint8
    )

    for index, sample in enumerate(samples):

        row = index // columns
        column = index % columns

        sheet[
            row * height:(row + 1) * height,
            column * width:(column + 1) * width
        ] = sample

    return sheet


def process_scenario(
    scenario,
    fps,
    interval,
    motion_threshold
):

    scenario_id = int(scenario["scenario_id"])

    start_frame = int(scenario["start_frame"])
    end_frame = int(scenario["end_frame"])

    frame_step = max(
        1, int(round(interval * fps))
    )

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        start_frame
    )

    success, previous = capture.read()

    if not success:
        capture.release()
        raise RuntimeError(
            f"Could not read scenario {scenario_id}."
        )

    interval_means = []
    interval_medians = []
    interval_p95 = []
    moving_percentages = []
    interval_directional_consistency = []

    samples = []
    rows = []

    current_frame = start_frame

    print(
        f"\nSCENARIO {scenario_id:02d} "
        f"| Frames {start_frame}-{end_frame}"
    )

    while current_frame < end_frame:

        success, current = capture.read()

        if not success:
            break

        current_frame += 1

        magnitude, angle = calculate_optical_flow(
            previous,
            current
        )

        interval_means.append(
            float(np.mean(magnitude))
        )

        interval_medians.append(
            float(np.median(magnitude))
        )

        interval_p95.append(
            float(np.percentile(magnitude, 95))
        )

        moving_percentage = (
            np.count_nonzero(
                magnitude > motion_threshold
            )
            / magnitude.size
        ) * 100
        
        directional_consistency = calculate_directional_consistency(
            magnitude,
            angle,
            motion_threshold
        )

        interval_directional_consistency.append(
            directional_consistency
        )

        moving_percentages.append(
            float(moving_percentage)
        )

        frames_in_interval = len(interval_means)

        if (
            frames_in_interval >= frame_step
            or current_frame == end_frame
        ):

            interval_start = (
                current_frame - frames_in_interval + 1
            )

            mean_motion = float(
                np.mean(interval_means)
            )

            median_motion = float(
                np.mean(interval_medians)
            )

            p95_motion = float(
                np.mean(interval_p95)
            )

            moving_pixel_percentage = float(
                np.mean(moving_percentages)
            )
            
            mean_directional_consistency = float(
                np.mean(interval_directional_consistency)
            )

            start_seconds = interval_start / fps
            end_seconds = current_frame / fps

            previous_mean = rows[-1]["mean_motion"] if rows else mean_motion
            mean_motion_delta = mean_motion - previous_mean

            row = {
                "scenario_id": scenario_id,
                "start_frame": interval_start,
                "end_frame": current_frame,
                "start_seconds": round(start_seconds, 3),
                "end_seconds": round(end_seconds, 3),
                "duration_seconds": round(
                    (current_frame - interval_start + 1) / fps,
                    3
                ),
                "mean_motion": mean_motion,
                "mean_motion_delta": mean_motion_delta,
                "median_motion": median_motion,
                "p95_motion": p95_motion,
                "moving_pixel_percentage": (
                    moving_pixel_percentage
                ),
                "directional_consistency": (
                    mean_directional_consistency
                ),
                "motion_threshold_px_per_frame": (
                    motion_threshold
                )
            }

            rows.append(row)

            print(
                f"Frames {interval_start}-{current_frame}: "
                f"Mean={mean_motion:.4f}, "
                f"Delta={mean_motion_delta:+.4f}, "
                f"Median={median_motion:.4f}, "
                f"P95={p95_motion:.4f}, "
                f"Moving pixels={moving_pixel_percentage:.2f}%, "
                f"Direction consistency={mean_directional_consistency:.4f}"
            )

            flow_image = create_flow_visualization(
                magnitude,
                angle
            )

            original_small = cv2.resize(
                current, (320, 240)
            )

            flow_small = cv2.resize(
                flow_image, (320, 240)
            )

            combined = np.hstack([
                original_small,
                flow_small
            ])

            label = (
                f"Frame {current_frame} | "
                f"Mean: {mean_motion:.3f} | "
                f"Moving: {moving_pixel_percentage:.1f}%"
            )

            cv2.putText(
                combined,
                label,
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )

            samples.append(combined)

            interval_means.clear()
            interval_medians.clear()
            interval_p95.clear()
            moving_percentages.clear()
            interval_directional_consistency.clear()

        previous = current

    capture.release()

    if not samples:
        raise RuntimeError(
            f"No optical flow samples for scenario {scenario_id}."
        )

    sheet = create_contact_sheet(samples)

    output_path = (
        OUTPUT_DIR
        / f"scenario_{scenario_id:02d}_optical_flow.jpg"
    )

    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(
            f"Could not save {output_path}"
        )

    print("Visualization saved:", output_path)

    return rows


def main():

    parser = argparse.ArgumentParser(
        description="UMN consecutive-frame optical flow analysis"
    )

    parser.add_argument(
        "--scenario",
        type=int,
        default=None,
        help="Process one scenario. Default: process all 11."
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Reporting interval in seconds."
    )

    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=1.0,
        help="Pixel movement threshold in pixels per frame."
    )

    args = parser.parse_args()

    if args.interval <= 0:
        raise ValueError("Interval must be positive.")

    if args.motion_threshold < 0:
        raise ValueError("Motion threshold cannot be negative.")

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        scenarios = list(csv.DictReader(file))

    if args.scenario is not None:

        selected = [
            item for item in scenarios
            if int(item["scenario_id"]) == args.scenario
        ]

        if not selected:
            raise ValueError("Invalid scenario number.")

        scenarios = selected

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_rows = []

    print("\nUMN OPTICAL FLOW ANALYSIS")
    print("=" * 60)
    print("Scenarios to process:", len(scenarios))
    print("FPS:", fps)
    print("Reporting interval:", args.interval, "seconds")
    print("Motion threshold:", args.motion_threshold)

    for scenario in scenarios:

        rows = process_scenario(
            scenario,
            fps,
            args.interval,
            args.motion_threshold
        )

        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No optical flow measurements generated.")

    fieldnames = list(all_rows[0].keys())

    csv_path = (
        CSV_PATH
        if args.scenario is None
        else OUTPUT_DIR
        / f"scenario_{args.scenario:02d}_optical_flow_metrics.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\nANALYSIS SUMMARY")
    print("=" * 60)
    print("Scenarios processed:", len(scenarios))
    print("Measurement intervals:", len(all_rows))
    print("CSV report:", csv_path)

    print(
        "\nSUCCESS: UMN optical flow analysis completed."
    )


if __name__ == "__main__":
    main()
