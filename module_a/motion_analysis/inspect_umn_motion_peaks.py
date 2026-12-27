
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"

CSV_PATH = ROOT / "runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv"

OUTPUT_DIR = ROOT / "runs/module_a/optical_flow_inspection"


def read_top_intervals(top_n=8):

    with open(CSV_PATH, "r", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    records.sort(
        key=lambda item: float(item["mean_motion"]),
        reverse=True
    )

    selected = records[:top_n]

    # Arrange selected intervals chronologically.
    selected.sort(
        key=lambda item: float(item["start_seconds"])
    )

    return selected


def extract_frame(capture, seconds, fps):

    frame_number = int(round(seconds * fps))

    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = capture.read()

    if not success:
        return None

    return frame


def resize_frame(frame, width=320, height=240):

    return cv2.resize(frame, (width, height))


def add_label(frame, text):

    result = frame.copy()

    cv2.rectangle(
        result,
        (0, 0),
        (result.shape[1], 48),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        result,
        text,
        (7, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1
    )

    return result


def main():

    intervals = read_top_intervals(top_n=8)

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    fps = capture.get(cv2.CAP_PROP_FPS)

    rows = []

    print("\nTOP MOTION PEAK INSPECTION")
    print("=" * 60)

    for item in intervals:

        start = float(item["start_seconds"])
        end = float(item["end_seconds"])
        midpoint = (start + end) / 2

        scenario = int(item["scenario_id"])
        mean = float(item["mean_motion"])
        p95 = float(item["p95_motion"])
        moving = float(item["moving_pixel_percentage"])

        print(
            f"Scenario {scenario} | "
            f"{start:.2f}-{end:.2f}s | "
            f"Mean={mean:.4f} | "
            f"P95={p95:.4f} | "
            f"Moving={moving:.2f}%"
        )

        timestamps = [
            ("START", start),
            ("MIDDLE", midpoint),
            ("END", end)
        ]

        frames = []

        for label, timestamp in timestamps:

            frame = extract_frame(
                capture,
                timestamp,
                fps
            )

            if frame is None:
                continue

            frame = resize_frame(frame)

            frame = add_label(
                frame,
                f"{label} | {timestamp:.2f}s"
            )

            frames.append(frame)

        if len(frames) != 3:
            continue

        # Add one information panel for each interval.
        info = np.zeros(
            (70, 960, 3),
            dtype=np.uint8
        )

        description = (
            f"Scenario {scenario} | "
            f"{start:.2f}-{end:.2f}s | "
            f"Mean: {mean:.3f} | "
            f"P95: {p95:.3f} | "
            f"Moving pixels: {moving:.2f}%"
        )

        cv2.putText(
            info,
            description,
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        row = np.hstack(frames)

        rows.append(
            np.vstack([info, row])
        )

    capture.release()

    if not rows:
        raise RuntimeError("No frames were extracted.")

    sheet = np.vstack(rows)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "top_motion_peak_inspection.jpg"
    )

    cv2.imwrite(str(output_path), sheet)

    print("\nSaved:", output_path)
    print("Intervals inspected:", len(rows))
    print("\nSUCCESS")


if __name__ == "__main__":
    main()
