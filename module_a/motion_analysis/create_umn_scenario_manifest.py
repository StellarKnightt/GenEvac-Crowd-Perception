
import csv
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"

BOUNDARY_PATH = (
    ROOT
    / "runs/module_a/umn_scenarios/scenario_boundaries.csv"
)

OUTPUT_PATH = (
    ROOT
    / "runs/module_a/umn_scenarios/scenario_manifest.csv"
)


def main():

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    capture.release()

    with open(
        BOUNDARY_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:
        boundaries = list(csv.DictReader(file))

    if not boundaries:
        raise RuntimeError("No scenario boundaries found.")

    manifest = []

    for index, boundary in enumerate(boundaries):

        start_frame = int(boundary["start_frame"])

        if index + 1 < len(boundaries):
            next_start = int(
                boundaries[index + 1]["start_frame"]
            )
            end_frame = next_start - 1
        else:
            end_frame = total_frames - 1

        if start_frame > end_frame:
            raise ValueError(
                f"Invalid frame range for scenario {index + 1}"
            )

        start_time = start_frame / fps
        end_time = (end_frame + 1) / fps
        duration = (end_frame - start_frame + 1) / fps

        manifest.append({
            "scenario_id": int(boundary["scenario_id"]),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_seconds": round(start_time, 3),
            "end_seconds": round(end_time, 3),
            "duration_seconds": round(duration, 3),
            "total_frames": end_frame - start_frame + 1
        })

    fieldnames = list(manifest[0].keys())

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(manifest)

    print("\nUMN SCENARIO MANIFEST")
    print("=" * 55)

    for scenario in manifest:
        print(
            f"Scenario {scenario['scenario_id']:02d}: "
            f"Frames {scenario['start_frame']} - "
            f"{scenario['end_frame']} | "
            f"Duration: {scenario['duration_seconds']}s"
        )

    print("\nTotal scenarios:", len(manifest))
    print("Total video frames:", total_frames)
    print("FPS:", fps)
    print("Saved:", OUTPUT_PATH)

    print("\nSUCCESS: Scenario manifest generated.")


if __name__ == "__main__":
    main()
