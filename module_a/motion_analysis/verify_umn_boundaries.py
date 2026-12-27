
import cv2
import csv
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = (
    ROOT_DIR / "data" / "raw" / "UMN" / "Crowd-Activity-All.avi"
)

CSV_PATH = (
    ROOT_DIR
    / "runs"
    / "module_a"
    / "umn_scenarios"
    / "scenario_boundaries.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "runs" / "module_a" / "umn_scenarios"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "boundary_verification.jpg"

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
LABEL_HEIGHT = 35
COLUMNS = 3

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open UMN video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Read the existing manually marked boundaries.
with open(CSV_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    boundaries = list(reader)

if len(boundaries) < 2:
    raise ValueError("At least two boundaries are required.")

contact_rows = []

print("\nBOUNDARY VERIFICATION")
print("=" * 60)

for row in boundaries[1:]:

    scenario_id = int(row["scenario_id"])
    boundary_frame = int(row["start_frame"])

    sample_frames = [
        max(0, boundary_frame - int(fps)),
        boundary_frame,
        min(total_frames - 1, boundary_frame + int(fps))
    ]

    thumbnails = []

    for position, frame_number in enumerate(sample_frames):

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success:
            raise RuntimeError(
                f"Could not read frame {frame_number}"
            )

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        timestamp = frame_number / fps

        labels = ["BEFORE", "BOUNDARY", "AFTER"]
        label = (
            f"Scenario {scenario_id} | {labels[position]} "
            f"| {timestamp:.2f}s"
        )

        canvas = cv2.copyMakeBorder(
            frame,
            0,
            LABEL_HEIGHT,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

        cv2.putText(
            canvas,
            label,
            (5, FRAME_HEIGHT + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1
        )

        thumbnails.append(canvas)

    contact_rows.append(cv2.hconcat(thumbnails))

    print(
        f"Scenario {scenario_id}: "
        f"Boundary frame {boundary_frame}, "
        f"time {boundary_frame / fps:.2f}s"
    )

cap.release()

contact_sheet = cv2.vconcat(contact_rows)

cv2.imwrite(str(OUTPUT_PATH), contact_sheet)

print("\nTransitions inspected:", len(boundaries) - 1)
print("Contact sheet saved:", OUTPUT_PATH)
print("\nSUCCESS: Boundary verification sheet generated.")
