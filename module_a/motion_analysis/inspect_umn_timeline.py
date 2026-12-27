
import cv2
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = (
    ROOT_DIR
    / "data"
    / "raw"
    / "UMN"
    / "Crowd-Activity-All.avi"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "runs"
    / "module_a"
    / "umn_timeline"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INTERVAL_SECONDS = 5
THUMBNAIL_WIDTH = 240
THUMBNAIL_HEIGHT = 180
COLUMNS = 4

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open UMN video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps

print("FPS:", fps)
print("Total frames:", total_frames)
print("Duration:", round(duration, 2), "seconds")

thumbnails = []

for timestamp in range(0, math.ceil(duration), INTERVAL_SECONDS):

    frame_number = int(timestamp * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    if not success:
        continue

    frame = cv2.resize(
        frame,
        (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)
    )

    # Add a black label area below each frame.
    canvas = cv2.copyMakeBorder(
        frame,
        0,
        30,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    label = (
        f"Time: {timestamp}s | Frame: {frame_number}"
    )

    cv2.putText(
        canvas,
        label,
        (5, THUMBNAIL_HEIGHT + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1
    )

    thumbnails.append(canvas)

cap.release()

rows = math.ceil(len(thumbnails) / COLUMNS)

contact_sheet = cv2.vconcat([
    cv2.hconcat(
        thumbnails[
            row * COLUMNS:
            min((row + 1) * COLUMNS, len(thumbnails))
        ]
        + [
            255 * (0 * thumbnails[0])
            for _ in range(
                COLUMNS - len(
                    thumbnails[
                        row * COLUMNS:
                        min((row + 1) * COLUMNS, len(thumbnails))
                    ]
                )
            )
        ]
    )
    for row in range(rows)
])

output_path = OUTPUT_DIR / "umn_full_timeline.jpg"

cv2.imwrite(str(output_path), contact_sheet)

print("\nFrames sampled:", len(thumbnails))
print("Contact sheet saved:", output_path)
print("\nSUCCESS: Timeline inspection completed.")
