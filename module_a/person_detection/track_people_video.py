from pathlib import Path
import cv2
from ultralytics import YOLO

# Project paths
ROOT = Path.cwd()

MODEL_PATH = ROOT / "yolov8n.pt"
VIDEO_PATH = ROOT / "data" / "raw" / "sample_videos" / "people-1.mp4"

OUTPUT_DIR = ROOT / "runs" / "detect" / "module_a"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "people_tracked.mp4"

# Load YOLOv8 model
model = YOLO(str(MODEL_PATH))

# Open input video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

# Video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Configure output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    fourcc,
    fps if fps > 0 else 25,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video.")

print("\nPERSON TRACKING STARTED")
print("-" * 40)
print(f"Resolution: {width}x{height}")
print(f"FPS: {fps:.2f}")
print(f"Total frames: {total_frames}")

frame_number = 0
max_people = 0
all_track_ids = set()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # Detect and track only people
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.25,
        verbose=False
    )

    result = results[0]

    person_count = len(result.boxes)
    max_people = max(max_people, person_count)

    # Collect tracking IDs
    if result.boxes.id is not None:

        track_ids = result.boxes.id.int().cpu().tolist()
        all_track_ids.update(track_ids)

    # Draw bounding boxes and tracking IDs
    annotated_frame = result.plot()

    cv2.putText(
        annotated_frame,
        f"People: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    writer.write(annotated_frame)

    if frame_number % 100 == 0:
        print(
            f"Processed {frame_number}/{total_frames} frames | "
            f"People: {person_count} | "
            f"Unique track IDs: {len(all_track_ids)}"
        )

# Release resources
cap.release()
writer.release()

print("\nPERSON TRACKING COMPLETED")
print("-" * 40)
print(f"Frames processed: {frame_number}")
print(f"Maximum people in one frame: {max_people}")
print(f"Unique track IDs observed: {len(all_track_ids)}")
print(f"Output video: {OUTPUT_PATH}")
