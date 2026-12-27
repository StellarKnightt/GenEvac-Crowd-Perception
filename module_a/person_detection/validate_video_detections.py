
from pathlib import Path
import json

ROOT = Path.cwd()

JSON_PATH = (
    ROOT / "runs" / "detect" / "module_a"
    / "video_detection_results.json"
)

if not JSON_PATH.exists():
    raise FileNotFoundError(f"JSON file not found: {JSON_PATH}")

with open(JSON_PATH, "r") as file:
    data = json.load(file)

frames = data["frame_results"]

# Check frame count
assert len(frames) == data["total_frames_processed"], \
    "Frame count mismatch!"

# Check sequential frame numbering
for expected_number, frame in enumerate(frames, start=1):
    assert frame["frame_number"] == expected_number, \
        f"Incorrect frame number: {expected_number}"

# Check people count against detection entries
for frame in frames:
    actual_count = len(frame["detections"])
    assert frame["people_count"] == actual_count, \
        f"Detection count mismatch in frame {frame['frame_number']}"

# Recalculate statistics
counts = [frame["people_count"] for frame in frames]

actual_max = max(counts, default=0)
actual_average = round(sum(counts) / len(counts), 2) if counts else 0

assert actual_max == data["maximum_people_in_frame"], \
    "Maximum people count mismatch!"

assert actual_average == data["average_people_per_frame"], \
    "Average people count mismatch!"

print("\nJSON VALIDATION SUCCESSFUL")
print("-" * 40)
print(f"Frames verified: {len(frames)}")
print(f"Maximum people: {actual_max}")
print(f"Average people per frame: {actual_average:.2f}")
print("All frame-wise detection counts are consistent.")
