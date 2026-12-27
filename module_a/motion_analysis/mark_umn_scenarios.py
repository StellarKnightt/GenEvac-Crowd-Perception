
import cv2
import csv
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = (
    ROOT_DIR / "data" / "raw" / "UMN" / "Crowd-Activity-All.avi"
)

OUTPUT_DIR = ROOT_DIR / "runs" / "module_a" / "umn_scenarios"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "scenario_boundaries.csv"

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open UMN video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

current_frame = 0
playing = False

# Frame 0 is always the beginning of the first scenario.
boundaries = [0]


def show_frame(frame_number):

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if not success:
        return False

    timestamp = frame_number / fps

    info = (
        f"Frame: {frame_number} | "
        f"Time: {timestamp:.2f}s"
    )

    cv2.putText(
        frame,
        info,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "SPACE: Play/Pause | A/D: 1 sec | "
        "J/L: 5 sec | B: Mark | U: Undo | Q: Save",
        (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.imshow("UMN Scenario Boundary Inspector", frame)

    return True


print("\nUMN SCENARIO BOUNDARY INSPECTOR")
print("=" * 50)
print("SPACE : Play / Pause")
print("A / D : Move backward / forward by 1 second")
print("J / L : Move backward / forward by 5 seconds")
print("B     : Mark current frame as a new scenario")
print("U     : Undo the last marked boundary")
print("Q     : Save boundaries and exit")
print("\nStart by inspecting the video chronologically.")

while True:

    if playing:
        current_frame += 1

        if current_frame >= total_frames:
            current_frame = total_frames - 1
            playing = False

    show_frame(current_frame)

    key = cv2.waitKey(30 if playing else 0) & 0xFF

    if key == ord("q"):
        break

    elif key == ord(" "):
        playing = not playing

    elif key == ord("a"):
        playing = False
        current_frame = max(0, current_frame - int(fps))

    elif key == ord("d"):
        playing = False
        current_frame = min(
            total_frames - 1,
            current_frame + int(fps)
        )

    elif key == ord("j"):
        playing = False
        current_frame = max(
            0,
            current_frame - int(5 * fps)
        )

    elif key == ord("l"):
        playing = False
        current_frame = min(
            total_frames - 1,
            current_frame + int(5 * fps)
        )

    elif key == ord("b"):

        if current_frame not in boundaries:

            boundaries.append(current_frame)
            boundaries.sort()

            print(
                f"Marked boundary: Frame {current_frame} | "
                f"Time {current_frame / fps:.2f}s"
            )

    elif key == ord("u"):

        if len(boundaries) > 1:
            removed = boundaries.pop()

            print(
                f"Removed boundary: Frame {removed} | "
                f"Time {removed / fps:.2f}s"
            )

    current_frame = max(
        0,
        min(current_frame, total_frames - 1)
    )

cap.release()
cv2.destroyAllWindows()

# Save marked scenario start positions.
with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "scenario_id",
        "start_frame",
        "start_seconds"
    ])

    for index, frame_number in enumerate(boundaries, start=1):

        writer.writerow([
            index,
            frame_number,
            round(frame_number / fps, 3)
        ])

print("\nBOUNDARIES SAVED")
print("=" * 50)

for index, frame_number in enumerate(boundaries, start=1):

    print(
        f"Scenario {index}: "
        f"Frame {frame_number}, "
        f"Time {frame_number / fps:.2f}s"
    )

print("\nCSV:", CSV_PATH)
