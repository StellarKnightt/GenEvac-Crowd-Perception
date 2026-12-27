"""Inspect and mask the UMN top-left 'Abnormal Crowd Activity' banner.

Also records weak dataset reference markers (banner presence per 0.5-second
window) into a separate CSV file. These markers are strictly for weak
evaluation reference and must NEVER be used as model input features.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"
MANIFEST_PATH = ROOT / "runs/module_a/umn_scenarios/scenario_manifest.csv"
OUTPUT_DIR = ROOT / "runs/module_a/temporal_analysis"

# Conservative bounding box (x1, y1, x2, y2) covering the top-left banner
# across all 320x240 UMN camera views.
BANNER_BOX = (0, 0, 175, 34)
WINDOW_FRAMES = 15  # 0.5 seconds at 30 FPS


def mask_banner(frame, box=BANNER_BOX):
    """Return a copy of frame with the top-left banner region zeroed out."""
    masked = frame.copy()
    x1, y1, x2, y2 = box
    masked[y1:y2, x1:x2] = 0
    return masked


def detect_banner_in_frame(frame, box=BANNER_BOX):
    """Detect whether the red/white 'Abnormal Crowd Activity' banner is present.

    In the UMN video, the banner renders red text on a white/light rectangle
    in the top-left corner (even in the grayscale hallway view, the overlaid
    banner is RGB red+white).
    """
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    red_text = (r > 170) & (g < 80) & (b < 80)
    return int(np.count_nonzero(red_text)) >= 25


def measure_banner_bounds(capture):
    """Find the tightest bounding box of red banner pixels across sample frames."""
    sample_frames = [540, 1320, 1815, 2632, 3200, 3960, 4800, 5450, 6166, 6880, 7680]
    min_x, min_y = 9999, 9999
    max_x, max_y = -1, -1
    detected_count = 0

    for fidx in sample_frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = capture.read()
        if not ok:
            continue
        roi = frame[0:60, 0:220]
        b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        red_mask = (r > 170) & (g < 80) & (b < 80)
        ys, xs = np.where(red_mask)
        if len(xs) >= 20:
            detected_count += 1
            min_x = min(min_x, int(xs.min()))
            max_x = max(max_x, int(xs.max()))
            min_y = min(min_y, int(ys.min()))
            max_y = max(max_y, int(ys.max()))

    print(
        f"Banner red-pixel bounds across {detected_count}/{len(sample_frames)} "
        f"abnormal sample frames: x=[{min_x}, {max_x}], y=[{min_y}, {max_y}]"
    )
    print(f"Configured mask box (with padding): {BANNER_BOX}")


def generate_verification_sheet(capture):
    """Create side-by-side original vs masked visual verification across all 3 views."""
    check_frames = [
        ("View 1 (Lawn) - Abnormal f=540", 540),
        ("View 2 (Hallway) - Abnormal f=2632", 2632),
        ("View 3 (Plaza) - Abnormal f=6196", 6196),
        ("View 1 (Lawn) - Normal f=200", 200),
    ]
    rows = []
    for label, fidx in check_frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = capture.read()
        if not ok:
            continue
        masked = mask_banner(frame)
        has_banner = detect_banner_in_frame(frame)
        orig_disp = frame.copy()
        mask_disp = masked.copy()
        x1, y1, x2, y2 = BANNER_BOX
        cv2.rectangle(orig_disp, (x1, y1), (x2, y2), (0, 255, 0), 1)

        pair = np.hstack([orig_disp, mask_disp])
        header = np.zeros((26, pair.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            header,
            f"{label} | banner_detected={has_banner} | green=mask_box",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
        )
        rows.append(np.vstack([header, pair]))

    sheet = np.vstack(rows)
    out_path = OUTPUT_DIR / "overlay_mask_verification.jpg"
    cv2.imwrite(str(out_path), sheet)
    print("Saved overlay verification sheet:", out_path)


def extract_weak_reference_markers(capture, fps):
    """Record weak banner-presence markers per 0.5-second window across all 11 scenarios."""
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        scenarios = list(csv.DictReader(file))

    markers = []
    for scenario in scenarios:
        sid = int(scenario["scenario_id"])
        s_start = int(scenario["start_frame"])
        s_end = int(scenario["end_frame"])

        capture.set(cv2.CAP_PROP_POS_FRAMES, s_start)
        ok, _ = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read scenario {sid} start frame {s_start}")

        # Align identically to 15-frame flow windows: pairs start at s_start+1 .. s_end
        available_frames = s_end - s_start
        num_windows = available_frames // WINDOW_FRAMES

        banner_flags = []
        for _ in range(num_windows * WINDOW_FRAMES):
            ok, frame = capture.read()
            if not ok:
                break
            banner_flags.append(detect_banner_in_frame(frame))

        for w_idx in range(num_windows):
            w_slice = banner_flags[w_idx * WINDOW_FRAMES : (w_idx + 1) * WINDOW_FRAMES]
            w_start = s_start + 1 + w_idx * WINDOW_FRAMES
            w_end = w_start + WINDOW_FRAMES - 1
            banner_count = sum(w_slice)
            weak_label = 1 if banner_count >= (WINDOW_FRAMES // 2 + 1) else 0
            markers.append(
                {
                    "scenario_id": sid,
                    "window_idx": w_idx,
                    "start_frame": w_start,
                    "end_frame": w_end,
                    "start_seconds": round(w_start / fps, 3),
                    "end_seconds": round(w_end / fps, 3),
                    "banner_frames_in_window": banner_count,
                    "weak_banner_label": weak_label,
                }
            )

    out_csv = OUTPUT_DIR / "umn_weak_reference_markers.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(markers[0].keys()))
        writer.writeheader()
        writer.writerows(markers)

    total_pos = sum(m["weak_banner_label"] for m in markers)
    print(
        f"Saved weak reference markers: {out_csv} "
        f"({len(markers)} windows, {total_pos} banner-present, {len(markers) - total_pos} banner-absent)"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")
    fps = capture.get(cv2.CAP_PROP_FPS)

    measure_banner_bounds(capture)
    generate_verification_sheet(capture)
    extract_weak_reference_markers(capture, fps)
    capture.release()


if __name__ == "__main__":
    main()
