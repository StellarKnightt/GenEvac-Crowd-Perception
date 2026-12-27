
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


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
    / "umn_scene_cuts"
)

MAX_CANDIDATES = 30
MIN_GAP_SECONDS = 2.0


def calculate_histogram(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    histogram = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [32, 32],
        [0, 180, 0, 256]
    )

    cv2.normalize(
        histogram,
        histogram,
        alpha=0,
        beta=1,
        norm_type=cv2.NORM_MINMAX
    )

    return histogram


def detect_candidates(scores, fps):

    # Find local maxima in the histogram difference scores.
    peaks = []

    for index in range(1, len(scores) - 1):

        if (
            scores[index] >= scores[index - 1]
            and scores[index] > scores[index + 1]
        ):
            peaks.append(index)

    # Keep the strongest peaks while avoiding
    # multiple candidates around the same transition.
    minimum_gap = max(
        1,
        int(fps * MIN_GAP_SECONDS)
    )

    peaks.sort(
        key=lambda index: scores[index],
        reverse=True
    )

    selected = []

    for index in peaks:

        if all(
            abs(index - existing) >= minimum_gap
            for existing in selected
        ):
            selected.append(index)

        if len(selected) >= MAX_CANDIDATES:
            break

    return sorted(
        selected,
        key=lambda index: scores[index],
        reverse=True
    )


def main():

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(VIDEO_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print("VIDEO:", VIDEO_PATH)
    print("FPS:", fps)
    print("Total frames:", total_frames)
    print("Duration:", round(total_frames / fps, 2), "seconds")

    scores = [0.0]

    success, previous_frame = capture.read()

    if not success:
        raise RuntimeError("Could not read the first frame.")

    previous_histogram = calculate_histogram(
        previous_frame
    )

    frame_index = 1

    while True:

        success, current_frame = capture.read()

        if not success:
            break

        current_histogram = calculate_histogram(
            current_frame
        )

        difference = cv2.compareHist(
            previous_histogram,
            current_histogram,
            cv2.HISTCMP_BHATTACHARYYA
        )

        scores.append(float(difference))

        previous_histogram = current_histogram
        frame_index += 1

        if frame_index % 1000 == 0:
            print(
                f"Scanned {frame_index}/{total_frames} frames"
            )

    capture.release()

    candidates = detect_candidates(
        scores,
        fps
    )
    
    # Plot histogram differences throughout the video.
    times = [
        index / fps
        for index in range(len(scores))
    ]

    plt.figure(figsize=(16, 5))

    plt.plot(
        times,
        scores,
        linewidth=0.7,
        label="Histogram difference"
    )

    for frame in candidates:

        timestamp = frame / fps

        plt.axvline(
            timestamp,
            color="red",
            alpha=0.35,
            linestyle="--"
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Histogram difference")
    plt.title("UMN Video: Frame-to-Frame Scene Difference")
    plt.grid(alpha=0.3)
    plt.legend()

    graph_path = OUTPUT_DIR / "scene_difference_graph.png"

    plt.savefig(
        graph_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    print("Scene difference graph saved:", graph_path)

    print("\nCANDIDATE SCENE TRANSITIONS")
    print("=" * 55)

    candidate_records = []

    for rank, boundary_frame in enumerate(
        candidates,
        start=1
    ):

        timestamp = boundary_frame / fps
        score = scores[boundary_frame]

        print(
            f"{rank:02d}. Frame {boundary_frame:5d} | "
            f"Time {timestamp:7.2f}s | "
            f"Difference {score:.4f}"
        )

        candidate_records.append({
            "rank": rank,
            "boundary_frame": boundary_frame,
            "time_seconds": round(timestamp, 3),
            "histogram_difference": round(score, 6)
        })

    # Reopen the video to extract frames around each candidate.
    capture = cv2.VideoCapture(str(VIDEO_PATH))

    contact_rows = []

    for record in candidate_records:

        boundary = record["boundary_frame"]

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            boundary - 1
        )

        success_before, before = capture.read()
        success_after, after = capture.read()

        if not success_before or not success_after:
            continue

        before_path = (
            OUTPUT_DIR
            / f"candidate_{record['rank']:02d}_before.jpg"
        )

        after_path = (
            OUTPUT_DIR
            / f"candidate_{record['rank']:02d}_after.jpg"
        )

        cv2.imwrite(str(before_path), before)
        cv2.imwrite(str(after_path), after)

        record["before_image"] = before_path.name
        record["after_image"] = after_path.name

        contact_rows.append((
            record,
            before,
            after
        ))

    capture.release()

    # Save candidate details.
    csv_path = OUTPUT_DIR / "scene_cut_candidates.csv"

    if candidate_records:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(candidate_records[0].keys())
            )

            writer.writeheader()
            writer.writerows(candidate_records)

    # Create a visual comparison of frames
    # immediately before and after each candidate.
    if contact_rows:

        fig, axes = plt.subplots(
            len(contact_rows),
            2,
            figsize=(10, max(3, len(contact_rows) * 2))
        )

        if len(contact_rows) == 1:
            axes = [axes]

        for ax_row, (record, before, after) in zip(
            axes,
            contact_rows
        ):

            before_rgb = cv2.cvtColor(
                before,
                cv2.COLOR_BGR2RGB
            )

            after_rgb = cv2.cvtColor(
                after,
                cv2.COLOR_BGR2RGB
            )

            ax_row[0].imshow(before_rgb)
            ax_row[0].set_title(
                f"Before | Candidate {record['rank']}"
            )
            ax_row[0].axis("off")

            ax_row[1].imshow(after_rgb)
            ax_row[1].set_title(
                f"After | Frame {record['boundary_frame']} "
                f"| {record['time_seconds']}s"
            )
            ax_row[1].axis("off")

        plt.tight_layout()

        contact_path = (
            OUTPUT_DIR / "scene_cut_candidates.png"
        )

        plt.savefig(
            contact_path,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close()

        print("\nContact sheet saved:", contact_path)

    print("CSV saved:", csv_path)

    print("\nSUCCESS: Scene-cut inspection completed.")


if __name__ == "__main__":
    main()
