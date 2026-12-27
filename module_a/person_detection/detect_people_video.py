
from pathlib import Path
import cv2
import json
from ultralytics import YOLO

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = (
    ROOT / "data" / "raw" / "sample_videos" / "people-1.mp4"
)

OUTPUT_DIR = (
    ROOT / "runs" / "detect" / "module_a" / "model_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Both models to be compared
MODEL_CONFIGS = [
    {
        "key": "pretrained",
        "label": "Pretrained YOLOv8n",
        "weights": ROOT / "yolov8n.pt",
        "output": OUTPUT_DIR / "pretrained_people_street.mp4"
    },
    {
        "key": "fine_tuned",
        "label": "Fine-tuned YOLOv8n",
        "weights": (
            ROOT / "runs" / "detect" /
            "crowdhuman_finetune" / "weights" / "best.pt"
        ),
        "output": OUTPUT_DIR / "finetuned_people_street.mp4"
    }
]

# Identical detection settings for both models
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
MAX_DETECTIONS = 500
DEVICE = 0


# --------------------------------------------------
# VIDEO DETECTION FUNCTION
# --------------------------------------------------

def run_detection(model_config):

    model_name = model_config["label"]
    model_path = model_config["weights"]
    output_path = model_config["output"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}"
        )

    print("\n" + "=" * 55)
    print(f"STARTING: {model_name}")
    print("=" * 55)

    # Load model
    model = YOLO(str(model_path))

    # Open video
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {VIDEO_PATH}"
        )

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    output_fps = fps if fps > 0 else 25

    # Create output video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        output_fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot create output video: {output_path}"
        )

    print(f"Video resolution: {width}x{height}")
    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")

    frame_number = 0
    total_detections = 0
    max_people = 0

    frame_results = []

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # Detect only people (class 0)
            results = model.predict(
                source=frame,
                classes=[0],
                conf=CONFIDENCE_THRESHOLD,
                imgsz=IMAGE_SIZE,
                max_det=MAX_DETECTIONS,
                device=DEVICE,
                verbose=False
            )

            result = results[0]

            person_count = len(result.boxes)

            frame_detections = []

            # Collect bounding boxes and confidence scores
            for index, box in enumerate(
                result.boxes, start=1
            ):

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                frame_detections.append({
                    "person_id": index,
                    "confidence": round(confidence, 4),
                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2)
                    ]
                })

            # Store frame-level results
            frame_results.append({
                "frame_number": frame_number,
                "people_count": person_count,
                "detections": frame_detections
            })

            total_detections += person_count
            max_people = max(max_people, person_count)

            # Draw detection boxes
            annotated_frame = result.plot()

            # Display model name and people count
            cv2.putText(
                annotated_frame,
                f"{model_name} | People: {person_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            writer.write(annotated_frame)

            # Display progress
            if frame_number % 100 == 0:
                print(
                    f"Processed {frame_number}/{total_frames} "
                    f"frames | People detected: {person_count}"
                )

    finally:

        cap.release()
        writer.release()

    if frame_number == 0:
        raise RuntimeError("No frames were processed.")

    # Calculate summary statistics
    average_people = total_detections / frame_number

    model_results = {
        "model": model_name,
        "weights": str(model_path.relative_to(ROOT)),
        "output_video": str(output_path.relative_to(ROOT)),
        "total_frames_processed": frame_number,
        "total_detections": total_detections,
        "maximum_people_in_frame": max_people,
        "average_people_per_frame": round(
            average_people, 2
        ),
        "frame_results": frame_results
    }

    print("\nMODEL RESULTS")
    print("-" * 40)
    print(f"Frames processed: {frame_number}")
    print(f"Total detections: {total_detections}")
    print(f"Maximum people in a frame: {max_people}")
    print(
        f"Average people per frame: {average_people:.2f}"
    )
    print(f"Output video: {output_path}")

    return model_results


# --------------------------------------------------
# MAIN COMPARISON
# --------------------------------------------------

def main():

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Input video not found: {VIDEO_PATH}"
        )

    comparison_results = {}

    for model_config in MODEL_CONFIGS:

        results = run_detection(model_config)

        comparison_results[model_config["key"]] = results

    # Calculate differences between the two models
    pretrained = comparison_results["pretrained"]
    fine_tuned = comparison_results["fine_tuned"]

    comparison_summary = {
        "average_detection_difference": round(
            fine_tuned["average_people_per_frame"]
            - pretrained["average_people_per_frame"],
            2
        ),
        "maximum_detection_difference": (
            fine_tuned["maximum_people_in_frame"]
            - pretrained["maximum_people_in_frame"]
        )
    }

    # Save complete comparison report
    json_data = {
        "video": str(VIDEO_PATH.relative_to(ROOT)),
        "detection_settings": {
            "image_size": IMAGE_SIZE,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "maximum_detections": MAX_DETECTIONS,
            "device": DEVICE,
            "class": "person"
        },
        "models": comparison_results,
        "comparison_summary": comparison_summary
    }

    json_path = OUTPUT_DIR / "comparison_results.json"

    with open(json_path, "w") as json_file:
        json.dump(json_data, json_file, indent=4)

    # Print final comparison
    print("\n" + "=" * 55)
    print("FINAL MODEL COMPARISON")
    print("=" * 55)

    print(
        f"{'Metric':<30}"
        f"{'Pretrained':>12}"
        f"{'Fine-tuned':>12}"
    )

    print("-" * 55)

    print(
        f"{'Average people/frame':<30}"
        f"{pretrained['average_people_per_frame']:>12.2f}"
        f"{fine_tuned['average_people_per_frame']:>12.2f}"
    )

    print(
        f"{'Maximum people/frame':<30}"
        f"{pretrained['maximum_people_in_frame']:>12}"
        f"{fine_tuned['maximum_people_in_frame']:>12}"
    )

    print(
        f"{'Total detections':<30}"
        f"{pretrained['total_detections']:>12}"
        f"{fine_tuned['total_detections']:>12}"
    )

    print("\nComparison report saved to:")
    print(json_path)

    print("\nMODEL COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
