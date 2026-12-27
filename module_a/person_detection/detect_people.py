from pathlib import Path
from ultralytics import YOLO
import json

# Project paths
ROOT = Path.cwd()
MODEL_PATH = ROOT / "yolov8n.pt"
IMAGE_PATH = ROOT / "data" / "test" / "images" / "bus.jpg"

OUTPUT_DIR = ROOT / "runs" / "detect" / "module_a"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
JSON_PATH = OUTPUT_DIR / "detection_results.json"

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Test image not found: {IMAGE_PATH}")
    
# Load pretrained YOLOv8 model
model = YOLO(str(MODEL_PATH))

# Detect only people (COCO class 0)
results = model.predict(
    source=str(IMAGE_PATH),
    classes=[0],
    conf=0.25,
    save=False,
    verbose=False
)

result = results[0]

# Display detection information
person_count = len(result.boxes)
detections = []

print("\nPERSON DETECTION RESULTS")
print("-" * 35)
print(f"Total people detected: {person_count}")

for index, box in enumerate(result.boxes, start=1):
    confidence = float(box.conf[0])
    coordinates = box.xyxy[0].tolist()

    detections.append({
    "person_id": index,
    "confidence": round(confidence, 4),
    "bbox": [round(coord, 2) for coord in coordinates]
    })

    print(f"\nPerson {index}")
    print(f"Confidence: {confidence:.2f}")
    print(f"Bounding box: {coordinates}")

json_data = {
    "image": IMAGE_PATH.name,
    "total_people": person_count,
    "detections": detections
}

with open(JSON_PATH, "w") as json_file:
    json.dump(json_data, json_file, indent=4)

print(f"\nJSON results saved: {JSON_PATH}")

# Save annotated image
output_path = OUTPUT_DIR / "detected_people.jpg"
result.save(filename=str(output_path))

print(f"\nOutput saved: {output_path}")
