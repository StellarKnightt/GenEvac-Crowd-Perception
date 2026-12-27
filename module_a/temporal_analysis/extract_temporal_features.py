"""Stage 1: Synchronized 0.5-second temporal feature extraction for Phase 5.

Extracts aligned 0.5-second (15-frame) features per UMN scenario without
modifying Phase 2, 3, or 4 files or crossing scenario boundaries:
  1. Fresh consecutive-frame Farneback optical flow (OpenCV CPU API) on
     banner-masked frames.
  2. Phase 2 YOLOv8n person detection features (CUDA) on the masked midpoint
     frame of each window.
  3. Approach A frozen ResNet18 spatial features (512-d, CUDA) on the masked
     midpoint frame of each window, saved chronologically per scenario.

Trailing partial windows (< 15 frames) at the end of a scenario are dropped
so every step has identical 0.500s duration.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from ultralytics import YOLO

from inspect_umn_overlay import BANNER_BOX, WINDOW_FRAMES, mask_banner

ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"
MANIFEST_PATH = ROOT / "runs/module_a/umn_scenarios/scenario_manifest.csv"
YOLO_WEIGHTS = ROOT / "models/person_detector_crowdhuman_yolov8n.pt"
OUTPUT_DIR = ROOT / "runs/module_a/temporal_analysis"
CNN_DIR = OUTPUT_DIR / "cnn_features"

MOTION_THRESHOLD = 1.0


def calc_flow(prev_bgr, curr_bgr):
    """Compute Farneback optical flow magnitude and angle (CPU)."""
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    return cv2.cartToPolar(flow[..., 0], flow[..., 1])


def calc_directional_consistency(magnitude, angle, threshold=MOTION_THRESHOLD):
    """Magnitude-weighted resultant vector length over pixels > threshold."""
    mask = magnitude > threshold
    if not np.any(mask):
        return 0.0
    mags = magnitude[mask]
    angs = angle[mask]
    mean_mag = float(np.mean(mags))
    if mean_mag <= 1e-8:
        return 0.0
    fx = float(np.mean(mags * np.cos(angs)))
    fy = float(np.mean(mags * np.sin(angs)))
    return float(np.clip(np.hypot(fx, fy) / mean_mag, 0.0, 1.0))


def extract_yolo_features(yolo_model, frame_bgr):
    """Run Phase 2 YOLOv8n on CUDA and return count + spatial spread metrics."""
    results = yolo_model.predict(
        source=frame_bgr,
        imgsz=640,
        conf=0.25,
        classes=[0],
        device=0,
        verbose=False,
    )
    boxes = results[0].boxes
    h, w = frame_bgr.shape[:2]
    if boxes is None or len(boxes) == 0:
        return 0, 0.0, 0.0, 0.0

    xyxy = boxes.xyxy.cpu().numpy()
    cx = ((xyxy[:, 0] + xyxy[:, 2]) * 0.5) / w
    cy = ((xyxy[:, 1] + xyxy[:, 3]) * 0.5) / h
    areas = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])) / (w * h)
    return (
        int(len(xyxy)),
        float(np.mean(areas)),
        float(np.std(cx)),
        float(np.std(cy)),
    )


def build_frozen_resnet18():
    """Load ImageNet-pretrained ResNet18 feature extractor (512-d) on CUDA."""
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model = model.cuda().eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, weights.transforms()


def extract_cnn_feature(cnn_model, preprocess, frame_bgr):
    """Extract 512-d spatial feature vector from a single BGR frame on CUDA."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).cuda()
    with torch.no_grad():
        feat = cnn_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    return feat


def process_scenario(scenario, capture, fps, yolo_model, cnn_model, preprocess):
    """Extract aligned 0.5-second windows for one scenario without crossing boundaries."""
    sid = int(scenario["scenario_id"])
    s_start = int(scenario["start_frame"])
    s_end = int(scenario["end_frame"])

    available = s_end - s_start
    num_windows = available // WINDOW_FRAMES
    dropped = available % WINDOW_FRAMES

    capture.set(cv2.CAP_PROP_POS_FRAMES, s_start)
    ok, prev_raw = capture.read()
    if not ok:
        raise RuntimeError(f"Cannot read scenario {sid} start frame {s_start}")
    prev_masked = mask_banner(prev_raw, BANNER_BOX)

    rows = []
    cnn_feats = []
    prev_mean_motion = None
    prev_delta = 0.0

    for w_idx in range(num_windows):
        w_start = s_start + 1 + w_idx * WINDOW_FRAMES
        w_end = w_start + WINDOW_FRAMES - 1
        mid_offset = WINDOW_FRAMES // 2

        mags, meds, p95s, movs, dcs = [], [], [], [], []
        mid_masked = None

        for step in range(WINDOW_FRAMES):
            ok, curr_raw = capture.read()
            if not ok:
                raise RuntimeError(f"Unexpected EOF in scenario {sid} at step {step}")
            curr_masked = mask_banner(curr_raw, BANNER_BOX)
            if step == mid_offset:
                mid_masked = curr_masked

            mag, ang = calc_flow(prev_masked, curr_masked)
            mags.append(float(np.mean(mag)))
            meds.append(float(np.median(mag)))
            p95s.append(float(np.percentile(mag, 95)))
            movs.append(float(np.count_nonzero(mag > MOTION_THRESHOLD) / mag.size * 100.0))
            dcs.append(calc_directional_consistency(mag, ang, MOTION_THRESHOLD))
            prev_masked = curr_masked

        mean_m = float(np.mean(mags))
        delta_m = 0.0 if prev_mean_motion is None else (mean_m - prev_mean_motion)
        accel_m = 0.0 if prev_mean_motion is None else (delta_m - prev_delta)
        prev_mean_motion = mean_m
        prev_delta = delta_m

        p_count, bbox_area, spread_x, spread_y = extract_yolo_features(yolo_model, mid_masked)
        cnn_vec = extract_cnn_feature(cnn_model, preprocess, mid_masked)
        cnn_feats.append(cnn_vec)

        rows.append(
            {
                "scenario_id": sid,
                "window_idx": w_idx,
                "start_frame": w_start,
                "end_frame": w_end,
                "midpoint_frame": w_start + mid_offset,
                "start_seconds": round(w_start / fps, 3),
                "end_seconds": round(w_end / fps, 3),
                "duration_seconds": round(WINDOW_FRAMES / fps, 3),
                "mean_motion": mean_m,
                "mean_motion_delta": delta_m,
                "mean_motion_accel": accel_m,
                "median_motion": float(np.mean(meds)),
                "p95_motion": float(np.mean(p95s)),
                "moving_pixel_percentage": float(np.mean(movs)),
                "directional_consistency": float(np.mean(dcs)),
                "person_count": p_count,
                "mean_bbox_area_ratio": bbox_area,
                "bbox_spread_x": spread_x,
                "bbox_spread_y": spread_y,
            }
        )

    cnn_array = np.stack(cnn_feats, axis=0)
    print(
        f"Scenario {sid:02d} (frames {s_start}-{s_end}): "
        f"{num_windows} windows (0.500s), dropped_trailing={dropped} frames, "
        f"cnn_shape={cnn_array.shape}"
    )
    return rows, cnn_array


def main():
    parser = argparse.ArgumentParser(description="Stage 1: 0.5s temporal feature extraction")
    parser.add_argument("--scenario", type=int, default=None, help="Run only one scenario (test mode).")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for YOLO and ResNet18 feature extraction.")
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"Missing YOLO weights: {YOLO_WEIGHTS}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CNN_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        scenarios = list(csv.DictReader(file))
    if args.scenario is not None:
        scenarios = [s for s in scenarios if int(s["scenario_id"]) == args.scenario]
        if not scenarios:
            raise ValueError(f"Invalid scenario id: {args.scenario}")

    yolo_model = YOLO(str(YOLO_WEIGHTS))
    cnn_model, preprocess = build_frozen_resnet18()

    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError("Could not open UMN video.")
    fps = capture.get(cv2.CAP_PROP_FPS)

    all_rows = []
    for scenario in scenarios:
        sid = int(scenario["scenario_id"])
        rows, cnn_array = process_scenario(
            scenario, capture, fps, yolo_model, cnn_model, preprocess
        )
        all_rows.extend(rows)
        np.save(CNN_DIR / f"scenario_{sid:02d}_cnn.npy", cnn_array)

    capture.release()

    csv_name = (
        f"scenario_{args.scenario:02d}_05s_features.csv"
        if args.scenario is not None
        else "umn_05s_features.csv"
    )
    csv_path = OUTPUT_DIR / csv_name
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved {len(all_rows)} rows to {csv_path}")
    print("SUCCESS: Stage 1 extraction finished.")


if __name__ == "__main__":
    main()

